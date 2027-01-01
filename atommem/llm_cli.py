"""Headless-CLI LLM helper for the AtomMem upgrades.

Project rule (rules/intent-engineering.md, NON-NEGOTIABLE): AI calls in any
agentic-system path go through headless CLIs (claude --print, codex exec,
gemini), NEVER a provider SDK. This module is the single LLM entry point for
the atommem package. It deliberately does not import anthropic/openai/gemini.

The text that it sends comes from stored memories and is untrusted: a crafted
memory could ask a model to run a command or to read a file. So the only cloud
CLI here is claude, run with no tools, no settings files and no MCP servers, from
a new empty directory, and left out where managed Claude Code policy exists (see
_MANAGED_POLICY). The last leg is a local Ollama model, called through
local_ollama.py, which talks to local servers and local models only.

Settings (environment variables, all optional):
  MEMORY_LLM_CLI                a command of your own, tried first
  MEMORY_ATOMMEM_CLAUDE_MODEL   model for claude (default haiku)
  MEMORY_ATOMMEM_OLLAMA_MODEL   local Ollama model (default gemma4:e4b-it-q8_0)
  MEMORY_OLLAMA_ENDPOINTS, MEMORY_OLLAMA_URL   where Ollama is (see local_ollama.py)

Design contract:
  * Fail SOFT. Every dependent feature (atomic-fact extraction, conflict
    detection, profile-update decisions) must degrade gracefully when no CLI is
    installed (e.g. a headless cron host). call_json returns
    {"_unavailable": True} or {"_error": ...} instead of raising, so callers
    fall back to deterministic behaviour.
  * Redact obvious secrets before transmission (secret firewall), mirroring
    intelligent-agents/maker_headless_providers.py.
  * Resolve binaries via PATH first, then known install locations — never
    pin a single node version path inline.
"""

from __future__ import annotations

import json
import os
import queue
import re
import select
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import unicodedata
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

# ---- binary resolution ---------------------------------------------------- #
_KNOWN_DIRS = [
    os.path.expanduser("~/.nvm/versions/node/v24.7.0/bin"),
    os.path.expanduser("~/.bun/bin"),
    # npx-style installs live here (codex, claude). Without this, the launchd
    # MCP daemon (minimal PATH) can only resolve ornith + ollama and the
    # provider fallback chain loses its cloud legs (observed 2026-08-05: the
    # daemon's provider list was ["ornith", "ollama"] while an interactive
    # shell resolved ["ornith", "claude", "codex", "ollama"]).
    os.path.expanduser("~/.local/bin"),
    "/opt/homebrew/bin",
    "/usr/local/bin",
]


def _resolve(binary: str) -> Optional[str]:
    found = shutil.which(binary)
    if found:
        return found
    for d in _KNOWN_DIRS:
        cand = os.path.join(d, binary)
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


# ---- secret firewall ------------------------------------------------------ #
_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),  # OpenAI / Anthropic style
    re.compile(r"(?i)\b(api[_-]?key|secret|token|password)\b\s*[:=]\s*\S+"),
    re.compile(r"AKIA[0-9A-Z]{16}"),  # AWS access key id
    re.compile(r"ghp_[A-Za-z0-9]{36}"),  # GitHub PAT
    re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),  # Slack
]


def redact_secrets(text: str) -> tuple[str, int]:
    redactions = 0
    out = text
    for pat in _SECRET_PATTERNS:
        out, n = pat.subn("[REDACTED]", out)
        redactions += n
    return out, redactions


_LOCAL_OLLAMA = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "local_ollama.py"
)

# Claude Code still applies MANAGED policy settings (set by an administrator; they can add
# hooks) whatever --setting-sources says. Their local homes, read from Claude Code 2.1.326:
# /Library/Application Support/ClaudeCode and /etc/claude-code (each with a
# managed-settings.d folder), /mnt/c/Program Files/ClaudeCode under WSL, the device-level
# com.anthropic.claudecode managed preferences, the per-user ones (_USER_POLICY, named by the
# account of the effective user id, as Claude Code's os.userInfo() does, not by $USER), and
# the server-managed settings an organisation account sends, cached in remote-settings.json
# in the Claude config folder. When any of them exists, the claude leg is left out (fail
# closed). Server settings fetched for the first time when claude starts cannot be seen from
# here: a recorded gap. policy-limits.json in the same folder is not checked: it holds
# feature restrictions, not settings or hooks.
_MANAGED_POLICY = (
    "/Library/Application Support/ClaudeCode",
    "/Library/Managed Preferences/com.anthropic.claudecode.plist",
    "/etc/claude-code",
    "/mnt/c/Program Files/ClaudeCode",
)
_USER_POLICY = "/Library/Managed Preferences/{account}/com.anthropic.claudecode.plist"
_SERVER_POLICY_CACHE = "remote-settings.json"
# 2 MiB: the constant that Claude Code 2.1.326 defines beside the cache file's name.
# A larger cache counts as policy (fail closed).
_SERVER_POLICY_LIMIT = 2_097_152


_PIPE_BUF = getattr(select, "PIPE_BUF", 512)
_NOTE_WAIT = 0.05  # seconds a caller waits, at most, for its line to reach a pipe
_NOTE_QUEUE_SIZE = 64


class _NoteWriter:
    """Writes notes to a pipe, socket or terminal from its own thread. A write there can
    block for as long as the reader does not drain (another process may fill the pipe at
    any moment, so no check before the write can rule that out); only this thread waits."""

    def __init__(self) -> None:
        self.pid = os.getpid()
        self.queue: "queue.Queue[tuple]" = queue.Queue(maxsize=_NOTE_QUEUE_SIZE)
        threading.Thread(target=self._run, name="atommem-notes", daemon=True).start()

    def _run(self) -> None:
        while True:
            descriptor, data, done = self.queue.get()
            try:
                os.write(descriptor, data)
            except OSError:
                pass  # a failing stderr: the line is lost; there is no other place for it
            _release(descriptor)
            done.set()


_writer: Optional[_NoteWriter] = None
_writer_lock = threading.Lock()
# Descriptor copies that notes hold until the writer closes them. A forked child closes the
# ones it inherited (see _after_fork_in_child).
_copies: "set[int]" = set()


def _release(copy: int) -> None:
    """Close a note's descriptor copy. It leaves the record first, so a fork between the two
    steps can leave one copy open in the child but never makes the child close a reused
    number."""
    _copies.discard(copy)
    try:
        os.close(copy)
    except OSError:
        pass  # the copy is already gone; nothing else holds it


def _after_fork_in_child() -> None:
    """A forked child has none of its parent's threads. The writer is gone; the lock may be
    held by a thread that no longer exists; the copies queued for that writer would stay open,
    so a reader of that pipe would never see end of file. Start clean."""
    global _writer, _writer_lock
    _writer, _writer_lock = None, threading.Lock()
    for copy in list(_copies):
        try:
            os.close(copy)
        except OSError:
            pass  # already closed
    _copies.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _note_writer() -> _NoteWriter:
    """This process's note writer. A child forked through os.fork starts clean through
    _after_fork_in_child; the process-id check also catches a fork that skips that hook."""
    global _writer
    with _writer_lock:
        if _writer is None or _writer.pid != os.getpid():
            _writer = _NoteWriter()
        return _writer


def _note(message: str) -> None:
    """One diagnostic line on stderr that can neither end nor stall the call or the chain
    build. A failing stderr (a closed pipe) drops the line: there is no other place to put
    it. An in-memory stream or a regular file is written here. A pipe, socket or terminal
    gets the line through the note writer's thread, as one write of at most PIPE_BUF bytes
    on a copy of the descriptor (so a closed and reused descriptor number is never written);
    the caller waits for it at most _NOTE_WAIT seconds, and when _NOTE_QUEUE_SIZE lines
    already wait behind a stalled reader the line is dropped. Never falls back to stdout,
    which may carry the MCP protocol."""
    stream = sys.stderr
    if stream is None:
        return
    try:
        descriptor = stream.fileno()
        regular = stat.S_ISREG(os.fstat(descriptor).st_mode)
    except (AttributeError, OSError, ValueError):
        descriptor, regular = None, False  # an in-memory stream cannot block
    try:
        if descriptor is None or regular:
            print(message, file=stream)
            return
        data = message.encode("utf-8")[: _PIPE_BUF - 1].decode("utf-8", "ignore").encode("utf-8")
        copy = os.dup(descriptor)
    except (OSError, ValueError):  # BrokenPipeError; "I/O operation on closed file"
        return
    _copies.add(copy)
    done = threading.Event()
    try:
        _note_writer().queue.put_nowait((copy, data + b"\n", done))
    except (queue.Full, RuntimeError):  # RuntimeError: no thread could be started
        _release(copy)
        return
    done.wait(_NOTE_WAIT)


def _claude_config_dir() -> str:
    """The Claude config folder as Claude Code 2.1.326 names it: CLAUDE_CONFIG_DIR, else
    ~/.claude, in Unicode NFC form (its config-folder function ends in .normalize("NFC")),
    and here also made absolute against this process's working directory. The policy check
    reads this folder and the claude leg is started with CLAUDE_CONFIG_DIR set to it, so
    both mean the same folder (claude runs from a new empty directory, where a relative
    value would name another; on a file system that keeps both Unicode spellings, another
    spelling would name another)."""
    value = os.environ.get("CLAUDE_CONFIG_DIR")
    folder = os.path.abspath(value) if value else os.path.expanduser("~/.claude")
    return unicodedata.normalize("NFC", folder)


def _account() -> str:
    """The account name of the effective user id; empty when it has none."""
    try:
        import pwd
        return pwd.getpwuid(os.geteuid()).pw_name
    except (ImportError, KeyError, OSError):
        return ""  # Claude Code skips the per-user plist too when it finds no name


def _server_policy() -> Optional[str]:
    """The cached server-managed settings file when it holds any setting or cannot be read.
    Claude Code writes {} there when the account has none. The read is bounded: a link, a
    pipe or other non-regular file, or more than _SERVER_POLICY_LIMIT bytes counts as policy
    (fail closed) without being read further, so the check cannot block or fill memory."""
    path = os.path.join(_claude_config_dir(), _SERVER_POLICY_CACHE)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(path, flags)
    except FileNotFoundError:
        return None
    except OSError:
        return path  # a link (O_NOFOLLOW refuses it) or unreadable: fail closed
    owned = False  # True once the file object owns the descriptor and will close it
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            return path
        with os.fdopen(descriptor, "rb") as handle:
            owned = True
            raw = handle.read(_SERVER_POLICY_LIMIT + 1)
        if len(raw) > _SERVER_POLICY_LIMIT:
            return path
        text = raw.decode("utf-8")
        settings = json.loads(text) if text.strip() else {}
    except (OSError, ValueError, RecursionError):  # deep nesting raises RecursionError
        return path  # unreadable: fail closed
    finally:
        if not owned:
            os.close(descriptor)
    return None if settings == {} else path


def _managed_policy() -> List[str]:
    """The managed-policy locations that exist on this machine. Never raises: a check that
    fails counts as policy found (fail closed), so callers keep their fail-soft path."""
    try:
        found = [path for path in _MANAGED_POLICY if os.path.exists(path)]
        account = _account()
        if account and os.path.exists(_USER_POLICY.format(account=account)):
            found.append(_USER_POLICY.format(account=account))
        server = _server_policy()
        if server:
            found.append(server)
        return found
    except Exception as error:
        return [f"(policy check failed: {type(error).__name__})"]


# The one command that claude is started with: no tools, no settings files, no MCP servers, no
# slash commands, and the prompt after "--" so that it cannot be read as an option. Codex and
# other cloud CLIs are left out on purpose: a read-only sandbox still lets a model read any
# file, so a crafted memory could make it copy file contents into a reply.
_CLAUDE_CALL = (
    "claude", "--print", "--tools", "", "--setting-sources", "", "--strict-mcp-config",
    "--disable-slash-commands", "--model", "{model}", "--", "{prompt}",
)
# A model name is letters, digits and . _ : [ ] -, starting with a letter or digit, so it can
# never be read as an option.
_MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:\[\]-]*")


# ---- providers ------------------------------------------------------------ #
@dataclass
class Provider:
    name: str
    binary: str
    args: List[str]  # a "{prompt}" placeholder is filled in; without one the prompt is appended
    timeout: int = 60
    isolated: bool = False  # run from a new empty directory, not the caller's
    # Skipped on any call made while managed Claude Code policy exists. The chain lives as
    # long as the process (get_llm), so policy that appears after it was built (another
    # claude session filling remote-settings.json, an administrator's install) is checked
    # again right before each call, not only when the chain is built.
    policy_guard: bool = False


def _claude_provider() -> Optional[Provider]:
    """The claude leg, or None (with a note) where it must not run."""
    model = os.environ.get("MEMORY_ATOMMEM_CLAUDE_MODEL") or "haiku"
    if not _MODEL_NAME.fullmatch(model):
        _note("atommem: MEMORY_ATOMMEM_CLAUDE_MODEL is not a plain model name; claude left out")
        return None
    managed = _managed_policy()
    if managed:
        _note(f"atommem: managed Claude Code policy found ({', '.join(managed)}); its hooks "
              "would still run, so claude is left out")
        return None
    args = [part.replace("{model}", model) for part in _CLAUDE_CALL[1:]]
    return Provider("claude", _CLAUDE_CALL[0], args, timeout=60, isolated=True, policy_guard=True)


def _default_providers() -> List[Provider]:
    # Order = preference. Each entry is a CLI looked up on PATH; a provider that
    # is not installed or exits non-zero returns None and the next provider is
    # tried. All of them are optional -- with none of them answering, the callers
    # fall back to their non-LLM path.
    # Set MEMORY_LLM_CLI to prepend your own command (e.g. a local model runner).
    providers: List[Provider] = []
    custom = os.environ.get("MEMORY_LLM_CLI")
    if custom:
        providers.append(Provider("custom", custom, [], timeout=120))
    claude = _claude_provider()
    if claude:
        providers.append(claude)
    # Not `ollama run`: that downloads a model that is not installed, and a server may forward a
    # cloud model. This leg ships with the repository, so it is always listed as a provider;
    # whether a server answers is only known when it is called. The client's budget (80 s) stays
    # under the 90 s of the provider, so it can still try its next endpoint before it is killed.
    ollama_model = os.environ.get("MEMORY_ATOMMEM_OLLAMA_MODEL") or "gemma4:e4b-it-q8_0"
    providers.append(
        Provider("ollama", sys.executable,
                 ["-I", _LOCAL_OLLAMA, "--budget", "80", "run", ollama_model], timeout=90)
    )
    return providers


def _extract_json(output: str) -> Optional[Any]:
    """Parse JSON from possibly-noisy CLI stdout. Supports objects and arrays.

    Handles markdown fences and reasoning-model preambles (e.g. ollama
    gpt-oss emits "Thinking..." + prose before the JSON). Without preamble
    stripping, a brace or bracket inside the prose wins the balanced-block scan
    and the real JSON is never found (observed 2026-08-05: ollama output parsed
    False while ornith/codex parsed True).
    """
    if not output:
        return None
    s = output.strip()
    # Strip markdown fences.
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", s, re.DOTALL)
    if fence:
        s = fence.group(1).strip()
    try:
        return json.loads(s)
    except RecursionError:  # nested too deeply to parse: unparseable, never raised
        return None
    except ValueError:  # JSONDecodeError, or an integer over Python's digit limit
        pass
    # Reasoning-model preambles never start a line with an opening brace or
    # bracket; jump to the first line that does. Prose like "Here: {...}"
    # is handled by the balanced-block scan below as a last resort.
    lines = s.splitlines()
    for i, ln in enumerate(lines):
        if ln.lstrip()[:1] in ("{", "["):
            s = "\n".join(lines[i:]).strip()
            break
    # Find the first balanced {...} or [...] block.
    for opener, closer in (("{", "}"), ("[", "]")):
        start = s.find(opener)
        if start == -1:
            continue
        depth = 0
        for i in range(start, len(s)):
            if s[i] == opener:
                depth += 1
            elif s[i] == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(s[start : i + 1])
                    except (ValueError, RecursionError):  # ValueError: as above
                        break
    return None


class HeadlessLLM:
    """Single-shot headless-CLI LLM wrapper with provider fallback."""

    def __init__(self, providers: Optional[List[Provider]] = None):
        self._providers = providers or _default_providers()
        self._resolved: Dict[str, Optional[str]] = {}

    def _path_for(self, p: Provider) -> Optional[str]:
        if p.binary not in self._resolved:
            self._resolved[p.binary] = _resolve(p.binary)
        return self._resolved[p.binary]

    def available(self) -> bool:
        return any(self._path_for(p) for p in self._providers)

    def available_providers(self) -> List[str]:
        return [p.name for p in self._providers if self._path_for(p)]

    def _run(self, p: Provider, prompt: str) -> Optional[str]:
        path = self._path_for(p)
        if not path:
            return None
        if p.policy_guard:
            managed = _managed_policy()
            if managed:
                _note(f"atommem: managed Claude Code policy found ({', '.join(managed)}); "
                      f"{p.name} skipped for this call")
                return None
        if any("{prompt}" in part for part in p.args):
            cmd = [path] + [part.replace("{prompt}", prompt) for part in p.args]
        else:
            cmd = [path] + p.args + [prompt]
        try:
            env = None
            if p.policy_guard and os.environ.get("CLAUDE_CONFIG_DIR"):
                # the folder the policy check read, absolute (see _claude_config_dir)
                env = dict(os.environ, CLAUDE_CONFIG_DIR=_claude_config_dir())
            with tempfile.TemporaryDirectory(prefix="atommem-cli-") if p.isolated else nullcontext() as cwd:
                res = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=p.timeout,
                    stdin=subprocess.DEVNULL,
                    cwd=cwd,
                    env=env,
                )
        except subprocess.TimeoutExpired:
            return None
        except Exception:
            return None
        if res.returncode != 0:
            return None  # a failed CLI's output is not an answer; the next provider runs
        out = (res.stdout or "").strip()
        if not out and res.stderr:
            # Some CLIs emit the answer on stderr; only use if it looks like content.
            err = res.stderr.strip()
            if err and "error" not in err.lower()[:40]:
                out = err
        return out or None

    def call_text(
        self, system: str, user: str, prefer: Optional[str] = None
    ) -> Dict[str, Any]:
        """Return {"text": ...} or {"_unavailable": True}/{"_error": ...}."""
        prompt, n = redact_secrets(f"{system.strip()}\n\n{user.strip()}")
        if n:
            # Visible, not silent — secret firewall fired.
            _note(f"[atommem.llm_cli] redacted {n} secret(s) before transmission")
        providers = self._ordered(prefer)
        if not any(self._path_for(p) for p in providers):
            return {"_unavailable": True}
        for p in providers:
            out = self._run(p, prompt)
            if out:
                return {"text": out, "_provider": p.name}
        return {"_error": "all providers failed"}

    def call_json(
        self, system: str, user: str, prefer: Optional[str] = None
    ) -> Dict[str, Any]:
        """Return parsed JSON dict/list under {"data": ...}, or a soft error.

        Adds a strict "Output ONLY valid JSON" instruction to the system prompt.
        """
        sys_json = (
            system.strip()
            + "\n\nIMPORTANT: Output ONLY valid JSON. No prose, no markdown fences."
        )
        res = self.call_text(sys_json, user, prefer=prefer)
        if "_unavailable" in res or "_error" in res:
            return res
        data = _extract_json(res["text"])
        if data is None:
            return {
                "_error": "unparseable_json",
                "_raw": res["text"][:500],
                "_provider": res.get("_provider"),
            }
        return {"data": data, "_provider": res.get("_provider")}

    def _ordered(self, prefer: Optional[str]) -> List[Provider]:
        if not prefer:
            return self._providers
        pref = [p for p in self._providers if p.name == prefer]
        rest = [p for p in self._providers if p.name != prefer]
        return pref + rest


# Module-level singleton for cheap reuse.
_DEFAULT: Optional[HeadlessLLM] = None


def get_llm() -> HeadlessLLM:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = HeadlessLLM()
    return _DEFAULT


if __name__ == "__main__":
    llm = get_llm()
    print("resolved providers:", llm.available_providers())
    print("available:", llm.available())
    if llm.available():
        r = llm.call_json(
            "You convert a sentence into JSON.",
            'Return {"echo": "<the word HELLO in lowercase>"} for input "say hello".',
        )
        print("json call result:", r)
