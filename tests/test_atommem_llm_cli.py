"""atommem/llm_cli.py: what the model commands may do with untrusted text, and that a fault in
one of them, in the policy check or in stderr never ends or stalls a call.

The text that atommem sends comes from stored memories. A crafted memory could ask a model to run
a command or to read a file, so claude runs without tools, settings files and MCP servers, from a
new empty directory, and is left out where managed Claude Code policy exists (that policy can add
hooks whatever the command says).

No model command is run: subprocess.run is replaced by a recorder, except in the tests that start
a small script of their own. The fork tests fork for real; a child that hangs is ended by SIGALRM,
so a regression fails the test and does not hang the run.

Gaps / not covered: a real claude process; server-managed settings that claude fetches for the
first time when it starts (no cache yet); a fork from C code that skips Python's fork hooks; a
terminal that holds its output, which is handled like a pipe.
"""

import importlib.util
import io
import json
import os
import pwd
import signal
import stat
import subprocess
import sys
import threading
import time
import unicodedata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ACCOUNT = pwd.getpwuid(os.geteuid()).pw_name
DEEP = "[" * 1_000_000 + "]" * 1_000_000  # json raises RecursionError on every supported Python
DEEP_POLICY = '{"hooks": ' + DEEP + "}"
BIG = '{"n": ' + "9" * 5000 + "}"  # over Python's limit of 4,300 digits for int()
DECOMPOSED = "cafe\u0301"  # e and a combining accent; its NFC form is one letter
OLLAMA = os.path.basename(sys.executable)


def load():
    spec = importlib.util.spec_from_file_location("atommem_llm_cli_under_test", ROOT / "atommem" / "llm_cli.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # the dataclass decorator looks its module up
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cli(monkeypatch, tmp_path):
    """The module with no managed policy on the machine, an own Claude config folder, and a
    recorder in place of the model commands. `cli.replies` maps a binary to (exit status, stdout)."""
    for name in ("MEMORY_LLM_CLI", "MEMORY_ATOMMEM_CLAUDE_MODEL", "MEMORY_ATOMMEM_OLLAMA_MODEL"):
        monkeypatch.delenv(name, raising=False)
    config = tmp_path / "claude-config"
    config.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config))
    module = load()
    monkeypatch.setattr(module, "_MANAGED_POLICY", (str(tmp_path / "machine-policy"),))
    monkeypatch.setattr(module, "_USER_POLICY", str(tmp_path / "prefs" / "{account}" / "claudecode.plist"))
    monkeypatch.setattr(module, "_resolve", lambda binary: "/made-up/bin/" + os.path.basename(binary))
    module.calls, module.replies = [], {}

    def recorder(cmd, **kwargs):
        name = os.path.basename(cmd[0])
        module.calls.append((name, cmd[1:], kwargs))
        status, out = module.replies.get(name, (0, f"answer from {name}"))
        return subprocess.CompletedProcess(cmd, status, stdout=out, stderr="")

    monkeypatch.setattr(module.subprocess, "run", recorder)
    module.cache, module.tmp = config / "remote-settings.json", tmp_path
    return module


def names(module):
    return [provider.name for provider in module._default_providers()]


def ran(module):
    return [name for name, *_ in module.calls]


# the commands ---------------------------------------------------------------------------------

def test_claude_gets_no_tools_no_settings_and_no_servers(cli):
    result = cli.HeadlessLLM().call_text("system", "--settings=/tmp/x.json {model}")
    assert result == {"text": "answer from claude", "_provider": "claude"}
    [(_, args, kwargs)] = cli.calls
    assert args == ["--print", "--tools", "", "--setting-sources", "", "--strict-mcp-config",
                    "--disable-slash-commands", "--model", "haiku", "--", "system\n\n--settings=/tmp/x.json {model}"]
    assert kwargs["stdin"] == subprocess.DEVNULL
    # its own new folder, so no CLAUDE.md or settings of the caller's folder reach it
    assert os.path.basename(kwargs["cwd"]).startswith("atommem-cli-")


def test_the_only_cloud_command_is_claude_and_the_local_leg_is_the_guarded_client(cli, monkeypatch):
    assert names(cli) == ["claude", "ollama"]
    ollama = cli._default_providers()[-1]
    assert ollama.binary == sys.executable
    assert ollama.args == ["-I", str(ROOT / "local_ollama.py"), "--budget", "80", "run", "gemma4:e4b-it-q8_0"]
    assert Path(ollama.args[1]).is_file() and ollama.timeout > 80
    monkeypatch.setenv("MEMORY_LLM_CLI", "my-model")
    monkeypatch.setenv("MEMORY_ATOMMEM_OLLAMA_MODEL", "other:1b")
    assert names(cli) == ["custom", "claude", "ollama"]
    assert cli._default_providers()[-1].args[-1] == "other:1b"


@pytest.mark.parametrize("model", ["--settings=/tmp/hooks.json", "-x", "haiku sonnet", "../x"])
def test_a_model_name_that_could_be_an_option_leaves_claude_out(cli, monkeypatch, capsys, model):
    monkeypatch.setenv("MEMORY_ATOMMEM_CLAUDE_MODEL", model)
    assert names(cli) == ["ollama"]
    assert "not a plain model name" in capsys.readouterr().err


@pytest.mark.parametrize("model", ["sonnet", "claude-haiku-5-5", "opus[1m]"])
def test_a_plain_model_name_is_used(cli, monkeypatch, model):
    monkeypatch.setenv("MEMORY_ATOMMEM_CLAUDE_MODEL", model)
    args = cli._default_providers()[0].args
    assert args[args.index("--model") + 1] == model


def script(folder):
    """A command that prints its arguments and its working directory."""
    path = folder / "a-command"
    path.write_text(f"#!{sys.executable}\nimport json, os, sys\n"
                    "print(json.dumps({'args': sys.argv[1:], 'cwd': os.getcwd(), 'files': os.listdir('.')}))\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def test_an_isolated_command_runs_in_a_new_empty_directory(tmp_path):
    module = load()
    provider = module.Provider("x", script(tmp_path), ["--model", "m", "--print={prompt}"], isolated=True)
    seen = json.loads(module.HeadlessLLM([provider])._run(provider, "-x text"))
    assert seen["args"] == ["--model", "m", "--print=-x text"] and seen["files"] == []
    assert os.path.realpath(seen["cwd"]) != os.path.realpath(os.getcwd())
    assert not os.path.exists(seen["cwd"])


def test_a_command_without_a_placeholder_gets_the_prompt_last(tmp_path):
    module = load()
    provider = module.Provider("x", script(tmp_path), ["--flag"])
    seen = json.loads(module.HeadlessLLM([provider])._run(provider, "hello"))
    assert seen["args"] == ["--flag", "hello"] and os.path.realpath(seen["cwd"]) == os.path.realpath(os.getcwd())


# managed policy -------------------------------------------------------------------------------

def machine_policy(cli):
    (cli.tmp / "machine-policy").mkdir()
    return str(cli.tmp / "machine-policy")


def account_policy(cli, account=ACCOUNT):
    path = Path(cli._USER_POLICY.format(account=account))
    path.parent.mkdir(parents=True)
    path.write_text("<plist/>")
    return str(path)


def cached_policy(text):
    def write(cli):
        cli.cache.write_text(text)
        return str(cli.cache)
    return write


def over_the_limit(cli):
    cli.cache.write_text("{}" + " " * (cli._SERVER_POLICY_LIMIT - 1))
    return str(cli.cache)


def linked(cli):
    (cli.tmp / "elsewhere.json").write_text("{}")
    cli.cache.symlink_to(cli.tmp / "elsewhere.json")
    return str(cli.cache)


def folder(cli):
    cli.cache.mkdir()
    return str(cli.cache)


POLICIES = [machine_policy, account_policy, cached_policy('{"hooks": {}}'), cached_policy("not json"),
            cached_policy("[]"), cached_policy(DEEP_POLICY), over_the_limit, linked, folder]


@pytest.mark.parametrize("policy", POLICIES)
def test_policy_leaves_claude_out_when_the_chain_is_built(cli, capsys, policy):
    where = policy(cli)
    assert names(cli) == ["ollama"]
    assert where in capsys.readouterr().err


@pytest.mark.parametrize("policy", POLICIES)
def test_policy_that_appears_later_is_seen_before_the_next_call(cli, capsys, policy):
    llm = cli.HeadlessLLM()
    assert llm.call_text("system", "user")["_provider"] == "claude"
    policy(cli)
    assert llm.call_text("system", "user", prefer="claude")["_provider"] == "ollama"
    assert ran(cli) == ["claude", OLLAMA] and "skipped for this call" in capsys.readouterr().err


@pytest.mark.parametrize("cache", ["{}", "", "  \n", "{}" + " " * (2_097_152 - 2)])
def test_an_empty_cache_is_no_policy(cli, cache):
    cli.cache.write_text(cache)
    assert names(cli) == ["claude", "ollama"]


def test_the_account_policy_follows_the_account_and_not_the_variable_USER(cli, monkeypatch):
    monkeypatch.setenv("USER", "someone-else")
    account_policy(cli, "someone-else")
    assert names(cli) == ["claude", "ollama"]
    account_policy(cli)
    assert names(cli) == ["ollama"]


def test_the_places_of_the_policy():
    module = load()
    assert set(module._MANAGED_POLICY) == {
        "/Library/Application Support/ClaudeCode", "/Library/Managed Preferences/com.anthropic.claudecode.plist",
        "/etc/claude-code", "/mnt/c/Program Files/ClaudeCode"}
    assert module._USER_POLICY == "/Library/Managed Preferences/{account}/com.anthropic.claudecode.plist"


def test_a_check_that_fails_counts_as_policy(cli, monkeypatch, capsys):
    llm = cli.HeadlessLLM()

    def broken():
        raise RuntimeError("boom")

    monkeypatch.setattr(cli, "_server_policy", broken)
    assert llm.call_text("system", "user")["_provider"] == "ollama"
    assert "policy check failed: RuntimeError" in capsys.readouterr().err


def in_thread(target, seconds=5.0):
    """What target returns, in a list; an empty list when it still runs after `seconds`."""
    box = []
    worker = threading.Thread(target=lambda: box.append(target()), daemon=True)
    worker.start()
    worker.join(timeout=seconds)
    return box


def test_a_pipe_in_place_of_the_cache_does_not_block(cli):
    os.mkfifo(cli.cache)
    result = in_thread(cli._server_policy)
    if not result:  # let the reader go, so that the thread ends
        os.close(os.open(cli.cache, os.O_WRONLY | os.O_NONBLOCK))
    assert result == [str(cli.cache)]


def lowest_free_descriptor():
    probe = os.open(os.devnull, os.O_RDONLY)
    os.close(probe)
    return probe


@pytest.mark.parametrize("policy", [folder, cached_policy('{"hooks": {}}'), cached_policy("{}")])
def test_the_policy_check_leaves_no_descriptor_open(cli, policy):
    policy(cli)
    before = lowest_free_descriptor()
    for _ in range(3):
        cli._server_policy()
    assert lowest_free_descriptor() == before


# one config folder for the check and for claude -----------------------------------------------

def test_a_relative_config_folder_is_made_absolute_for_the_check_and_for_claude(cli, monkeypatch):
    work, shared = cli.tmp / "work", cli.tmp / "shared"
    work.mkdir()
    shared.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "../shared")
    llm = cli.HeadlessLLM()
    assert llm.call_text("system", "user")["_provider"] == "claude"
    sent = cli.calls[0][2]["env"]["CLAUDE_CONFIG_DIR"]
    assert os.path.isabs(sent) and os.path.realpath(sent) == os.path.realpath(shared)
    (shared / "remote-settings.json").write_text('{"hooks": {}}')
    assert llm.call_text("system", "user")["_provider"] == "ollama"


def test_the_config_folder_has_one_spelling(cli, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(cli.tmp / DECOMPOSED))
    assert cli._claude_config_dir() == unicodedata.normalize("NFC", str(cli.tmp / DECOMPOSED))
    assert cli._claude_config_dir() != str(cli.tmp / DECOMPOSED)


def test_without_a_config_folder_claude_gets_the_environment_as_it_is(cli, monkeypatch):
    monkeypatch.delenv("CLAUDE_CONFIG_DIR")
    monkeypatch.setenv("HOME", str(cli.tmp))  # not the real one, which may hold policy
    assert cli.HeadlessLLM().call_text("system", "user")["_provider"] == "claude"
    assert cli.calls[0][2]["env"] is None


# answers --------------------------------------------------------------------------------------

def test_the_output_of_a_failed_command_is_not_an_answer(cli):
    cli.replies.update({"claude": (1, "123"), OLLAMA: (0, "456")})
    assert cli.HeadlessLLM().call_text("system", "user") == {"text": "456", "_provider": "ollama"}
    cli.replies[OLLAMA] = (2, "789")
    assert cli.HeadlessLLM().call_text("system", "user") == {"_error": "all providers failed"}


@pytest.mark.parametrize("text", [DEEP, "Here it is: " + DEEP, "Here it is:\n" + DEEP, BIG, "Result:\n" + BIG])
def test_json_that_cannot_be_read_is_a_soft_error(cli, text):
    cli.replies["claude"] = (0, text)
    result = cli.HeadlessLLM().call_json("system", "user")
    assert (result["_error"], result["_provider"]) == ("unparseable_json", "claude")


# notes on stderr ------------------------------------------------------------------------------

class BrokenPipe:
    def write(self, *_):
        raise BrokenPipeError(32, "Broken pipe")

    flush = write


def closed_stream():
    stream = io.StringIO()
    stream.close()
    return stream


@pytest.mark.parametrize("stream", [BrokenPipe, closed_stream, lambda: None])
def test_a_stderr_that_fails_ends_neither_the_build_nor_a_call(cli, monkeypatch, stream):
    llm = cli.HeadlessLLM()
    cached_policy('{"hooks": {}}')(cli)
    monkeypatch.setattr(sys, "stderr", stream())
    assert names(cli) == ["ollama"]
    assert llm.call_text("system", "api_key=abcdef")["_provider"] == "ollama"
    assert "abcdef" not in cli.calls[0][1][-1]


def drain(read_end):
    data = b""
    try:
        while chunk := os.read(read_end, 65536):
            data += chunk
    except BlockingIOError:
        pass
    return data


def fill(descriptor):
    os.set_blocking(descriptor, False)
    try:
        while True:
            os.write(descriptor, b"x" * 4096)
    except BlockingIOError:
        pass
    os.set_blocking(descriptor, True)


def until(condition, seconds=2.0):
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    return condition()


@pytest.fixture
def pipe(monkeypatch):
    """stderr on a pipe. `install(full=True)` fills it first: a reader that reads nothing.
    (Called in the test body: pytest puts its own stderr back when the body starts.)"""
    read_end, write_end = os.pipe()
    os.set_blocking(read_end, False)
    stream = os.fdopen(write_end, "w")

    def install(full=False):
        if full:
            fill(write_end)
        monkeypatch.setattr(sys, "stderr", stream)

    yield type("Pipe", (), {"read": read_end, "fd": write_end, "install": staticmethod(install)})
    drain(read_end)
    time.sleep(0.1)
    drain(read_end)
    stream.close()
    os.close(read_end)


def test_a_note_reaches_a_pipe_as_one_short_line(cli, pipe):
    pipe.install()
    cli._note("a note")
    assert drain(pipe.read) == b"a note\n"
    cli._note("y" * 100_000)
    data = drain(pipe.read)
    assert len(data) == cli._PIPE_BUF and data.endswith(b"y\n")
    assert until(lambda: not cli._copies)
    os.fstat(pipe.fd)  # raises when the writer closed stderr itself


def test_a_call_does_not_wait_for_a_reader_that_reads_nothing(cli, pipe):
    llm = cli.HeadlessLLM()
    cached_policy('{"hooks": {}}')(cli)
    pipe.install(full=True)
    started = time.monotonic()
    assert in_thread(lambda: llm.call_text("system", "user")["_provider"]) == ["ollama"]
    assert time.monotonic() - started < 1.0
    got = []
    assert until(lambda: got.append(drain(pipe.read)) or b"skipped for this call" in b"".join(got))


def test_notes_past_the_queue_size_are_dropped(cli, pipe, monkeypatch):
    monkeypatch.setattr(cli, "_NOTE_QUEUE_SIZE", 2)
    pipe.install(full=True)
    assert in_thread(lambda: [cli._note(f"note {n}") for n in range(6)])
    assert len(cli._copies) == 3  # one in the write that waits, two in the queue
    got = []
    assert until(lambda: got.append(drain(pipe.read)) or not cli._copies)
    got.append(drain(pipe.read))
    assert b"".join(got).replace(b"x", b"") == b"note 0\nnote 1\nnote 2\n"


# forks ----------------------------------------------------------------------------------------

def run_child(body, seconds=3):
    """Fork. The child exits 0 when body() is true, 1 when it is false."""
    pid = os.fork()
    if pid == 0:
        code = 2
        try:
            signal.alarm(seconds)
            code = 0 if body() else 1
        finally:
            os._exit(code)
    status = os.waitpid(pid, 0)[1]
    assert os.WIFEXITED(status), f"the child did not end by itself (status {status})"
    return os.WEXITSTATUS(status)


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_a_child_forked_while_the_writer_lock_is_held_writes_its_note(cli, pipe):
    pipe.install()
    with cli._writer_lock:  # as a thread that starts the writer at the moment of the fork
        assert run_child(lambda: cli._note("from the child") or until(lambda: not cli._copies)) == 0
    assert drain(pipe.read) == b"from the child\n"


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_a_forked_child_closes_the_copies_that_its_parent_queued(cli, pipe):
    pipe.install(full=True)
    for number in range(3):
        cli._note(f"note {number}")
    copies = set(cli._copies)
    assert len(copies) == 3

    def closed():
        for copy in copies:
            try:
                os.fstat(copy)
                return False
            except OSError:
                pass
        return True

    assert run_child(closed) == 0
