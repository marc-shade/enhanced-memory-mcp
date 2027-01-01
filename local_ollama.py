#!/usr/bin/env python3
"""Guarded client for Ollama: local servers and local models only. Standard library only.

An Ollama server can forward a request to a cloud model, and `ollama run` downloads a model that
is not installed. Text from stored memories must do neither by accident, so the callers that send
such text go through this file.

Rules, for every request that this file sends (model lists and chats alike):

- The endpoints are tried in order: MEMORY_OLLAMA_ENDPOINTS (base URLs with commas between them),
  else MEMORY_OLLAMA_URL (one base URL), else http://127.0.0.1:11434.
- An endpoint is plain http to a local address: loopback or private. A host name, such as
  host.containers.internal or host.docker.internal from inside a container, is looked up once, just
  before the connection is made. When one of its addresses is not local, no connection is made.
  The connection then goes to an address that was checked, not to the name.
- Redirects are not followed, and proxy settings in the environment are ignored.
- A model is not used when its tag ends in "cloud", or when the server's own list marks it as
  remote (`remote_host` / `remote_model`): Ollama forwards such a model whatever it is called. A
  model is called only after the server's list shows it as a local model. Nothing is downloaded.
- A connection error, a timeout, a cut-off reply, a reply of another shape than Ollama's (an error
  body sent with HTTP 200 is one), a redirect, HTTP 408, 429 or 5xx: the next endpoint is tried. Any
  other HTTP 4xx is an error in the request itself: the call stops, and OllamaRequestError carries
  the server's text.
- One call has one time budget. Each endpoint gets what is left, divided by the number of
  endpoints that are not tried yet, so a stalled server cannot use up the time of the next one.
  The lookup of a name and a reply that arrives in small pieces count against that share too.

    from local_ollama import LocalOllama
    reply = LocalOllama().chat_reply("qwen3:8b", prompt="Say pong", timeout=60)
    reply["content"], reply["endpoint"]

    python3 local_ollama.py                                 # each endpoint and its local models
    python3 local_ollama.py [--budget S] run MODEL PROMPT   # one call, without a thinking phase

Gaps / not covered: whether a model is remote is read from the server's own list. A name lookup
cannot be stopped: when its time is up the call goes on, and the lookup ends in a thread of its own.
An address of the shared range 100.64.0.0/10, which some overlay networks use, does not count as
local.
"""

import http.client
import ipaddress
import json
import os
import queue
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, Iterable, List, Optional

DEFAULT_ENDPOINT = "http://127.0.0.1:11434"
TAGS_TIMEOUT = 3.0
RETRYABLE_STATUS = (408, 429)
# "This endpoint gave no usable answer": connection errors and timeouts (OSError), unreadable JSON
# (ValueError), replies nested too deeply to read (RecursionError), and cut-off or malformed HTTP
# such as http.client.IncompleteRead, which is neither an OSError nor a ValueError.
TRANSPORT_ERRORS = (OSError, ValueError, RecursionError, http.client.HTTPException)


class OllamaRequestError(Exception):
    """A server refused the request itself (HTTP 4xx); another one would refuse it too."""


class EndpointNotLocal(OSError):
    """A host name has an address that is not local. Nothing was sent."""


def is_cloud_tag(model: str) -> bool:
    """True for a tag that Ollama forwards to its cloud (`x:cloud`, `x:20b-cloud`, any case)."""
    return model.strip().lower().endswith("cloud")


def is_remote_entry(entry: Dict) -> bool:
    """True for a model-list entry that Ollama forwards elsewhere, whatever its name."""
    return bool(entry.get("remote_host") or entry.get("remote_model")) or is_cloud_tag(entry["name"])


def is_local_address(text: str) -> bool:
    """True for a loopback or private IP address."""
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        return False
    address = getattr(address, "ipv4_mapped", None) or address  # ::ffff:8.8.8.8 is 8.8.8.8
    return address.is_loopback or address.is_private


def allowed_endpoint(url: str) -> bool:
    """True for a base URL that may be tried: plain http, no login, no path, and a local address or
    a host name. The addresses of a name are checked when the connection is made."""
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname or ""
        parts.port  # raises ValueError on a malformed port
    except ValueError:
        return False
    if parts.scheme != "http" or parts.username or parts.password or not host:
        return False
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        return False
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return host != "ollama.com" and not host.endswith(".ollama.com")
    return is_local_address(host)


def _lookup(host: str, port: int, timeout: Optional[float]) -> List[tuple]:
    """socket.getaddrinfo, which has no timeout of its own, for at most `timeout` seconds."""
    answer: "queue.SimpleQueue[object]" = queue.SimpleQueue()

    def ask() -> None:
        try:
            answer.put(socket.getaddrinfo(host, port, type=socket.SOCK_STREAM))
        except Exception as error:  # raised below, in the thread of the caller
            answer.put(error)

    threading.Thread(target=ask, name="ollama-lookup", daemon=True).start()
    try:
        found = answer.get(timeout=timeout)
    except queue.Empty:
        raise TimeoutError(f"the lookup of {host} took too long") from None
    if isinstance(found, Exception):
        raise found
    return found


class _DeadlineSocket(socket.socket):
    """All that is sent and read has to be done at one moment. The timeout of a plain socket starts
    anew with each read, so a server that sends one byte at a time could hold a caller for ever."""

    deadline: Optional[float] = None

    def _set_time_left(self) -> None:
        if self.deadline is not None:
            left = self.deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("the time for this request is up")
            self.settimeout(left)

    def sendall(self, *args):
        self._set_time_left()
        return super().sendall(*args)

    def recv_into(self, *args):
        self._set_time_left()
        return super().recv_into(*args)


class _LocalConnection(http.client.HTTPConnection):
    """Connects to an address that was checked. A name is not looked up a second time, so it cannot
    get another address between the check and the connection. The timeout is for the whole request."""

    def connect(self) -> None:
        deadline = None if self.timeout is None else time.monotonic() + self.timeout
        found = _lookup(self.host, self.port, self.timeout)
        addresses = list(dict.fromkeys(info[4][0] for info in found))
        outside = [address for address in addresses if not is_local_address(address)]
        if outside:
            raise EndpointNotLocal(f"{self.host} has the address {outside[0]}, which is not local")
        failure: Optional[OSError] = None
        for address in addresses:
            left = None if deadline is None else deadline - time.monotonic()
            if left is not None and left <= 0:
                break
            try:
                plain = socket.create_connection((address, self.port), left)
                self.sock = _DeadlineSocket(fileno=plain.detach())
                self.sock.deadline = deadline
                return
            except OSError as error:
                failure = error
        raise failure or TimeoutError(f"no time left to connect to {self.host}")


class _LocalHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(_LocalConnection, req)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Turns every redirect into an HTTPError with its 3xx code instead of following it."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect, _LocalHandler)


def _get_json(url: str, timeout: float) -> object:
    with _OPENER.open(url, timeout=timeout) as response:
        return json.loads(response.read())


def _post_json(url: str, payload: Dict, timeout: float) -> object:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with _OPENER.open(request, timeout=timeout) as response:
        return json.loads(response.read())


def _skips_endpoint(error: Exception) -> bool:
    """True when the error means "try the next endpoint", False when the request is wrong."""
    if isinstance(error, urllib.error.HTTPError):
        return error.code >= 500 or error.code in RETRYABLE_STATUS or 300 <= error.code < 400
    return isinstance(error, TRANSPORT_ERRORS)


def _refusal(endpoint: str, what: str, error: urllib.error.HTTPError) -> OllamaRequestError:
    try:
        detail = error.read().decode(errors="replace")[:300]
    except (*TRANSPORT_ERRORS, AttributeError) as unreadable:
        # The status arrived and the body did not: the refusal stands, without its text.
        detail = f"(body unreadable: {type(unreadable).__name__})"
    return OllamaRequestError(f"{endpoint} {what}: HTTP {error.code}: {detail}")


def _describe(error: Exception) -> str:
    if isinstance(error, urllib.error.HTTPError):
        return f"HTTP {error.code}"
    if isinstance(error, urllib.error.URLError) and isinstance(error.reason, Exception):
        error = error.reason
    return str(error) if isinstance(error, EndpointNotLocal) else type(error).__name__


def _model_entries(listing: object) -> List[Dict]:
    """The entries of an /api/tags reply. Raises ValueError for a reply of any other shape."""
    models = listing.get("models") if isinstance(listing, dict) else None
    if not isinstance(models, list):
        raise ValueError("the model list has no models array")
    return [
        entry for entry in models
        if isinstance(entry, dict) and isinstance(entry.get("name"), str) and entry["name"]
    ]


def _reply_content(reply: object) -> str:
    """The text of an /api/chat reply. Raises ValueError for a reply of any other shape."""
    message = reply.get("message") if isinstance(reply, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise ValueError("the chat reply has no message content")
    return content


def listed_name(model: str, names: Iterable[str]) -> Optional[str]:
    """`model` as the list names it, or None. As in Ollama, a name without a tag means :latest."""
    wanted = model if ":" in model.rsplit("/", 1)[-1] else f"{model}:latest"
    return next((name for name in names if name in (model, wanted)), None)


def _endpoints_from_environment() -> List[str]:
    return (
        os.environ.get("MEMORY_OLLAMA_ENDPOINTS") or os.environ.get("MEMORY_OLLAMA_URL") or ""
    ).split(",")


class LocalOllama:
    """Calls a named local model at the first endpoint that has it and answers."""

    def __init__(self, endpoints: Optional[Iterable[str]] = None):
        """`endpoints` takes the place of the environment variables. An endpoint that is not
        allowed goes to `rejected_endpoints`. A list with no allowed endpoint stays empty and does
        not fall back to the default, so that a wrong setting is seen."""
        given = _endpoints_from_environment() if endpoints is None else endpoints
        listed = [url.strip().rstrip("/") for url in given if url and url.strip()]
        self.rejected_endpoints = [url for url in listed if not allowed_endpoint(url)]
        self.endpoints = [url for url in listed if allowed_endpoint(url)] if listed else [DEFAULT_ENDPOINT]

    def local_models(self, endpoint: str, timeout: float = TAGS_TIMEOUT) -> List[str]:
        """The names of the local models that an endpoint lists. Raises the error of the request;
        a 4xx other than 408 and 429 becomes OllamaRequestError."""
        if not allowed_endpoint(endpoint):
            raise ValueError(f"endpoint not allowed: {endpoint}")
        try:
            listing = _get_json(f"{endpoint}/api/tags", timeout)
        except urllib.error.HTTPError as error:
            if _skips_endpoint(error):
                raise
            raise _refusal(endpoint, "model list", error) from error
        return [entry["name"] for entry in _model_entries(listing) if not is_remote_entry(entry)]

    def chat_reply(
        self,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        options: Optional[Dict] = None,
        timeout: float = 600.0,
        think: Optional[bool] = None,
    ) -> Dict:
        """One chat call; returns {"content", "model", "endpoint", "reply"}.

        `timeout` is the budget of the whole call, over all endpoints. `think` switches the thinking
        phase of a model on or off; None leaves it to the server. Raises ValueError when no endpoint
        answered, OllamaRequestError when a server refused the request itself.
        """
        if is_cloud_tag(model):
            raise ValueError(f"'{model}' is a cloud tag; only local models are used")
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        deadline = time.monotonic() + timeout
        failures = [f"{url}: not a local endpoint" for url in self.rejected_endpoints]
        for index, endpoint in enumerate(self.endpoints):
            left = deadline - time.monotonic()
            if left <= 0:
                failures.append(f"{endpoint}: the time budget is spent")
                break
            share_ends = time.monotonic() + left / (len(self.endpoints) - index)
            try:
                present = self.local_models(endpoint, min(TAGS_TIMEOUT, share_ends - time.monotonic()))
            except TRANSPORT_ERRORS as error:
                failures.append(f"{endpoint} model list: {_describe(error)}")
                continue
            name = listed_name(model, present)
            if name is None:
                failures.append(f"{endpoint}: '{model}' is not installed as a local model")
                continue
            left = share_ends - time.monotonic()
            if left <= 0:
                failures.append(f"{endpoint}: its share of the time budget is spent")
                continue
            payload = {"model": name, "messages": messages, "stream": False}
            if options:
                payload["options"] = options
            if think is not None:
                payload["think"] = think
            try:
                reply = _post_json(f"{endpoint}/api/chat", payload, left)
                content = _reply_content(reply)
            except urllib.error.HTTPError as error:
                if not _skips_endpoint(error):
                    raise _refusal(endpoint, name, error) from error
                failures.append(f"{endpoint} {name}: {_describe(error)}")
                continue
            except TRANSPORT_ERRORS as error:
                failures.append(f"{endpoint} {name}: {_describe(error)}")
                continue
            return {"content": content, "model": name, "endpoint": endpoint, "reply": reply}
        raise ValueError(f"no local Ollama server answered for '{model}': {'; '.join(failures)}")


def main(argv: List[str]) -> int:
    usage = "usage: local_ollama.py [--budget SECONDS] [run MODEL PROMPT]"
    budget = 600.0
    if len(argv) >= 2 and argv[0] == "--budget":
        try:
            budget = float(argv[1])
        except ValueError:
            print(usage, file=sys.stderr)
            return 2
        argv = argv[2:]
    client = LocalOllama()
    if argv:
        if len(argv) != 3 or argv[0] != "run":
            print(usage, file=sys.stderr)
            return 2
        try:
            # A thinking phase can use up the whole budget before the first word of the answer.
            print(client.chat_reply(argv[1], argv[2], timeout=budget, think=False)["content"])
        except (ValueError, OllamaRequestError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        return 0
    for url in client.rejected_endpoints:
        print(f"{url}: not a local endpoint")
    answered = 0
    for endpoint in client.endpoints:
        try:
            names = client.local_models(endpoint)
        except (*TRANSPORT_ERRORS, OllamaRequestError) as error:
            print(f"{endpoint}: {error if isinstance(error, OllamaRequestError) else _describe(error)}")
            continue
        answered += 1
        print(f"{endpoint}: {', '.join(names) or 'no local model'}")
    return 0 if answered else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
