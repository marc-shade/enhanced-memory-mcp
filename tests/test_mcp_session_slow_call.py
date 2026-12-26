"""McpSession must get the answer of a tool call slower than 5 s, and must
raise (never hang) when a call outlives its timeout.

Real path: a real FastMCP server in a subprocess on stateless streamable HTTP
(the live server's transport) and the real fastmcp client inside McpSession.
Measured 2026-11-12, fastmcp 2.14.1: a client built without a timeout dropped
the connection at 5 s and then waited forever, so the canary, the reconcile job
and the lifecycle runner would each hang on any slow tool.

Gaps / not covered: only the Python fastmcp client is exercised; Claude Code's
own MCP client is a different implementation and is not tested here.
"""

import asyncio
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ops"))
import memory_canary as mc  # noqa: E402

SERVER = '''
import asyncio, sys
from fastmcp import FastMCP
app = FastMCP("slow")

@app.tool()
async def slow(seconds: float) -> dict:
    await asyncio.sleep(seconds)
    return {"slept": seconds}

app.run(transport="streamable-http", host="127.0.0.1", port=int(sys.argv[1]), stateless_http=True, show_banner=False)
'''


@pytest.fixture(scope="module")
def slow_server(tmp_path_factory):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    script = tmp_path_factory.mktemp("slowsrv") / "srv.py"
    script.write_text(SERVER)
    proc = subprocess.Popen(
        [sys.executable, str(script), str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    deadline = time.time() + 20
    while time.time() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
            break
        except OSError:
            time.sleep(0.2)
    else:
        proc.kill()
        pytest.fail("slow test server did not start")
    yield f"http://127.0.0.1:{port}/mcp"
    proc.terminate()
    proc.wait(timeout=10)


def test_a_call_slower_than_five_seconds_gets_its_answer(slow_server):
    async def go():
        async with mc.McpSession(slow_server, timeout=30) as s:
            return await s.call("slow", {"seconds": 6.5})

    start = time.time()
    res = asyncio.run(asyncio.wait_for(go(), timeout=25))
    assert res == {"slept": 6.5}
    assert 6.0 < time.time() - start < 15


def test_a_call_that_outlives_the_timeout_raises_instead_of_hanging(slow_server):
    async def go():
        async with mc.McpSession(slow_server, timeout=2) as s:
            return await s.call("slow", {"seconds": 8})

    start = time.time()
    with pytest.raises(Exception) as err:
        asyncio.run(asyncio.wait_for(go(), timeout=20))
    assert time.time() - start < 9  # raised near the 2 s timeout, not at the outer 20 s
    assert not isinstance(err.value, (asyncio.TimeoutError, TimeoutError)) or "no answer" in str(err.value)


def test_default_timeout_comes_from_the_environment_and_bad_values_are_refused(monkeypatch):
    monkeypatch.delenv(mc.MCP_CALL_TIMEOUT_ENV, raising=False)
    assert mc.McpSession("http://x")._timeout == mc.MCP_CALL_TIMEOUT_DEFAULT > 5
    monkeypatch.setenv(mc.MCP_CALL_TIMEOUT_ENV, "42")
    assert mc.McpSession("http://x")._timeout == 42.0
    for bad in ("zero", "0", "-3"):
        monkeypatch.setenv(mc.MCP_CALL_TIMEOUT_ENV, bad)
        with pytest.raises(mc.StageFailure):
            mc.McpSession("http://x")
