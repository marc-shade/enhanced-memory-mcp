#!/usr/bin/env python3
"""
Memory Database Client - Unix Socket Client for concurrent access

Connects to memory-db service via Unix socket for lock-free concurrent access.
Allows multiple MCP servers and subagents to access memory simultaneously.
"""

import asyncio
import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Any, Optional


class MemoryServiceError(ConnectionError):
    """The memory-db service could not be reached or did not answer.

    Subclasses ConnectionError (an OSError) so existing handlers for socket
    failures keep catching it. `retryable` is True only when the request
    cannot have been processed or the failure was a dropped connection.
    """

    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


_WRAPPED: Dict[type, type] = {}


def _service_error(
    exc: Exception, message: str, retryable: bool
) -> "MemoryServiceError":
    """Build a MemoryServiceError that is also an instance of the original
    exception type (ConnectionRefusedError, FileNotFoundError,
    json.JSONDecodeError), so callers that already catch those keep working."""
    base = type(exc)
    cls = _WRAPPED.get(base)
    if cls is None:
        try:
            cls = type(base.__name__, (MemoryServiceError, base), {})
        except TypeError:
            cls = MemoryServiceError
        _WRAPPED[base] = cls
    err = cls.__new__(cls)
    Exception.__init__(err, message)
    err.args = (message,)
    err.retryable = retryable
    if isinstance(exc, ValueError) and hasattr(exc, "pos"):
        err.msg, err.doc, err.pos = message, exc.doc, exc.pos
        err.lineno, err.colno = exc.lineno, exc.colno
    return err


class MemoryClient:
    """Client for memory-db Unix socket service"""

    DEFAULT_SOCKET_PATH = "/tmp/memory-db.sock"

    def __init__(self, socket_path: Optional[str] = None):
        """Connect to the memory-db socket.

        Resolution order: the explicit argument, then MEMORY_DB_SOCKET_PATH,
        then the default. Defaulting here rather than at each call site means
        every consumer honours the environment -- api/memory.py built clients
        with no argument and so always reached the default socket regardless of
        how the daemon was configured.
        """
        self.socket_path = (
            socket_path
            or os.environ.get("MEMORY_DB_SOCKET_PATH")
            or self.DEFAULT_SOCKET_PATH
        )

    # Methods that only read: safe to repeat after a connection failure.
    # Everything else (create_entities in particular) is never retried, because
    # the first attempt may have been committed before the connection dropped.
    IDEMPOTENT_METHODS = frozenset({"search_nodes", "get_memory_status", "ping"})

    @staticmethod
    def _env_seconds(name: str, default: float) -> float:
        raw = os.environ.get(name)
        if raw is None or raw == "":
            return default
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(f"{name} must be a number of seconds, got {raw!r}")
        if value <= 0:
            raise ValueError(f"{name} must be > 0, got {raw!r}")
        return value

    async def _send_request(
        self, method: str, params: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """Send request to memory-db service and get response.

        Bounded by MEMORY_DB_CONNECT_TIMEOUT (default 5s) and
        MEMORY_DB_RESPONSE_TIMEOUT (default 60s, covers write plus the whole
        response). Idempotent reads get one retry after a connection failure.
        Failures raise MemoryServiceError naming the socket.
        """
        if params is None:
            params = {}

        connect_timeout = self._env_seconds("MEMORY_DB_CONNECT_TIMEOUT", 5.0)
        response_timeout = self._env_seconds("MEMORY_DB_RESPONSE_TIMEOUT", 60.0)
        attempts = 2 if method in self.IDEMPOTENT_METHODS else 1

        last_error: Optional[BaseException] = None
        for attempt in range(attempts):
            try:
                return await self._attempt(
                    method, params, connect_timeout, response_timeout
                )
            except MemoryServiceError as exc:
                if not exc.retryable:
                    raise
                last_error = exc
        assert last_error is not None
        raise last_error

    async def _attempt(
        self,
        method: str,
        params: Dict[str, Any],
        connect_timeout: float,
        response_timeout: float,
    ) -> Dict[str, Any]:
        request_data = json.dumps({"method": method, "params": params}).encode()

        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_unix_connection(self.socket_path),
                timeout=connect_timeout,
            )
        except asyncio.TimeoutError as exc:
            raise MemoryServiceError(
                f"timed out after {connect_timeout}s connecting to memory-db "
                f"socket {self.socket_path}",
                retryable=True,
            ) from exc
        except OSError as exc:
            raise _service_error(
                exc,
                f"cannot connect to memory-db socket {self.socket_path}: {exc}",
                True,
            ) from exc

        async def _exchange() -> bytes:
            writer.write(request_data)
            await writer.drain()
            # Half-close so a service that reads to EOF knows the request is
            # complete. A service that answers on the first complete JSON
            # document ignores it, so this is safe against old services.
            try:
                writer.write_eof()
            except (OSError, RuntimeError, AttributeError):
                pass
            chunks = []
            while True:
                chunk = await reader.read(1024 * 1024)  # 1MB chunks
                if not chunk:
                    break
                chunks.append(chunk)
            return b"".join(chunks)

        try:
            try:
                response_data = await asyncio.wait_for(
                    _exchange(), timeout=response_timeout
                )
            except asyncio.TimeoutError as exc:
                raise MemoryServiceError(
                    f"no response within {response_timeout}s from memory-db "
                    f"socket {self.socket_path} (method {method})",
                    retryable=False,
                ) from exc
            except OSError as exc:
                raise _service_error(
                    exc,
                    f"connection to memory-db socket {self.socket_path} failed "
                    f"during {method}: {exc}",
                    True,
                ) from exc

            if not response_data:
                raise _service_error(
                    json.JSONDecodeError("empty response", "", 0),
                    f"memory-db socket {self.socket_path} closed without a "
                    f"response to {method}",
                    True,
                )
            try:
                return json.loads(response_data.decode())
            except ValueError as exc:
                raise _service_error(
                    exc,
                    f"malformed response from memory-db socket "
                    f"{self.socket_path} to {method}: {exc}",
                    False,
                ) from exc
        finally:
            writer.close()
            try:
                await asyncio.wait_for(writer.wait_closed(), timeout=connect_timeout)
            except (asyncio.TimeoutError, OSError):
                pass

    def _send_request_sync(
        self, method: str, params: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """Synchronous version for non-async contexts"""
        # The server runs the code of execute_code inside its event loop, and there
        # asyncio.run() is refused. A thread of its own has no running loop. Do not wait
        # for the thread: the time limit of the sandbox must end this call too. Until then a
        # daemon that hangs holds up the whole server, because its event loop runs this.
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            return pool.submit(asyncio.run, self._send_request(method, params)).result()
        finally:
            pool.shutdown(wait=False)

    async def create_entities(self, entities: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Create entities (async)"""
        return await self._send_request("create_entities", {"entities": entities})

    def create_entities_sync(self, entities: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Create entities (sync)"""
        return self._send_request_sync("create_entities", {"entities": entities})

    async def search_nodes(
        self,
        query: str,
        limit: int = 10,
        viewer_agent: Optional[str] = None,
        scope: Optional[str] = None,
        match: Optional[str] = None,
        session_id: Optional[str] = None,
        session_id_source: Optional[str] = None,
        record_telemetry: bool = True,
    ) -> Dict[str, Any]:
        """Search entities (async). scope restricts to one project folder.

        match="any" ORs the content terms (for natural-language questions);
        the default requires all terms. A service that predates the parameter
        ignores it and answers with all-terms matching. Set record_telemetry=False
        for offline evaluations so benchmark queries do not write to retrieval_log.
        """
        params: Dict[str, Any] = {
            "query": query,
            "limit": limit,
            "viewer_agent": viewer_agent,
            "scope": scope,
        }
        if match:
            params["match"] = match
        if session_id:
            params["session_id"] = session_id
        if session_id_source:
            params["session_id_source"] = session_id_source
        if record_telemetry is False:
            params["record_telemetry"] = False
        return await self._send_request("search_nodes", params)

    def search_nodes_sync(
        self,
        query: str,
        limit: int = 10,
        viewer_agent: Optional[str] = None,
        scope: Optional[str] = None,
        session_id: Optional[str] = None,
        session_id_source: Optional[str] = None,
        record_telemetry: bool = True,
    ) -> Dict[str, Any]:
        """Search entities (sync). scope restricts to one project folder."""
        params: Dict[str, Any] = {
            "query": query,
            "limit": limit,
            "viewer_agent": viewer_agent,
            "scope": scope,
        }
        if session_id:
            params["session_id"] = session_id
        if session_id_source:
            params["session_id_source"] = session_id_source
        if record_telemetry is False:
            params["record_telemetry"] = False
        return self._send_request_sync("search_nodes", params)

    async def get_memory_status(self) -> Dict[str, Any]:
        """Get memory status (async)"""
        return await self._send_request("get_memory_status")

    def get_memory_status_sync(self) -> Dict[str, Any]:
        """Get memory status (sync)"""
        return self._send_request_sync("get_memory_status")

    async def ping(self) -> Dict[str, Any]:
        """Ping server (async)"""
        return await self._send_request("ping")

    def ping_sync(self) -> Dict[str, Any]:
        """Ping server (sync)"""
        return self._send_request_sync("ping")


# Global client instance
_client: Optional[MemoryClient] = None


def get_client() -> MemoryClient:
    """Get or create global memory client"""
    global _client
    if _client is None:
        _client = MemoryClient()
    return _client


# Convenience functions for easy migration
def create_entities(entities: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Create entities - synchronous wrapper"""
    client = get_client()
    return client.create_entities_sync(entities)


def search_nodes(query: str, limit: int = 10) -> Dict[str, Any]:
    """Search entities - synchronous wrapper"""
    client = get_client()
    return client.search_nodes_sync(query, limit)


def get_memory_status() -> Dict[str, Any]:
    """Get memory status - synchronous wrapper"""
    client = get_client()
    return client.get_memory_status_sync()
