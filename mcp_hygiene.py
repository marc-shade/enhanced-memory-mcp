#!/usr/bin/env python3
"""
MCP Tool Hygiene: ToolAnnotations classification + Argument Tolerance Middleware.

Clean-room lift for FastMCP 2.x (`fastmcp>=2.14,<3`):
1. `ToolToleranceMiddleware`: intercepts `on_call_tool` before tool validation:
   - Strips LLM-hallucinated metadata kwargs (`explanation`, `reasoning`,
     `thought`, `rationale`) ONLY when absent from the tool's declared JSON
     schema (never swallows real parameter typos).
   - Coerces stringified JSON arrays/objects/booleans/integers when a model
     passes e.g. `entities='[...]'` or `limit='5'` for a parameter whose schema
     expects `array` / `object` / `boolean` / `integer`.
2. `apply_tool_annotations(app)`: attaches accurate `mcp.types.ToolAnnotations`
   (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint=False`)
   across registered tools so strict MCP clients (e.g. Codex) recognize safe
   read-only tools cleanly.
"""

from __future__ import annotations

import json
import logging
import urllib.parse
from typing import Any, Mapping, Optional

from mcp.types import ToolAnnotations

try:
    from fastmcp.server.middleware import Middleware, MiddlewareContext
except Exception:  # pragma: no cover - fallback when imported without fastmcp
    Middleware = object  # type: ignore[misc, assignment]
    MiddlewareContext = Any  # type: ignore[misc, assignment]

logger = logging.getLogger("enhanced-memory.mcp_hygiene")

# Meta-fields LLMs occasionally hallucinate into tool call arguments.
HALLUCINATED_META_KWARGS: frozenset[str] = frozenset(
    {"explanation", "reasoning", "thought", "rationale"}
)

# Explicit read-only tools (safe to auto-approve; zero state mutation).
_READONLY_EXACT: frozenset[str] = frozenset(
    {
        "search_nodes",
        "semantic_recall",
        "hybrid_recall",
        "search_distilled_strategies",
        "get_memory_status",
        "read_graph",
        "open_nodes",
        "wiki_search",
        "wiki_get_page",
        "wiki_link_graph",
        "living_page_get",
        "living_page_list",
        "living_page_search",
        "living_page_check_retractions",
        "profile_summary",
        "retrieval_diagnostics",
        "tier_health",
        "memory_injection_check",
        "get_visibility",
        "get_owner",
        "evidence_get",
        "evidence_sketch",
        "evidence_search",
        "codegraph_callers",
        "codegraph_callees",
        "codegraph_impact",
        "get_entity_history",
        "memory_diff",
        "list_branches",
        "get_conflicts",
        "detect_conflicts",
        "find_related",
    }
)

_READONLY_PREFIXES: tuple[str, ...] = (
    "get_",
    "list_",
    "search_",
    "read_",
    "find_",
    "check_",
    "inspect_",
    "query_",
    "describe_",
)

_DESTRUCTIVE_KEYWORDS: tuple[str, ...] = (
    "delete",
    "remove",
    "prune",
    "purge",
    "clear",
    "drop",
    "revoke",
    "revert",
    "reset",
    "execute_code",
)

_IDEMPOTENT_WRITE_KEYWORDS: tuple[str, ...] = (
    "upsert",
    "set_",
    "grant_",
    "export_",
    "ingest",
    "backfill",
    "index",
)


def _declared_types(prop_schema: dict[str, Any]) -> set[str]:
    """Collect top-level JSON schema types (handling both `type` and `anyOf`)."""
    types: set[str] = set()
    t = prop_schema.get("type")
    if isinstance(t, str):
        types.add(t)
    elif isinstance(t, list):
        types.update(x for x in t if isinstance(x, str))
    for sub in prop_schema.get("anyOf") or ():
        if isinstance(sub, dict):
            types.update(_declared_types(sub))
    return types


def normalize_tool_arguments(
    arguments: Optional[dict[str, Any]],
    parameters_schema: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """Normalize LLM tool arguments against a tool's JSON Schema.

    Pure function (safe to unit-test directly without spinning up FastMCP).
    """
    if not isinstance(arguments, dict):
        return {}
    if not isinstance(parameters_schema, dict):
        return dict(arguments)

    props = parameters_schema.get("properties")
    if not isinstance(props, dict):
        return dict(arguments)

    out: dict[str, Any] = {}
    for key, val in arguments.items():
        if key not in props and key in HALLUCINATED_META_KWARGS:
            continue

        if key in props and isinstance(val, str):
            expected = _declared_types(props[key])
            # Only coerce when `string` is NOT itself an accepted type.
            if "string" not in expected:
                s = val.strip()
                if "array" in expected and s.startswith("["):
                    try:
                        parsed = json.loads(s)
                        if isinstance(parsed, list):
                            out[key] = parsed
                            continue
                    except ValueError:
                        pass
                if "object" in expected and s.startswith("{"):
                    try:
                        parsed = json.loads(s)
                        if isinstance(parsed, dict):
                            out[key] = parsed
                            continue
                    except ValueError:
                        pass
                if "boolean" in expected and s.lower() in ("true", "false"):
                    out[key] = s.lower() == "true"
                    continue
                if "integer" in expected and (s.isdigit() or (s.startswith("-") and s[1:].isdigit())):
                    try:
                        out[key] = int(s)
                        continue
                    except ValueError:
                        pass

        out[key] = val
    return out


class ToolToleranceMiddleware(Middleware):
    """FastMCP 2.x middleware normalizing stringified JSON args & meta kwargs."""

    def __init__(self, app: Any) -> None:
        self._app = app

    def _schema_for(self, tool_name: str) -> Optional[dict[str, Any]]:
        tm = getattr(self._app, "_tool_manager", None)
        tools = getattr(tm, "_tools", None) if tm is not None else None
        if not isinstance(tools, dict):
            return None
        tool = tools.get(tool_name)
        if tool is None:
            return None
        params = getattr(tool, "parameters", None)
        return params if isinstance(params, dict) else None

    async def on_call_tool(self, context: Any, call_next: Any) -> Any:
        msg = getattr(context, "message", None)
        if msg is not None and isinstance(getattr(msg, "arguments", None), dict):
            schema = self._schema_for(getattr(msg, "name", ""))
            if schema is not None:
                normalized = normalize_tool_arguments(msg.arguments, schema)
                if normalized != msg.arguments:
                    msg.arguments = normalized
        return await call_next(context)


def classify_tool_annotations(tool_name: str) -> ToolAnnotations:
    """Classify a tool name into MCP `ToolAnnotations` (read-only vs write/destructive)."""
    name = (tool_name or "").strip().lower()
    if name in _READONLY_EXACT or (
        name.startswith(_READONLY_PREFIXES)
        and not any(kw in name for kw in _DESTRUCTIVE_KEYWORDS)
    ):
        return ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        )
    if any(kw in name for kw in _DESTRUCTIVE_KEYWORDS):
        return ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=False,
            openWorldHint=False,
        )
    idempotent = any(kw in name for kw in _IDEMPOTENT_WRITE_KEYWORDS)
    return ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=idempotent,
        openWorldHint=False,
    )


def apply_tool_annotations(app: Any) -> dict[str, int]:
    """Attach `ToolAnnotations` to every registered tool lacking explicit annotations."""
    tm = getattr(app, "_tool_manager", None)
    tools = getattr(tm, "_tools", None) if tm is not None else None
    if not isinstance(tools, dict):
        return {"annotated": 0, "readonly": 0, "destructive": 0}

    annotated = 0
    readonly = 0
    destructive = 0
    for name, tool in tools.items():
        if getattr(tool, "annotations", None) is None:
            ann = classify_tool_annotations(name)
            tool.annotations = ann
            annotated += 1
            if ann.readOnlyHint:
                readonly += 1
            if ann.destructiveHint:
                destructive += 1
    return {"annotated": annotated, "readonly": readonly, "destructive": destructive}


def install_mcp_hygiene(app: Any) -> dict[str, int]:
    """Install `ToolToleranceMiddleware` and classify `ToolAnnotations` on `app`."""
    if hasattr(app, "add_middleware"):
        app.add_middleware(ToolToleranceMiddleware(app))
    stats = apply_tool_annotations(app)
    logger.info(
        "MCP hygiene installed: middleware active, annotated=%d (readonly=%d, destructive=%d)",
        stats["annotated"],
        stats["readonly"],
        stats["destructive"],
    )
    return stats


# --------------------------------------------------------------------------- #
# Loopback HTTP DNS-Rebinding & Browser CSRF Guard (ASGI Middleware)
# --------------------------------------------------------------------------- #

_LOOPBACK_HOSTNAMES: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def _parse_host_header(raw_host: str) -> tuple[Optional[str], Optional[int]]:
    """Parse an HTTP `Host` header into `(hostname_lower, port_or_None)`."""
    h = (raw_host or "").strip()
    if not h or any(c.isspace() for c in h) or "/" in h or "@" in h:
        return None, None
    try:
        parsed = urllib.parse.urlsplit(f"http://{h}")
        if parsed.netloc != h or not parsed.hostname:
            return None, None
        return parsed.hostname.lower(), parsed.port
    except ValueError:
        return None, None


def _is_loopback_origin(raw_origin: str) -> bool:
    try:
        parsed = urllib.parse.urlsplit(raw_origin.strip())
    except ValueError:
        return False
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    return (parsed.hostname or "").lower() in _LOOPBACK_HOSTNAMES


def validate_loopback_http_headers(
    headers: Mapping[str, str],
    *,
    expected_host: str = "127.0.0.1",
    expected_port: Optional[int] = None,
    allow_browser_origins: bool = False,
) -> tuple[bool, str]:
    """Fail-closed loopback HTTP header validation against DNS rebinding & CSRF.

    - Requires a valid loopback `Host` header (`127.0.0.1`, `localhost`, `[::1]`)
      whose port (if present) matches `expected_port`.
    - Rejects browser-originated headers (`Origin`, `Referer`, `Sec-Fetch-Site`,
      `Sec-Fetch-Mode`) by default so malicious web pages cannot drive local MCP
      endpoints over loopback. Setting `allow_browser_origins=True` permits
      explicitly loopback `Origin` headers while still blocking cross-site requests.
    """
    norm: dict[str, str] = {}
    for k, v in (headers or {}).items():
        lk = str(k).strip().lower()
        if lk in norm:
            # Duplicate security-sensitive headers fail closed.
            if lk in ("host", "origin", "referer", "sec-fetch-site", "sec-fetch-mode"):
                return False, f"duplicate_{lk}_header"
        norm[lk] = str(v).strip()

    raw_host = norm.get("host", "")
    hostname, port = _parse_host_header(raw_host)
    if hostname is None or hostname not in _LOOPBACK_HOSTNAMES:
        return False, f"forbidden_host:{raw_host[:64]}"
    if expected_port is not None and port is not None and int(port) != int(expected_port):
        return False, f"forbidden_port:{port}"

    sec_fetch_site = norm.get("sec-fetch-site", "").lower()
    sec_fetch_mode = norm.get("sec-fetch-mode", "").lower()
    origin = norm.get("origin", "")
    referer = norm.get("referer", "")

    if not allow_browser_origins:
        if origin:
            return False, "browser_origin_forbidden"
        if referer:
            return False, "browser_referer_forbidden"
        if sec_fetch_site:
            return False, f"browser_sec_fetch_site_forbidden:{sec_fetch_site[:32]}"
        if sec_fetch_mode:
            return False, f"browser_sec_fetch_mode_forbidden:{sec_fetch_mode[:32]}"
    else:
        if sec_fetch_site and sec_fetch_site not in ("same-origin", "none"):
            return False, f"cross_site_forbidden:{sec_fetch_site[:32]}"
        if origin and not _is_loopback_origin(origin):
            return False, "non_loopback_origin_forbidden"
        if referer and not _is_loopback_origin(referer):
            return False, "non_loopback_referer_forbidden"

    return True, "ok"


class LoopbackHttpGuardMiddleware:
    """Pure ASGI middleware enforcing loopback Host and blocking browser CSRF."""

    def __init__(
        self,
        app: Any,
        *,
        expected_host: str = "127.0.0.1",
        expected_port: Optional[int] = None,
        allow_browser_origins: bool = False,
    ) -> None:
        self.app = app
        self.expected_host = expected_host
        self.expected_port = expected_port
        self.allow_browser_origins = bool(allow_browser_origins)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        scope_type = scope.get("type")
        if scope_type not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        header_list = scope.get("headers") or ()
        headers_map: dict[str, str] = {}
        duplicate_key: Optional[str] = None
        for raw_k, raw_v in header_list:
            k = raw_k.decode("latin-1").strip().lower()
            v = raw_v.decode("latin-1").strip()
            if k in headers_map and k in (
                "host",
                "origin",
                "referer",
                "sec-fetch-site",
                "sec-fetch-mode",
            ):
                duplicate_key = k
                break
            headers_map[k] = v

        if duplicate_key is not None:
            ok, reason = False, f"duplicate_{duplicate_key}_header"
        else:
            ok, reason = validate_loopback_http_headers(
                headers_map,
                expected_host=self.expected_host,
                expected_port=self.expected_port,
                allow_browser_origins=self.allow_browser_origins,
            )

        if not ok:
            logger.warning("LoopbackHttpGuard blocked %s request: %s", scope_type, reason)
            if scope_type == "websocket":
                await send({"type": "websocket.close", "code": 1008})
                return
            payload = json.dumps({"error": "forbidden", "reason": reason}).encode("utf-8")
            await send(
                {
                    "type": "http.response.start",
                    "status": 403,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(payload)).encode("ascii")),
                        (b"cache-control", b"no-store"),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": payload})
            return

        await self.app(scope, receive, send)


def build_loopback_http_middleware(
    expected_host: str = "127.0.0.1",
    expected_port: Optional[int] = None,
    *,
    allow_browser_origins: bool = False,
) -> list[Any]:
    """Return a Starlette Middleware list wrapping `LoopbackHttpGuardMiddleware`."""
    from starlette.middleware import Middleware as StarletteMiddleware

    return [
        StarletteMiddleware(
            LoopbackHttpGuardMiddleware,
            expected_host=expected_host,
            expected_port=expected_port,
            allow_browser_origins=allow_browser_origins,
        )
    ]
