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
from typing import Any, Optional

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
