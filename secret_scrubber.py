#!/usr/bin/env python3
"""
Default-on write-time secret and PII scrubber for enhanced-memory-mcp.

Scans ALL write fields (`observations`, `context`, `metadata`, `content`,
`raw_data_pointer`, and nested lists/dicts) before compression, SQLite write,
LLM contextual enrichment, or Qdrant vector indexing.

Policy via environment variables:
  ENHANCED_MEMORY_SECRET_ACTION   "redact" (default) | "block" | "off"
  ENHANCED_MEMORY_SECRET_EXCLUDE  optional comma-separated pattern labels to skip

Never logs or returns raw matched secret values; hits carry only the pattern
label and a short redacted fingerprint (e.g. `ghp_...AAAA` or `[redacted]`).
"""

from __future__ import annotations

import copy
import os
import re
from dataclasses import dataclass, field
from typing import Any, Collection, Optional

_BOUNDARY_L = r"(?<![A-Za-z0-9_])"
_BOUNDARY_R = r"(?![A-Za-z0-9_])"

# 46 compiled patterns using ASCII boundaries so CJK/adjacent tokens still match.
_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    # Private keys (multiline)
    (
        "private_key_pem",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
    ),
    # AI & LLM providers (specific prefixes before generic sk-)
    ("anthropic_key", re.compile(_BOUNDARY_L + r"sk-ant-[A-Za-z0-9_-]{16,}" + _BOUNDARY_R)),
    ("openai_project_key", re.compile(_BOUNDARY_L + r"sk-proj-[A-Za-z0-9_-]{20,}" + _BOUNDARY_R)),
    ("openai_admin_key", re.compile(_BOUNDARY_L + r"sk-admin-[A-Za-z0-9_-]{20,}" + _BOUNDARY_R)),
    ("openai_key", re.compile(_BOUNDARY_L + r"sk-[A-Za-z0-9_-]{20,}" + _BOUNDARY_R)),
    ("google_api_key", re.compile(_BOUNDARY_L + r"AIza[0-9A-Za-z_-]{35}" + _BOUNDARY_R)),
    ("google_oauth_token", re.compile(_BOUNDARY_L + r"ya29\.[0-9A-Za-z._-]{20,}" + _BOUNDARY_R)),
    ("xai_key", re.compile(_BOUNDARY_L + r"xai-[A-Za-z0-9_-]{20,}" + _BOUNDARY_R)),
    ("groq_key", re.compile(_BOUNDARY_L + r"gsk_[A-Za-z0-9]{20,}" + _BOUNDARY_R)),
    ("hindsight_key", re.compile(_BOUNDARY_L + r"hsk_[A-Za-z0-9_-]{20,}" + _BOUNDARY_R)),
    ("huggingface_token", re.compile(_BOUNDARY_L + r"hf_[A-Za-z0-9]{20,}" + _BOUNDARY_R)),
    ("replicate_token", re.compile(_BOUNDARY_L + r"r8_[A-Za-z0-9]{20,}" + _BOUNDARY_R)),
    ("perplexity_key", re.compile(_BOUNDARY_L + r"pplx-[A-Za-z0-9]{20,}" + _BOUNDARY_R)),
    ("databricks_token", re.compile(_BOUNDARY_L + r"dapi[0-9a-fA-F]{32}" + _BOUNDARY_R)),
    # Cloud providers
    ("aws_access_key", re.compile(_BOUNDARY_L + r"AKIA[0-9A-Z]{16}" + _BOUNDARY_R)),
    ("aws_session_token", re.compile(_BOUNDARY_L + r"ASIA[0-9A-Z]{16}" + _BOUNDARY_R)),
    ("digitalocean_token", re.compile(_BOUNDARY_L + r"dop_v1_[0-9a-f]{64}" + _BOUNDARY_R)),
    # Source control & package registries
    ("github_fg_pat", re.compile(_BOUNDARY_L + r"github_pat_[A-Za-z0-9_]{22,}" + _BOUNDARY_R)),
    ("github_token", re.compile(_BOUNDARY_L + r"ghp_[A-Za-z0-9]{36}" + _BOUNDARY_R)),
    ("github_app_token", re.compile(_BOUNDARY_L + r"ghs_[A-Za-z0-9]{36}" + _BOUNDARY_R)),
    ("github_user_token", re.compile(_BOUNDARY_L + r"ghu_[A-Za-z0-9]{36}" + _BOUNDARY_R)),
    ("github_refresh", re.compile(_BOUNDARY_L + r"ghr_[A-Za-z0-9]{36}" + _BOUNDARY_R)),
    ("github_oauth", re.compile(_BOUNDARY_L + r"gho_[A-Za-z0-9]{36}" + _BOUNDARY_R)),
    ("gitlab_pat", re.compile(_BOUNDARY_L + r"glpat-[A-Za-z0-9_-]{20,}" + _BOUNDARY_R)),
    ("npm_token", re.compile(_BOUNDARY_L + r"npm_[A-Za-z0-9]{36}" + _BOUNDARY_R)),
    ("pypi_token", re.compile(_BOUNDARY_L + r"pypi-AgEIcHlwaS5vcmc[A-Za-z0-9_-]{20,}" + _BOUNDARY_R)),
    # Payment processors
    ("stripe_secret", re.compile(_BOUNDARY_L + r"sk_(?:live|test)_[A-Za-z0-9]{16,}" + _BOUNDARY_R)),
    ("stripe_restricted", re.compile(_BOUNDARY_L + r"rk_(?:live|test)_[A-Za-z0-9]{16,}" + _BOUNDARY_R)),
    ("square_token", re.compile(_BOUNDARY_L + r"sq0(?:atp|csp)-[A-Za-z0-9_-]{20,}" + _BOUNDARY_R)),
    ("braintree_token", re.compile(_BOUNDARY_L + r"access_token\$production\$[0-9a-z]{16}\$[0-9a-f]{32}" + _BOUNDARY_R)),
    # Communications & email
    ("slack_token", re.compile(_BOUNDARY_L + r"xox[bpoar]-[0-9A-Za-z-]{10,}" + _BOUNDARY_R)),
    (
        "slack_webhook",
        re.compile(r"https://hooks\.slack\.com/services/T[A-Z0-9]{8,}/B[A-Z0-9]{8,}/[A-Za-z0-9]{20,}"),
    ),
    ("twilio_api_key", re.compile(_BOUNDARY_L + r"SK[0-9a-fA-F]{32}" + _BOUNDARY_R)),
    ("twilio_account_sid", re.compile(_BOUNDARY_L + r"AC[0-9a-fA-F]{32}" + _BOUNDARY_R)),
    ("sendgrid_key", re.compile(_BOUNDARY_L + r"SG\.[A-Za-z0-9_-]{22}\.[A-Za-z0-9_-]{43}" + _BOUNDARY_R)),
    ("mailgun_key", re.compile(_BOUNDARY_L + r"key-[0-9a-fA-F]{32}" + _BOUNDARY_R)),
    ("discord_bot", re.compile(_BOUNDARY_L + r"[MN][A-Za-z\d]{23,26}\.[\w-]{6}\.[\w-]{27,}" + _BOUNDARY_R)),
    ("telegram_bot", re.compile(_BOUNDARY_L + r"[0-9]{8,10}:AA[A-Za-z0-9_-]{33}" + _BOUNDARY_R)),
    # Commerce
    ("shopify_token", re.compile(_BOUNDARY_L + r"shpat_[0-9a-fA-F]{32}" + _BOUNDARY_R)),
    # Database connection URLs with credentials
    ("db_url_postgres", re.compile(r"postgres(?:ql)?://[^\s:@\"']+:[^\s@\"']+@[^\s\"']+")),
    ("db_url_mysql", re.compile(r"mysql(?:\+[a-z0-9]+)?://[^\s:@\"']+:[^\s@\"']+@[^\s\"']+")),
    ("db_url_mongodb", re.compile(r"mongodb(?:\+srv)?://[^\s:@\"']+:[^\s@\"']+@[^\s\"']+")),
    ("db_url_redis", re.compile(r"rediss?://[^\s:@\"']*:[^\s@\"']+@[^\s\"']+")),
    # JWTs
    ("jwt", re.compile(_BOUNDARY_L + r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}" + _BOUNDARY_R)),
    # US SSN (excluding invalid prefixes 000, 666, 900-999)
    ("ssn_us", re.compile(r"(?<![0-9-])(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?![0-9-])")),
    # Credit cards (13-19 digits, Luhn-validated in post-check, UUID-neighbor excluded)
    ("credit_card", re.compile(r"(?<![0-9A-Fa-f-])(?:\d[ -]?){13,19}(?![0-9A-Fa-f-])")),
)

KNOWN_PATTERN_LABELS: frozenset[str] = frozenset(label for label, _ in _PATTERNS)
_ALLOWED_ACTIONS = frozenset({"redact", "block", "off"})

# Fields we do NOT mutate as entity keys unless they literally contain a secret
_ENTITY_SKIP_FIELDS = frozenset({"id", "entity_id", "version", "current_version"})


@dataclass
class ScrubHit:
    pattern: str
    fingerprint: str
    field_path: str = "content"


@dataclass
class ScrubResult:
    text: str
    matched_types: list[str] = field(default_factory=list)
    hits: list[ScrubHit] = field(default_factory=list)

    @property
    def modified(self) -> bool:
        return bool(self.matched_types)


def secret_action() -> str:
    """Return active policy action: 'redact' (default), 'block', or 'off'."""
    raw = os.environ.get("ENHANCED_MEMORY_SECRET_ACTION", "redact").strip().lower()
    return raw if raw in _ALLOWED_ACTIONS else "redact"


def secret_exclusions() -> frozenset[str]:
    """Return excluded pattern labels from `ENHANCED_MEMORY_SECRET_EXCLUDE`."""
    raw = os.environ.get("ENHANCED_MEMORY_SECRET_EXCLUDE", "")
    return frozenset(p.strip() for p in raw.split(",") if p.strip())


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    # Reject trivial all-identical-digit strings
    if len(set(digits)) == 1:
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        n = ord(ch) - 48
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _fingerprint(value: str) -> str:
    """Return a non-recoverable preview fingerprint for audit logs."""
    v = value.strip()
    if len(v) < 12 or "PRIVATE KEY" in v:
        return "[redacted]"
    return f"{v[:4]}...{v[-4:]}"


def scrub_text(
    text: str,
    *,
    exclude: Optional[Collection[str]] = None,
    field_path: str = "content",
) -> ScrubResult:
    """Redact known secrets and PII in `text` with `[REDACTED:<label>]`."""
    if not text or not isinstance(text, str):
        return ScrubResult(text=text if isinstance(text, str) else "")

    excluded = frozenset(exclude) if exclude is not None else secret_exclusions()
    out = text
    hits: list[ScrubHit] = []
    matched_types: list[str] = []

    for label, pattern in _PATTERNS:
        if label in excluded:
            continue

        def _repl(m: re.Match[str], _label: str = label) -> str:
            raw = m.group(0)
            if _label == "credit_card":
                digits = re.sub(r"[ -]", "", raw)
                if not _luhn_valid(digits):
                    return raw
            hits.append(
                ScrubHit(
                    pattern=_label,
                    fingerprint=_fingerprint(raw),
                    field_path=field_path,
                )
            )
            if _label not in matched_types:
                matched_types.append(_label)
            return f"[REDACTED:{_label}]"

        out = pattern.sub(_repl, out)

    return ScrubResult(text=out, matched_types=matched_types, hits=hits)


def _scrub_value(
    value: Any,
    *,
    exclude: frozenset[str],
    field_path: str,
    all_hits: list[ScrubHit],
) -> Any:
    if isinstance(value, str):
        res = scrub_text(value, exclude=exclude, field_path=field_path)
        all_hits.extend(res.hits)
        return res.text
    if isinstance(value, list):
        return [
            _scrub_value(item, exclude=exclude, field_path=f"{field_path}[{idx}]", all_hits=all_hits)
            for idx, item in enumerate(value)
        ]
    if isinstance(value, tuple):
        return tuple(
            _scrub_value(item, exclude=exclude, field_path=f"{field_path}[{idx}]", all_hits=all_hits)
            for idx, item in enumerate(value)
        )
    if isinstance(value, dict):
        cleaned: dict[Any, Any] = {}
        for k, v in value.items():
            if k in _ENTITY_SKIP_FIELDS:
                cleaned[k] = v
            else:
                cleaned[k] = _scrub_value(
                    v,
                    exclude=exclude,
                    field_path=f"{field_path}.{k}" if field_path else str(k),
                    all_hits=all_hits,
                )
        return cleaned
    return value


def scrub_entity(
    entity: dict[str, Any],
    *,
    action: Optional[str] = None,
    exclude: Optional[Collection[str]] = None,
) -> tuple[Optional[dict[str, Any]], list[dict[str, str]]]:
    """Scrub all string/nested fields of an entity dict before persistence.

    Returns `(cleaned_entity_or_None, hit_dicts)`:
    - `action == "off"`: returns `(entity, [])` unchanged.
    - `action == "redact"` (default): returns a scrubbed copy plus hit metadata.
    - `action == "block"`: returns `(None, hits)` if any secret matched, else `(entity, [])`.
    """
    eff_action = (action or secret_action()).strip().lower()
    if eff_action == "off" or not isinstance(entity, dict):
        return entity, []

    eff_exclude = frozenset(exclude) if exclude is not None else secret_exclusions()
    hits: list[ScrubHit] = []
    scrubbed = _scrub_value(
        copy.deepcopy(entity),
        exclude=eff_exclude,
        field_path="",
        all_hits=hits,
    )
    hit_dicts = [
        {"pattern": h.pattern, "fingerprint": h.fingerprint, "field": h.field_path}
        for h in hits
    ]
    if not hit_dicts:
        return entity, []
    if eff_action == "block":
        return None, hit_dicts
    return scrubbed, hit_dicts
