#!/usr/bin/env python3
"""
LLM integration for contextual prefix generation.

Uses the local ollama daemon (plain HTTP) to generate concise contextual
prefixes that help improve retrieval accuracy, with a fixed template as the
fallback that reports itself as such.

Part of RAG Tier 1 Strategy - Week 1, Day 5-7
"""

import asyncio
import json
import logging
import os
import urllib.error
import urllib.request
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

# Local ollama backend (2026-08-24): plain HTTP to the same daemon that already
# serves embeddings. The original Anthropic-SDK branch never ran in any
# deployment (rules/intent-engineering.md bans direct AI SDK calls and no env
# supplied a key), so every one of the 2,429 prefixes stored before 2026-08-24
# was the template; that branch was removed on 2026-09-05.
OLLAMA_URL = os.environ.get("ENRICHMENT_OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.environ.get("ENRICHMENT_OLLAMA_MODEL", "gemma4:e4b-it-q8_0")
# Seconds to wait for one prefix. A cold model on the builder took 75.8 s to load
# (measured 2026-11-11) and the old 30 s limit turned every cold call into the
# template fallback; warm calls return in seconds either way.
OLLAMA_TIMEOUT_S = float(os.environ.get("ENRICHMENT_OLLAMA_TIMEOUT_S", "120"))


class ContextualPrefixGenerator:
    """
    Generates contextual prefixes for memory chunks with a local LLM.

    Based on Anthropic's Contextual Retrieval research:
    https://www.anthropic.com/news/contextual-retrieval

    Example:
        Original: "The cross-encoder achieved 45% precision improvement"
        Enriched: "[Context: RAG optimization study comparing re-ranking methods]
                   The cross-encoder achieved 45% precision improvement"
    """

    def __init__(self):
        """Initialize the generator on the module's ollama endpoint and model.

        Instance attributes so tests can point at a dead port or another model.
        """
        self.ollama_url = OLLAMA_URL
        self.ollama_model = OLLAMA_MODEL
        self._backend = None  # set by generate_prefix: ollama|template

        # Token tracking
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    async def generate_prefix(
        self,
        entity_name: str,
        entity_type: str,
        observations: list,
        metadata: Optional[Dict[str, Any]] = None
    ) -> tuple[str, int, int]:
        """
        Generate contextual prefix for an entity.

        Args:
            entity_name: Name of the entity
            entity_type: Type of the entity
            observations: List of observations about the entity
            metadata: Optional metadata

        Returns:
            Tuple of (prefix, input_tokens, output_tokens)
        """
        # Local ollama over HTTP, run OFF the event loop (urllib blocks; sync
        # work on the loop is the accept-then-stall mechanism proven on
        # agent-runtime the day this was written). Any failure degrades to the
        # template, reported as backend="template", never as an LLM result.
        try:
            prefix, ti, to = await asyncio.to_thread(
                self._ollama_prefix, entity_name, entity_type, observations
            )
            self._backend = "ollama"
            self.total_input_tokens += ti
            self.total_output_tokens += to
            return prefix, ti, to
        except Exception as e:
            logger.warning(f"ollama enrichment unavailable ({e}); template fallback")
            return self._generate_fallback_prefix(entity_name, entity_type, observations)

    def _ollama_prefix(
        self, entity_name: str, entity_type: str, observations: list
    ) -> tuple[str, int, int]:
        """One-shot local-ollama generation. Raises on any failure."""
        obs_lines = []
        for i, obs in enumerate(observations[:3]):
            text = str(obs)
            obs_lines.append(f"  {i + 1}. {text[:200]}")
        prompt = (
            "Given this entity from a technical memory store, write ONE concise "
            "sentence (under 40 words) describing what it is about, for a "
            "retrieval system.\n"
            f"Name: {entity_name}\nType: {entity_type}\n"
            "Observations:\n" + "\n".join(obs_lines) + "\n"
            "Respond with ONLY the sentence, no preamble."
        )
        req = urllib.request.Request(
            self.ollama_url + "/api/generate",
            data=json.dumps(
                {
                    "model": self.ollama_model,
                    "prompt": prompt,
                    "stream": False,
                    # gemma4 is a thinking model: with think enabled it spent
                    # the whole num_predict budget reasoning and returned an
                    # EMPTY response (done_reason=length, eval_count=80,
                    # measured 2026-08-24). think:false is ignored by
                    # non-thinking models, so it is safe to send always.
                    "think": False,
                    "options": {"temperature": 0, "num_predict": 120},
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=OLLAMA_TIMEOUT_S) as resp:
            data = json.loads(resp.read())
        text = (data.get("response") or "").strip().strip('"')
        if not text:
            raise ValueError("empty ollama response")
        text = " ".join(text.split())[:300]
        prefix = text if text.startswith("[Context:") else f"[Context: {text}]"
        return prefix, int(data.get("prompt_eval_count") or 0), int(data.get("eval_count") or 0)

    def _generate_fallback_prefix(
        self,
        entity_name: str,
        entity_type: str,
        observations: list
    ) -> tuple[str, int, int]:
        """
        Generate prefix using simple heuristics (fallback mode).

        Args:
            entity_name: Name of the entity
            entity_type: Type of the entity
            observations: List of observations

        Returns:
            Tuple of (prefix, 0, 0) - no tokens used in fallback mode
        """
        self._backend = "template"
        prefix = f"[Context: This is a {entity_type} entity named '{entity_name}'"

        if observations:
            first_obs = observations[0] if isinstance(observations, list) else str(observations)
            first_obs_str = str(first_obs)
            if len(first_obs_str) > 50:
                first_obs_str = first_obs_str[:50] + "..."
            prefix += f" with information about {first_obs_str}"

        prefix += "] "

        return prefix, 0, 0

    def get_cost_estimate(self) -> float:
        """Local inference has no per-token price; always 0.0 (key kept for callers)."""
        return 0.0

    def get_stats(self) -> Dict[str, Any]:
        """Get usage statistics."""
        return {
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "estimated_cost_usd": self.get_cost_estimate(),
            "model": self.ollama_model,
            "backend": self._backend or "untried",
            "using_fallback": (self._backend or "template") == "template",
        }


# Global instance
_generator = None


def get_prefix_generator() -> ContextualPrefixGenerator:
    """Get or create global prefix generator instance."""
    global _generator
    if _generator is None:
        _generator = ContextualPrefixGenerator()
    return _generator
