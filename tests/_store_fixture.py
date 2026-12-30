"""Shared throwaway-store fixtures for the 2026-12-30 enhanced-memory tests."""

from __future__ import annotations

import asyncio
import inspect
import os
import sqlite3
from pathlib import Path

import atommem.tools
import pytest
import server
from api import versioning
from memory_client import MemoryClient
from memory_db_service import MemoryDatabase

ROOT = Path(__file__).resolve().parent.parent


def finish(answer):
    return asyncio.run(answer) if inspect.iscoroutine(answer) else answer


class Store:
    """A throwaway database, written and searched with the code of the daemon."""

    def __init__(self, path: Path):
        self.path = path
        self.db = MemoryDatabase(path)

    def write(self, name: str, *texts, kind: str = "note", origin=None) -> int:
        entity = {"name": name, "entityType": kind, "observations": list(texts)}
        answer = self.db.create_entities([entity], origin=origin)
        assert answer["success"], answer
        return answer["results"][0]["id"]

    def sql(self, statement: str, *params):
        conn = sqlite3.connect(self.path)
        try:
            rows = conn.execute(statement, params).fetchall()
            conn.commit()
            return rows
        finally:
            conn.close()

    def shown(self, query: str, viewer=None) -> dict[str, list]:
        """What search_nodes answers: {name: observations}."""
        answer = self.db.search_nodes(query, 50, viewer)
        assert answer["success"], answer
        return {hit["name"]: hit["observations"] for hit in answer["results"]}

    def rows(self, name: str) -> list:
        return [
            row[0]
            for row in self.sql(
                "SELECT o.content FROM observations o JOIN entities e ON e.id = o.entity_id "
                "WHERE e.name = ? ORDER BY o.id",
                name,
            )
        ]

    def versions(self, name: str) -> list:
        return self.sql(
            "SELECT v.version_number, v.commit_message FROM memory_versions v "
            "JOIN entities e ON e.id = v.entity_id WHERE e.name = ? ORDER BY v.id",
            name,
        )

    def lock_is_free(self) -> bool:
        """Could another program write at this moment?"""
        other = sqlite3.connect(self.path, timeout=0)
        try:
            other.execute("BEGIN IMMEDIATE")
            return True
        except sqlite3.OperationalError:
            return False
        finally:
            other.close()


def damage(store: Store, name: str, version: int) -> None:
    store.sql(
        "UPDATE memory_versions SET compressed_data = x'00' WHERE version_number = ? "
        "AND entity_id = (SELECT id FROM entities WHERE name = ?)",
        version,
        name,
    )


@pytest.fixture
def store(tmp_path: Path, monkeypatch) -> Store:
    path = tmp_path / "memory.db"
    made = Store(path)
    monkeypatch.setenv("ENHANCED_MEMORY_DB_PATH", str(path))
    monkeypatch.delenv("ENHANCED_MEMORY_TRUST_LOCK", raising=False)
    monkeypatch.setattr(server, "MEMORY_DIR", tmp_path)
    for module in (server, versioning):
        monkeypatch.setattr(module, "DB_PATH", path)
    # Never the shared socket: importing server may have picked up its default.
    monkeypatch.setattr(
        server, "memory_client", MemoryClient(os.environ["MEMORY_DB_SOCKET_PATH"])
    )
    monkeypatch.setattr(server, "TPU_SCORING_AVAILABLE", False)
    monkeypatch.setattr(server, "score_importance", lambda *_a, **_k: 0.5)
    server.init_database()
    return made


@pytest.fixture
def store_fact(store: Store, monkeypatch):  # noqa: F811
    """store_fact_versioned with the decision given and the write done by the daemon's code."""

    async def create(entities):
        answer = store.db.create_entities(entities)
        return {key: answer[key] for key in ("results", "absorbed", "error") if key in answer}

    monkeypatch.setattr(server, "create_entities", create)

    def call(name: str, text: str, action: str = "CREATE", conflict=None, **kwargs):
        decision = {
            "action": action,
            "reason": "logical conflict detected",
            "store_text": text,
            "conflict_with": conflict,
        }
        monkeypatch.setattr(atommem.tools, "decide_fact", lambda *_a: decision)
        return finish(server.store_fact_versioned.fn(fact=text, name=name, **kwargs))

    return call
