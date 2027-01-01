"""
Core Memory Operations API
Provides Python functions for agent code execution
"""

from typing import List, Dict, Any, Optional
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


def create_entities(entities: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Create one or more memory entities.

    Args:
        entities: List of entity dictionaries with:
            - name (str): Unique entity name
            - entityType (str): Type classification
            - observations (List[str]): Content to store

    Returns:
        Dict with created entity IDs and compression stats

    Example:
        result = create_entities([{
            "name": "project-success-2025",
            "entityType": "project_outcome",
            "observations": ["Used parallel agents", "Token savings 45%"]
        }])
        # Returns: {"created": [123], "compression_ratio": 0.23}
    """
    from memory_client import MemoryClient

    # *_sync, not the async method: this API is called from RestrictedPython
    # inside execute_code, which has no event loop and cannot await. Returning
    # the coroutine made every memory call fail with
    # "'coroutine' object has no attribute 'get'".
    client = MemoryClient()
    return client.create_entities_sync(entities)


def search_nodes(
    query: str,
    limit: int = 10,
    entity_type: Optional[str] = None,
    min_confidence: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    Search memory entities by query.

    Args:
        query: Search query string
        limit: Maximum results to return
        entity_type: Optional filter by entity type
        min_confidence: Minimum confidence score (0.0-1.0)

    Returns:
        List of matching entity dictionaries

    Example:
        # Agent can filter locally
        all_results = search_nodes("optimization", limit=100)
        high_conf = [r for r in all_results if r.get('confidence', 0) > 0.8]
        return {"count": len(high_conf), "top": high_conf[0]}
    """
    from memory_client import MemoryClient

    client = MemoryClient()
    response = client.search_nodes_sync(query, limit)

    # The daemon answers with an envelope, not a bare list. Filtering the
    # envelope directly would iterate its KEYS and raise on r.get(), so unwrap
    # first and keep this function's documented List return type honest.
    if isinstance(response, dict):
        if not response.get("success", True):
            raise RuntimeError(
                f"search_nodes failed: {response.get('error', 'unknown error')}"
            )
        results = response.get("results", [])
    else:
        results = response

    # Local filtering if specified
    if entity_type:
        results = [r for r in results if r.get("entityType") == entity_type]
    if min_confidence > 0:
        results = [r for r in results if r.get("confidence", 0) >= min_confidence]

    return results


def get_status() -> Dict[str, Any]:
    """
    Get memory system status and statistics.

    Returns:
        Dict with system metrics:
            - total_entities
            - compression_stats
            - tier_distribution
            - recent_activity

    Example:
        status = get_status()
        # Agent can extract just what's needed
        return {"entities": status['total_entities']}
    """
    from memory_client import MemoryClient

    client = MemoryClient()
    return client.get_memory_status_sync()


def update_entity(
    name: str, observations: List[str], commit_message: Optional[str] = None
) -> Dict[str, Any]:
    """
    Update existing entity with new observations.

    Args:
        name: Entity name
        observations: New observations to add; a bare text is one observation
        commit_message: Optional commit message for versioning

    Returns:
        Dict with the id of the new version and the number of observations that are
        new for the entity (0, and no version, when it holds all of them already).
        "shown_again" is in it when a new text shows a hidden entity again, and says why
        it was hidden. "hidden" is in it when search_nodes still does not show the
        entity, and says why

    Example:
        result = update_entity(
            "project-alpha",
            ["Completed milestone 3", "Performance improved 20%"],
            "Milestone 3 completion"
        )
        # Returns: {"entity_id": 45, "version_id": 812, "observations_added": 2}
    """
    import server
    import write_gate
    from memory_sanitization import clean_observations
    from secret_scrubber import scrub_entity

    # Opens SQLite directly rather than going through the daemon socket, so the
    # socket configuration does not contain it. The path must therefore be
    # resolved through the shared resolver: an inline default here would write to
    # the operator's real database whatever the server was configured to use.
    from memory_paths import get_db_path, open_db

    DB_PATH = get_db_path()

    # The daemon cleans every text that it stores; this path does not pass through it.
    cleaned, _ = scrub_entity(
        {"name": name, "observations": clean_observations(observations)}
    )
    if cleaned is None:
        raise ValueError(f"Blocked by secret_scrubber, nothing added: {name}")

    with open_db(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("BEGIN IMMEDIATE")

        cursor.execute(
            "SELECT id, entity_type, compressed_data FROM entities WHERE name = ?",
            (name,),
        )
        row = cursor.fetchone()
        if not row:
            raise ValueError(f"Entity not found: {name}")

        entity_id, entity_type, payload = row
        refusal = server.trust_refusal(conn, entity_id, write_gate.TRUST_TOOL)
        if refusal:
            raise ValueError(refusal)

        # Search finds an entity by its observation rows but shows its payload, so a
        # new text has to go into both.
        if payload:
            data = server.decompress_data(payload)
        else:
            # A note imported from another node has its texts in the rows only. The payload
            # written below is all that search shows from then on, so it needs them too.
            cursor.execute(
                "SELECT content FROM observations WHERE entity_id = ? ORDER BY id",
                (entity_id,),
            )
            data = {"observations": [row[0] for row in cursor.fetchall()]}
        content = server.entry_content(data, name, entity_type)
        added = [
            obs
            for obs in dict.fromkeys(cleaned["observations"])
            if obs not in content["observations"]
        ]
        version_id = shown_again = None
        if added:
            content["observations"] = content["observations"] + added
            # Old lines and the present ones can be a mix that was never a version. Asked
            # before the new rows are there: rows are the old text of an imported note.
            shown_again = write_gate.comes_back(
                cursor, entity_id, content["observations"], cleaned["observations"]
            )
            cursor.execute(
                "SELECT content FROM observations WHERE entity_id = ?", (entity_id,)
            )
            rows = {row[0] for row in cursor.fetchall()}
            cursor.executemany(
                "INSERT INTO observations (entity_id, content) VALUES (?, ?)",
                [(entity_id, obs) for obs in added if obs not in rows],
            )
            version_id = server.replace_content(
                conn, entity_id, content, commit_message
            )
            if shown_again:
                write_gate.show_again(cursor, entity_id)
        hidden = write_gate.hidden_reason(cursor, entity_id)
        conn.commit()

    answer = {
        "entity_id": entity_id,
        "version_id": version_id,
        "observations_added": len(added),
    }
    notes = {"shown_again": shown_again, "hidden": hidden}
    return {**answer, **{key: note for key, note in notes.items() if note}}
