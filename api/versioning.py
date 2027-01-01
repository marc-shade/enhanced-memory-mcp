"""
Version Control Operations API
Git-like versioning for memory entities
"""

from typing import Dict, List, Any, Optional
import sqlite3
from pathlib import Path
from memory_paths import get_db_path, open_db

DB_PATH = get_db_path()


def diff(
    entity_name: str, version1: Optional[int] = None, version2: Optional[int] = None
) -> Dict[str, Any]:
    """
    Get diff between two versions of a memory.

    Args:
        entity_name: Name of entity
        version1: First version (default: current-1)
        version2: Second version (default: current)

    Returns:
        Dict with diff information

    Example:
        # Agent can analyze diff and return summary
        diff_data = diff("project-alpha")
        changes = len(diff_data['diff'].splitlines())
        return {"lines_changed": changes}
    """
    with open_db(DB_PATH) as conn:
        cursor = conn.cursor()

        # Get entity ID and current version
        cursor.execute(
            "SELECT id, current_version FROM entities WHERE name = ?", (entity_name,)
        )
        row = cursor.fetchone()
        if not row:
            raise ValueError(f"Entity not found: {entity_name}")

        entity_id, current = row

        # Default versions
        if version2 is None:
            version2 = current
        if version1 is None:
            version1 = current - 1 if current > 1 else current

        # Get diff from version 2
        cursor.execute(
            """
            SELECT diff_from_previous, commit_message, created_at, author
            FROM memory_versions
            WHERE entity_id = ? AND version_number = ?
        """,
            (entity_id, version2),
        )

        diff_data = cursor.fetchone()

    if not diff_data:
        return {"error": f"Version {version2} not found"}

    return {
        "entity": entity_name,
        "version1": version1,
        "version2": version2,
        "diff": diff_data[0] or "",
        "message": diff_data[1],
        "timestamp": diff_data[2],
        "author": diff_data[3],
    }


def revert(entity_name: str, version: int) -> Dict[str, Any]:
    """
    Revert entity to a specific version.

    Args:
        entity_name: Name of entity
        version: Version number to revert to

    Returns:
        Dict with revert status

    Example:
        result = revert("project-alpha", 5)
        # Returns: {"reverted": True, "new_version": 8}
    """
    import sys

    sys.path.insert(0, str(Path(__file__).parent.parent))

    from server import revert_entity

    # any_branch: branch() below switches an entry to a branch that has no version yet,
    # and the way back from such an experiment is a version of the branch it came from.
    result = revert_entity(entity_name, version, DB_PATH, any_branch=True)
    if "error" in result:
        raise ValueError(f"{result['error']}: {entity_name}")

    # With it go the notes on the entry: hidden, secrets_redacted, unreadable_versions.
    told = {k: v for k, v in result.items() if k not in ("success", "branch", "message")}
    return {"reverted": True, **told}


def branch(
    entity_name: str, branch_name: str, description: Optional[str] = None
) -> Dict[str, Any]:
    """
    Create experimental branch of entity.

    Args:
        entity_name: Entity to branch
        branch_name: New branch name
        description: Optional description

    Returns:
        Dict with branch creation status

    Example:
        result = branch("project-alpha", "experiment-1", "Testing new approach")
        # Returns: {"branch_id": 12, "base_version": 7}
    """
    with open_db(DB_PATH) as conn:
        cursor = conn.cursor()

        # Get entity ID and current version
        cursor.execute(
            "SELECT id, current_version FROM entities WHERE name = ?", (entity_name,)
        )
        row = cursor.fetchone()
        if not row:
            raise ValueError(f"Entity not found: {entity_name}")

        entity_id, current_version = row

        # Get current version ID
        cursor.execute(
            """
            SELECT id FROM memory_versions
            WHERE entity_id = ? AND version_number = ? AND is_current = 1
        """,
            (entity_id, current_version),
        )

        version_row = cursor.fetchone()
        if not version_row:
            raise ValueError("Current version not found")

        base_version_id = version_row[0]

        # Create branch
        cursor.execute(
            """
            INSERT INTO memory_branches
            (entity_id, branch_name, base_version_id, description)
            VALUES (?, ?, ?, ?)
        """,
            (entity_id, branch_name, base_version_id, description),
        )

        branch_id = cursor.lastrowid

        # Update entity to use new branch
        cursor.execute(
            """
            UPDATE entities SET current_branch = ? WHERE id = ?
        """,
            (branch_name, entity_id),
        )

        conn.commit()

    return {
        "branch_id": branch_id,
        "entity": entity_name,
        "branch": branch_name,
        "base_version": current_version,
        "description": description,
    }


def history(entity_name: str, limit: int = 10) -> List[Dict[str, Any]]:
    """
    Get version history for entity.

    Args:
        entity_name: Entity name
        limit: Max versions to return

    Returns:
        List of version dictionaries

    Example:
        # Agent can analyze history
        versions = history("project-alpha", limit=50)
        recent = [v for v in versions if is_recent(v['timestamp'])]
        return {"recent_changes": len(recent)}
    """
    with open_db(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        # Get entity ID
        cursor.execute("SELECT id FROM entities WHERE name = ?", (entity_name,))
        row = cursor.fetchone()
        if not row:
            raise ValueError(f"Entity not found: {entity_name}")

        entity_id = row["id"]

        # Get version history
        cursor.execute(
            """
            SELECT version_number, commit_message, author, created_at, branch_name
            FROM memory_versions
            WHERE entity_id = ?
            ORDER BY version_number DESC
            LIMIT ?
        """,
            (entity_id, limit),
        )

        versions = []
        for row in cursor.fetchall():
            versions.append(
                {
                    "version": row["version_number"],
                    "message": row["commit_message"],
                    "author": row["author"],
                    "timestamp": row["created_at"],
                    "branch": row["branch_name"],
                }
            )

    return versions


def commit(entity_name: str, message: str, author: str = "agent") -> Dict[str, Any]:
    """
    Create a commit (version snapshot) of current entity state.

    Args:
        entity_name: Entity to commit
        message: Commit message
        author: Author name

    Returns:
        Dict with commit details

    Example:
        result = commit("project-alpha", "Completed optimization phase")
        # Returns: {"version": 8, "commit_id": 234}
    """
    import sys

    sys.path.insert(0, str(Path(__file__).parent.parent))
    # In a new process this takes seconds, so not while other writers wait.
    from server import create_version

    with open_db(DB_PATH) as conn:
        cursor = conn.cursor()
        # Another writer must not take the version number between its reading and use.
        cursor.execute("BEGIN IMMEDIATE")

        # Get entity ID
        cursor.execute("SELECT id FROM entities WHERE name = ?", (entity_name,))
        row = cursor.fetchone()
        if not row:
            raise ValueError(f"Entity not found: {entity_name}")

        entity_id = row[0]

        # Get current observations
        cursor.execute(
            """
            SELECT content FROM observations
            WHERE entity_id = ?
            ORDER BY created_at
        """,
            (entity_id,),
        )

        observations = [row[0] for row in cursor.fetchall()]

        # Create version
        version_id = create_version(
            entity_id, {"observations": observations}, message, author, conn
        )

        cursor.execute(
            "SELECT version_number FROM memory_versions WHERE id = ?", (version_id,)
        )
        version_number = cursor.fetchone()[0]

        conn.commit()

    return {
        "commit_id": version_id,
        "version": version_number,
        "entity": entity_name,
        "message": message,
        "author": author,
    }
