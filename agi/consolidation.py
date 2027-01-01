"""
Memory Consolidation Module

Implements sleep-like consolidation for AGI memory.

Key Features:
- Background pattern extraction from episodic to semantic memory
- Causal link discovery and strengthening
- Scheduled consolidation jobs
"""

import os
import sqlite3
import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, Optional
from collections import Counter, defaultdict
import write_gate
from memory_paths import get_memory_paths

logger = logging.getLogger("consolidation")

# Configuration
MEMORY_DIR, DB_PATH = get_memory_paths()


def pattern_text(
    count: int, entity_type: str, hours: float, start: datetime, end: datetime
) -> str:
    """The text of a pattern entry. ops/fill_pattern_texts.py gives old entries the same one."""
    return (
        f"Pattern extraction found {count} episodes of type '{entity_type}' "
        f"in the {hours} hours from {start.isoformat(timespec='seconds')} "
        f"to {end.isoformat(timespec='seconds')}."
    )


class ConsolidationEngine:
    """Handles background memory consolidation"""

    def __init__(self):
        # Ensure WAL mode is enabled for better concurrent access
        self._init_database()

    def _init_database(self):
        """Initialize database with optimal settings for concurrent access."""
        conn = sqlite3.connect(DB_PATH, timeout=30.0)
        try:
            try:
                conn.execute("PRAGMA busy_timeout = 30000")  # 30 second timeout
                conn.execute("PRAGMA journal_mode=WAL")  # WAL mode for concurrency
            except sqlite3.Error as e:
                logger.warning(f"Could not init database settings: {e}")
            # migrations/002 creates consolidation_jobs without agent_id, which
            # schedule_consolidation writes. Stores built from the migration
            # alone (ai-lab, 2026-11-13) failed every scheduled job on it.
            # A failure here is NOT a settings warning: without the column every
            # scheduled job fails later, so it is raised. The one exception is
            # another process adding the column between the check and the ALTER.
            cols = [r[1] for r in conn.execute("PRAGMA table_info(consolidation_jobs)")]
            if cols and "agent_id" not in cols:
                try:
                    conn.execute("ALTER TABLE consolidation_jobs ADD COLUMN agent_id TEXT DEFAULT 'default'")
                    conn.commit()
                except sqlite3.OperationalError as e:
                    if "duplicate column name" not in str(e):
                        raise
        finally:
            conn.close()

    def _get_connection(self):
        """Get a database connection with proper timeout settings."""
        conn = sqlite3.connect(DB_PATH, timeout=30.0)
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    def _record_origin(self, cursor, entity_id: int, name: str, job_id: int) -> None:
        """Name this program as the writer of an entity row it inserted."""
        cursor.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='entity_origin'"
        )
        if not cursor.fetchone():
            logger.warning(
                f"No origin recorded for {name}: this database has no entity_origin table"
            )
            return
        origin = write_gate.normalize_origin(
            {"agent": "agi/consolidation", "session": f"job:{job_id}"},
            default_channel="consolidation",
        )
        write_gate.record_origin(cursor, entity_id, "create", origin)

    def schedule_consolidation(self, job_type: str, time_window_hours: int = 24) -> int:
        """
        Schedule a consolidation job

        Args:
            job_type: "pattern_extraction" or "causal_discovery"
                      ("memory_compression" was removed 2026-08-25; see run_full_consolidation)
            time_window_hours: Hours of memory to process

        Returns:
            job_id
        """
        now = datetime.now()
        start_time = now - timedelta(hours=time_window_hours)

        # Count entities in time window
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT COUNT(*)
            FROM entities
            WHERE datetime(created_at) >= datetime('now', ?)
            """,
            # entities.created_at is CURRENT_TIMESTAMP (UTC, space-separated);
            # comparing against local isoformat() silently shrank the window.
            (f"-{time_window_hours} hours",),
        )
        entity_count = cursor.fetchone()[0]

        cursor.execute(
            """
            INSERT INTO consolidation_jobs (
                agent_id, job_type, status,
                time_window_start, time_window_end,
                entity_count
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                "system-consolidation",  # Default agent_id for scheduled jobs
                job_type,
                "pending",
                start_time.isoformat(),
                now.isoformat(),
                entity_count,
            ),
        )

        job_id = cursor.lastrowid
        conn.commit()
        conn.close()

        logger.info(f"Scheduled {job_type} job {job_id} for {entity_count} entities")

        return job_id

    def run_pattern_extraction(
        self, time_window_hours: int = 24, min_pattern_frequency: int = 3
    ) -> Dict[str, Any]:
        """
        Extract patterns from recent episodic memories

        Promotes recurring patterns to semantic memory.

        Args:
            time_window_hours: Hours of memory to analyze
            min_pattern_frequency: Minimum occurrences to be a pattern

        Returns:
            {
                "patterns_found": int,
                "patterns_promoted": int,
                "semantic_memories_created": int
            }
        """
        job_id = self.schedule_consolidation("pattern_extraction", time_window_hours)

        conn = self._get_connection()
        cursor = conn.cursor()

        # Update job status
        cursor.execute(
            "UPDATE consolidation_jobs SET status = ?, started_at = ? WHERE job_id = ?",
            ("running", datetime.now().isoformat(), job_id),
        )
        conn.commit()

        window_end = datetime.now().astimezone()
        window_start = window_end - timedelta(hours=time_window_hours)
        # created_at is CURRENT_TIMESTAMP (UTC, space-separated). Both reads use the
        # window that the text of an entry names.
        window_utc = tuple(
            t.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            for t in (window_start, window_end)
        )

        try:
            # Get recent episodic memories from BOTH sources:
            # 1. entities table with tier='episodic'
            # 2. episodic_memory table (4-tier AGI system)

            # Source 1: entities table
            cursor.execute(
                """
                SELECT id, name, entity_type, 'entities' as source
                FROM entities
                WHERE tier = 'episodic'
                AND datetime(created_at) BETWEEN ? AND ?
                """,
                window_utc,
            )
            entities_episodic = cursor.fetchall()

            # Source 2: episodic_memory table (4-tier AGI system)
            cursor.execute(
                """
                SELECT id, event_type, event_type, 'episodic_memory' as source
                FROM episodic_memory
                WHERE datetime(created_at) BETWEEN ? AND ?
                """,
                window_utc,
            )
            agi_episodic = cursor.fetchall()

            # Combine both sources
            episodic_memories = entities_episodic + agi_episodic

            logger.info(
                f"Found {len(entities_episodic)} entity episodes + {len(agi_episodic)} AGI episodes"
            )

            # Group by entity_type/event_type and look for patterns
            type_counter = Counter()
            for _, name, entity_type, source in episodic_memories:
                type_counter[entity_type] += 1

            # Extract patterns that occur frequently
            patterns_found = []
            patterns_promoted = 0
            semantic_concepts_created = 0

            ent_cols = {
                r[1] for r in cursor.execute("PRAGMA table_info(entities)").fetchall()
            }
            has_trust_col = "trust_rank" in ent_cols

            for entity_type, count in type_counter.items():
                if count >= min_pattern_frequency:
                    patterns_found.append({"type": entity_type, "frequency": count})

                    # Create semantic memory for this pattern in BOTH systems
                    pattern_name = (
                        f"pattern_{entity_type}_{window_end.strftime('%Y%m%d')}"
                    )

                    # 1. Add to entities table (legacy) as TRUST_ASSISTANT (1),
                    # never overwriting a higher-trust entity.
                    cursor.execute(
                        "SELECT id FROM entities WHERE name = ?", (pattern_name,)
                    )

                    if not cursor.fetchone():
                        # A row, its text and its origin are one write: the failure
                        # handler below commits, so an incomplete row is rolled back here.
                        try:
                            if has_trust_col:
                                cursor.execute(
                                    """
                                    INSERT INTO entities (name, entity_type, tier, trust_rank)
                                    VALUES (?, ?, ?, ?)
                                    """,
                                    (pattern_name, f"pattern_{entity_type}", "semantic", 1),
                                )
                            else:
                                cursor.execute(
                                    """
                                    INSERT INTO entities (name, entity_type, tier)
                                    VALUES (?, ?, ?)
                                    """,
                                    (pattern_name, f"pattern_{entity_type}", "semantic"),
                                )
                            entity_id = cursor.lastrowid
                            # Without a text a search returns a bare name.
                            cursor.execute(
                                "INSERT INTO observations (entity_id, content) VALUES (?, ?)",
                                (
                                    entity_id,
                                    pattern_text(
                                        count, entity_type, time_window_hours,
                                        window_start, window_end,
                                    ),
                                ),
                            )
                            self._record_origin(cursor, entity_id, pattern_name, job_id)
                        except Exception:
                            conn.rollback()
                            raise
                        patterns_promoted += 1

                    # 2. Add to semantic_memory table (4-tier AGI system)
                    concept_name = f"consolidated_{entity_type}"
                    cursor.execute(
                        "SELECT id FROM semantic_memory WHERE concept_name = ?",
                        (concept_name,),
                    )

                    if not cursor.fetchone():
                        cursor.execute(
                            """
                            INSERT INTO semantic_memory (
                                concept_name, concept_type, definition,
                                confidence_score
                            ) VALUES (?, ?, ?, ?)
                            """,
                            (
                                concept_name,
                                "consolidated_pattern",
                                f"Pattern extracted from {count} episodes of type '{entity_type}'",
                                min(
                                    0.5 + (count * 0.1), 1.0
                                ),  # Higher count = higher confidence
                            ),
                        )
                        semantic_concepts_created += 1
                    else:
                        # Update existing concept confidence
                        cursor.execute(
                            """
                            UPDATE semantic_memory
                            SET confidence_score = MIN(confidence_score + 0.05, 1.0),
                                updated_at = CURRENT_TIMESTAMP
                            WHERE concept_name = ?
                            """,
                            (concept_name,),
                        )

            logger.info(f"Created {semantic_concepts_created} new semantic concepts")

            # Update job with results
            duration = (
                datetime.now()
                - datetime.fromisoformat(
                    cursor.execute(
                        "SELECT started_at FROM consolidation_jobs WHERE job_id = ?",
                        (job_id,),
                    ).fetchone()[0]
                )
            ).seconds

            cursor.execute(
                """
                UPDATE consolidation_jobs
                SET
                    status = 'completed',
                    completed_at = ?,
                    duration_seconds = ?,
                    patterns_found = ?,
                    memories_promoted = ?,
                    results_summary = ?
                WHERE job_id = ?
                """,
                (
                    datetime.now().isoformat(),
                    duration,
                    len(patterns_found),
                    patterns_promoted + semantic_concepts_created,
                    json.dumps(
                        {
                            "patterns": patterns_found,
                            "entities_episodic_count": len(entities_episodic),
                            "agi_episodic_count": len(agi_episodic),
                            "semantic_concepts_created": semantic_concepts_created,
                        }
                    ),
                    job_id,
                ),
            )

            conn.commit()

            logger.info(
                f"Pattern extraction complete: {len(patterns_found)} patterns, "
                f"{patterns_promoted} promoted to entities, "
                f"{semantic_concepts_created} semantic concepts created"
            )

            return {
                "job_id": job_id,
                "patterns_found": len(patterns_found),
                "patterns_promoted": patterns_promoted,
                "semantic_memories_created": semantic_concepts_created,
                "sources_analyzed": {
                    "entities_episodic": len(entities_episodic),
                    "agi_episodic": len(agi_episodic),
                },
            }

        except Exception as e:
            # Mark job as failed
            cursor.execute(
                """
                UPDATE consolidation_jobs
                SET status = 'failed', error_message = ?
                WHERE job_id = ?
                """,
                (str(e), job_id),
            )
            conn.commit()

            logger.error(f"Pattern extraction failed: {e}")

            raise

        finally:
            conn.close()

    def run_causal_discovery(
        self, time_window_hours: int = 24, min_confidence: float = 0.6
    ) -> Dict[str, Any]:
        """
        Discover causal relationships from recent action outcomes

        Args:
            time_window_hours: Hours of memory to analyze
            min_confidence: Minimum confidence for causal link

        Returns:
            {
                "chains_created": int,
                "links_created": int,
                "hypotheses_generated": int
            }
        """
        from agi.temporal_reasoning import TemporalReasoning

        job_id = self.schedule_consolidation("causal_discovery", time_window_hours)

        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute(
            "UPDATE consolidation_jobs SET status = ?, started_at = ? WHERE job_id = ?",
            ("running", datetime.now().isoformat(), job_id),
        )
        conn.commit()

        start_time = datetime.now() - timedelta(hours=time_window_hours)
        # Widen SQL query window by 14h because transcript-reconciled failure rows
        # are stored in UTC ('Z'/'+00:00') while hook-written success rows are stored
        # in naive local time; exact cutoff filtering and sorting happen after
        # timezone normalization in Python below.
        sql_cutoff = start_time - timedelta(hours=14)

        try:
            TemporalReasoning()

            def _parse_ts(ts: Any) -> Optional[datetime]:
                if not ts:
                    return None
                try:
                    dt = datetime.fromisoformat(str(ts).strip().replace("Z", "+00:00"))
                    if dt.tzinfo is not None:
                        dt = dt.astimezone().replace(tzinfo=None)
                    return dt
                except ValueError:
                    return None

            # Get recent action outcomes with context and descriptions
            cursor.execute(
                """
                SELECT
                    action_id,
                    action_type,
                    action_context,
                    success_score,
                    executed_at,
                    session_id,
                    action_description
                FROM action_outcomes
                WHERE datetime(executed_at) >= datetime(?)
                AND action_context IS NOT NULL
                AND action_context != ''
                ORDER BY executed_at
                """,
                (sql_cutoff.isoformat(),),
            )

            raw_actions = cursor.fetchall()
            normalized_actions = []
            for row in raw_actions:
                parsed_dt = _parse_ts(row[4])
                if parsed_dt is not None and parsed_dt < start_time:
                    continue
                normalized_actions.append((parsed_dt or start_time, row))
            normalized_actions.sort(key=lambda pair: (pair[0], pair[1][0]))
            actions = [pair[1] for pair in normalized_actions]
            logger.info(
                f"Analyzing {len(actions)} actions with context for causal patterns"
            )

            links_created = 0
            chains = []

            # Group actions by context (same file/resource) and session (chronologically normalized)
            context_actions = {}
            session_actions = defaultdict(list)
            for parsed_dt, (
                action_id,
                action_type,
                action_context,
                success_score,
                executed_at,
                session_id,
                action_description,
            ) in normalized_actions:
                item = {
                    "id": action_id,
                    "type": action_type,
                    "score": float(success_score) if success_score is not None else 0.5,
                    "time": executed_at,
                    "dt": parsed_dt,
                    "desc": action_description or "",
                }
                context_actions.setdefault(action_context, []).append(item)
                if session_id:
                    session_actions[session_id].append(item)

            # Find causal patterns from consecutive action pairs.
            # Pairs are formed both per-context AND globally across the
            # time-ordered window: real action_context values are mostly
            # unique (file paths, JSON blobs), so per-context-only pairing
            # could never see a pattern twice (0 links created lifetime).
            pattern_counter = Counter()

            def _count_pairs(ordered_actions):
                for i in range(len(ordered_actions) - 1):
                    current = ordered_actions[i]
                    next_act = ordered_actions[i + 1]
                    # Pattern: action_type_A → action_type_B with combined success
                    pattern = f"{current['type']}->{next_act['type']}"
                    avg_score = (current["score"] + next_act["score"]) / 2
                    pattern_counter[(pattern, avg_score >= min_confidence)] += 1

            # Global sequence (query is ORDER BY executed_at)
            _count_pairs(
                [
                    {
                        "id": a[0],
                        "type": a[1],
                        "score": float(a[3]) if a[3] is not None else 0.5,
                        "time": a[4],
                    }
                    for a in actions
                ]
            )
            # Same-context sequences additionally reinforce their patterns
            for ctx_actions in context_actions.values():
                if len(ctx_actions) >= 2:
                    _count_pairs(ctx_actions)

            # Create causal links for patterns that tend to succeed. Only a
            # pattern not already stored counts as created: the upsert below
            # re-fires for the same ~16 tool-type pairs every night, and
            # counting each re-fire reported 846 "links created" over 240
            # jobs for 16 distinct rows (measured 2026-09-26).
            refreshed = 0
            for (pattern, succeeded), count in pattern_counter.items():
                if succeeded and count >= 2:  # Pattern seen at least twice with success
                    is_new = (
                        cursor.execute(
                            "SELECT 1 FROM semantic_memory WHERE concept_name = ?",
                            (f"pattern_{pattern}",),
                        ).fetchone()
                        is None
                    )
                    # Store as a learned causal pattern
                    cursor.execute(
                        """
                        INSERT OR REPLACE INTO semantic_memory
                        (concept_name, concept_type, definition, confidence_score)
                        VALUES (?, 'causal_pattern', ?, ?)
                        """,
                        (
                            f"pattern_{pattern}",
                            f"Causal pattern: {pattern} (observed {count} times with success)",
                            min(0.5 + (count * 0.1), 0.95),
                        ),
                    )
                    if is_new:
                        links_created += 1
                        chains.append(pattern)
                    else:
                        refreshed += 1

            # Concrete session-scoped failure -> recovery causal chains:
            # coarse action_type pairs saturate at ~16 rows permanently, whereas
            # concrete command/tool failure-to-recovery transitions continue to
            # capture real operational fixes over time.
            import re as _re

            _cfgi_re = _re.compile(r"\bcfgi\b", _re.IGNORECASE)
            _secret_re = _re.compile(
                r"(?i)(?:api[_-]?key|token|secret|password|bearer|sk-[a-z0-9]{10,}|gh[po]_[a-z0-9]{10,})"
            )

            def _action_sig(atype: str, desc: str) -> Optional[str]:
                text = (desc or "").strip()
                if len(text) < 3 or _cfgi_re.search(text) or _secret_re.search(text):
                    return None
                if atype == "command_execution":
                    # Strip leading env vars / cd / shell-setup segments and capture first 1-2 safe command tokens.
                    skip_cmds = {
                        "cd", "export", "unset", "set", "source", ".", "true", "echo", "printf", "sleep", "mkdir",
                    }
                    chosen_cmd = None
                    chosen_toks = None
                    for seg in _re.split(r"[|;&\n]+", text):
                        seg = seg.strip()
                        if not seg:
                            continue
                        toks = [
                            t
                            for t in _re.findall(r"[A-Za-z0-9_./:-]+", seg)
                            if "=" not in t
                        ]
                        if not toks:
                            continue
                        cand_cmd = os.path.basename(toks[0]).lower()
                        if cand_cmd in skip_cmds:
                            continue
                        chosen_cmd = cand_cmd
                        chosen_toks = toks
                        break
                    if not chosen_cmd or not chosen_toks:
                        return None
                    if not _re.fullmatch(r"[a-z0-9][a-z0-9._-]{1,24}", chosen_cmd):
                        return None
                    sub = ""
                    if chosen_cmd in (
                        "git", "uv", "cargo", "npm", "pnpm", "systemctl", "launchctl",
                        "docker", "podman", "kubectl", "gh", "ssh", "rsync", "pytest",
                        "python", "python3", "python3.11", "python3.12", "python3.13", "python3.14",
                    ) and len(chosen_toks) > 1:
                        cand = chosen_toks[1].lower()
                        if _re.fullmatch(r"[a-z][a-z0-9_-]{1,20}", cand):
                            sub = f"_{cand}"
                    return f"cmd:{chosen_cmd}{sub}"
                if atype == "code_change":
                    m = _re.search(r"\.([a-z0-9]{1,8})\b", text.lower())
                    ext = m.group(1) if m else "file"
                    return f"edit:{ext}"
                if atype in ("agent_delegation", "skill_invocation", "cluster_execution"):
                    m = _re.search(r"[a-z0-9_-]{3,24}", text.lower())
                    if m:
                        return f"{atype}:{m.group(0)}"
                return None

            fail_totals: Counter = Counter()
            fail_recovered_totals: Counter = Counter()
            recovery_pairs: Counter = Counter()
            recovery_delays: defaultdict = defaultdict(list)

            for sess_list in session_actions.values():
                if len(sess_list) < 2:
                    continue
                for idx, cur_a in enumerate(sess_list):
                    if cur_a["score"] >= 0.5:
                        continue
                    fail_sig = _action_sig(cur_a["type"], cur_a["desc"])
                    if not fail_sig:
                        continue
                    fail_totals[fail_sig] += 1
                    t0 = cur_a.get("dt") or _parse_ts(cur_a["time"])
                    for nxt in sess_list[idx + 1 : idx + 10]:
                        if nxt["score"] < 0.7:
                            continue
                        t1 = nxt.get("dt") or _parse_ts(nxt["time"])
                        delay = (t1 - t0).total_seconds() if (t0 and t1) else 0.0
                        if delay < 0 or delay > 900:
                            continue
                        rec_sig = _action_sig(nxt["type"], nxt["desc"])
                        if not rec_sig:
                            continue
                        fail_recovered_totals[fail_sig] += 1
                        recovery_pairs[(fail_sig, rec_sig)] += 1
                        recovery_delays[(fail_sig, rec_sig)].append(delay)
                        break

            recovery_created = 0
            for (fail_sig, rec_sig), rec_count in recovery_pairs.items():
                if rec_count < 2:
                    continue
                # Conditional share among recovered failures of fail_sig: a single
                # failing command (e.g. pytest/python3) legitimately recovers through
                # several distinct fixes (edit:py, retry, inspect), so 0.20 conditional
                # share with >=2 occurrences captures recurring operational fixes.
                share = rec_count / max(1, fail_recovered_totals[fail_sig])
                if share < min(min_confidence, 0.2):
                    continue
                cname = f"recovery_{fail_sig}->{rec_sig}"
                is_new = (
                    cursor.execute(
                        "SELECT 1 FROM semantic_memory WHERE concept_name = ?",
                        (cname,),
                    ).fetchone()
                    is None
                )
                med_delay = int(
                    sorted(recovery_delays[(fail_sig, rec_sig)])[
                        len(recovery_delays[(fail_sig, rec_sig)]) // 2
                    ]
                )
                cursor.execute(
                    """
                    INSERT OR REPLACE INTO semantic_memory
                    (concept_name, concept_type, definition, confidence_score)
                    VALUES (?, 'causal_pattern', ?, ?)
                    """,
                    (
                        cname,
                        (
                            f"Failure-recovery causal chain: {fail_sig} -> {rec_sig} "
                            f"(recovered {rec_count}/{fail_recovered_totals[fail_sig]} recovered, "
                            f"{fail_totals[fail_sig]} total fails, share={share:.2f}, "
                            f"median_delay={med_delay}s)"
                        ),
                        min(0.95, max(0.5, round(share, 4))),
                    ),
                )
                if is_new:
                    links_created += 1
                    recovery_created += 1
                    chains.append(f"{fail_sig}->{rec_sig}")
                else:
                    refreshed += 1

            logger.info(
                f"Discovered {links_created} causal patterns ({recovery_created} recovery chains) from {len(context_actions)} contexts"
            )

            # Update job with results
            duration = (
                datetime.now()
                - datetime.fromisoformat(
                    cursor.execute(
                        "SELECT started_at FROM consolidation_jobs WHERE job_id = ?",
                        (job_id,),
                    ).fetchone()[0]
                )
            ).seconds

            cursor.execute(
                """
                UPDATE consolidation_jobs
                SET
                    status = 'completed',
                    completed_at = ?,
                    duration_seconds = ?,
                    chains_created = ?,
                    links_created = ?,
                    results_summary = ?
                WHERE job_id = ?
                """,
                (
                    datetime.now().isoformat(),
                    duration,
                    len(chains),
                    links_created,
                    json.dumps(
                        {
                            "actions_analyzed": len(actions),
                            "patterns_refreshed": refreshed,
                            "recovery_chains_created": recovery_created,
                        }
                    ),
                    job_id,
                ),
            )

            conn.commit()

            logger.info(f"Causal discovery complete: {links_created} links created")

            return {
                "job_id": job_id,
                "chains_created": len(chains),
                "links_created": links_created,
                "recovery_chains_created": recovery_created,
                "patterns_refreshed": refreshed,
                "hypotheses_generated": 0,
            }

        except Exception as e:
            cursor.execute(
                """
                UPDATE consolidation_jobs
                SET status = 'failed', error_message = ?
                WHERE job_id = ?
                """,
                (str(e), job_id),
            )
            conn.commit()

            logger.error(f"Causal discovery failed: {e}")

            raise

        finally:
            conn.close()

    def run_full_consolidation(self, time_window_hours: int = 24) -> Dict[str, Any]:
        """
        Run all consolidation processes

        This is the main "sleep-like" consolidation function.

        Args:
            time_window_hours: Hours of memory to consolidate

        Returns:
            Combined results from all consolidation processes
        """
        logger.info(f"Starting full consolidation for last {time_window_hours} hours")

        results = {}

        # 1. Pattern extraction
        try:
            pattern_results = self.run_pattern_extraction(time_window_hours)
            results["pattern_extraction"] = pattern_results
        except Exception as e:
            results["pattern_extraction"] = {"error": str(e)}
            logger.error(f"Pattern extraction failed: {e}")

        # 2. Causal discovery
        try:
            causal_results = self.run_causal_discovery(time_window_hours)
            results["causal_discovery"] = causal_results
        except Exception as e:
            results["causal_discovery"] = {"error": str(e)}
            logger.error(f"Causal discovery failed: {e}")

        # (A "memory compression" phase was removed 2026-08-25: it SELECTed candidates,
        # touched no entity row, and reported space_saved_bytes = count * 1024.)

        logger.info("Full consolidation complete")

        return results

    def get_consolidation_stats(self) -> Dict[str, Any]:
        """Get consolidation statistics"""
        conn = self._get_connection()
        cursor = conn.cursor()

        # Total jobs
        cursor.execute("SELECT COUNT(*) FROM consolidation_jobs")
        total_jobs = cursor.fetchone()[0]

        # By status
        cursor.execute(
            """
            SELECT status, COUNT(*)
            FROM consolidation_jobs
            GROUP BY status
            """
        )
        by_status = {row[0]: row[1] for row in cursor.fetchall()}

        # Total results
        cursor.execute(
            """
            SELECT
                SUM(patterns_found) as patterns,
                SUM(chains_created) as chains,
                SUM(links_created) as links,
                SUM(memories_promoted) as promoted,
                SUM(memories_compressed) as compressed
            FROM consolidation_jobs
            WHERE status = 'completed'
            """
        )

        row = cursor.fetchone()
        totals = {
            "patterns_found": row[0] or 0,
            "chains_created": row[1] or 0,
            "links_created": row[2] or 0,
            "memories_promoted": row[3] or 0,
            "memories_compressed": row[4] or 0,
        }

        # Recent jobs
        cursor.execute(
            """
            SELECT job_type, status, started_at, duration_seconds
            FROM consolidation_jobs
            ORDER BY started_at DESC
            LIMIT 10
            """
        )

        recent = []
        for row in cursor.fetchall():
            recent.append(
                {
                    "job_type": row[0],
                    "status": row[1],
                    "started_at": row[2],
                    "duration_seconds": row[3],
                }
            )

        conn.close()

        return {
            "total_jobs": total_jobs,
            "by_status": by_status,
            "totals": totals,
            "recent_jobs": recent,
        }
