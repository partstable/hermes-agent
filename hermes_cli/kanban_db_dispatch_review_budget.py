"""Lane enumeration + review-lane budget reservation for the kanban dispatcher.

Houses the two helpers ``_dispatch_once_locked`` uses to split the shared
spawn budget across the ready and review lanes: ``_lane_rows`` (unclaimed
rows of one lane in dispatch order) and ``_any_spawnable_review`` (the
pre-flight that mirrors the review dispatch gates, so the reservation only
withholds ready-lane capacity when a review row can actually consume the
slot). Split out of ``kanban_db_dispatch`` to offset that file's growth under
the per-file line ratchet; behaviour is unchanged (moved code keeps its cap).
Facade names are late-imported inside the functions — no module-level cycle,
and monkeypatching the facade still works.
"""
from __future__ import annotations

import sqlite3
from typing import Optional


def _lane_rows(conn: sqlite3.Connection, status: str) -> list[sqlite3.Row]:
    """Unclaimed rows of one lane in dispatch order. ``priority`` rides along
    for the ``ready_queue_deferred`` diagnostics (t_529013f1)."""
    return conn.execute(
        "SELECT id, assignee, priority FROM tasks "
        f"WHERE status = '{status}' AND claim_lock IS NULL "
        "ORDER BY priority DESC, created_at ASC"
    ).fetchall()


def _any_spawnable_review(
    conn: sqlite3.Connection,
    review_rows: list[sqlite3.Row],
    *,
    per_profile_cap: Optional[int] = None,
    per_profile_running: Optional[dict[str, int]] = None,
) -> bool:
    """Mirror review dispatch gates before reserving ready-lane capacity.

    Unavailable profile metadata retains the historic fail-open behavior. A
    review row that :func:`_dispatch_lane_task` would refuse this tick — its
    assignee already at the per-profile cap, or respawn-guarded — cannot
    consume the reservation, so it must not withhold capacity from an
    otherwise ready task (one such row would pin ``ready_budget`` to 0).
    """
    from hermes_cli.kanban_db_dispatch import (
        _profile_exists_fn,
        check_respawn_guard,
    )

    if not review_rows:
        return False
    profile_exists = _profile_exists_fn()
    running = per_profile_running or {}
    for row in review_rows:
        assignee = row["assignee"]
        if not assignee:
            continue
        if profile_exists is not None and not profile_exists(assignee):
            continue
        if per_profile_cap is not None and running.get(assignee, 0) >= per_profile_cap:
            continue
        if check_respawn_guard(conn, row["id"], lane="review") is None:
            return True
    return False
