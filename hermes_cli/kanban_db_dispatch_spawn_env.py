"""Worker-spawn env sizing for the kanban dispatcher (spawn-topic sibling).

Houses the TERMINAL_TIMEOUT sizing a spawned worker gets: when the task's
``max_runtime_seconds`` exceeds the worker's current terminal default, the
override is raised (minus a grace budget) so a long-running worker is not
killed by the generic terminal default before it can make a terminal board
call. Split out of ``kanban_db_dispatch`` to offset that file's growth under
the per-file line ratchet; behaviour is unchanged (moved code keeps its cap).
"""
from __future__ import annotations

from typing import Optional

# Keep a little wall-clock budget for the worker to observe a terminal timeout
# and make a terminal board call (kanban_block/kanban_complete/kanban_request_review)
# before max_runtime_seconds kills it.
KANBAN_TERMINAL_TIMEOUT_GRACE_SECONDS = 30


def _worker_terminal_timeout_env(
    max_runtime_seconds: Optional[int],
    current_timeout: Optional[str],
) -> Optional[str]:
    """Return a worker-scoped TERMINAL_TIMEOUT override, if needed.

    When ``max_runtime_seconds`` exceeds the terminal tool's default timeout,
    raise only the child's default so a long command isn't killed by the
    generic terminal default first.
    """
    if max_runtime_seconds is None:
        return None
    try:
        runtime = int(max_runtime_seconds)
    except (TypeError, ValueError):
        return None
    if runtime <= 0:
        return None

    desired = max(1, runtime - KANBAN_TERMINAL_TIMEOUT_GRACE_SECONDS)
    try:
        existing = int(str(current_timeout).strip()) if current_timeout else 0
    except (TypeError, ValueError):
        existing = 0
    if existing >= desired:
        return None
    return str(desired)
