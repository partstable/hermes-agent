"""Spawn-budget refusals must never be silent (board card t_f5fc0dc8, factory F1).

When ``max_spawn`` or ``max_in_progress`` is full, ``_tick_spawn_budget``
returns ``(False, None)`` and ``_dispatch_once_locked`` returns BEFORE the
lane loops. Every ``DispatchResult`` list is therefore empty: a ready card is
in neither ``spawned`` nor any ``skipped_*`` list, and a ``dispatch --dry-run
--json`` reads as "board idle" when the truth is "host at capacity".

Contract under test (t_f5fc0dc8 / F1, 2026-12-10): a budget-refused tick must
carry a ``spawn_budget_blocker`` string naming the exhausted cap and its
running/limit counts — surfaced in the CLI JSON and human output — while the
deferred cards stay ``ready``, never failed, blocked or re-ordered. The
memory-pressure refusal keeps its existing ``memory_pressure`` annotation.
"""
from __future__ import annotations

import json

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd

import pytest


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB (house dispatch-test fixture)."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(__import__("pathlib").Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _make_running(conn, title: str = "already running") -> str:
    """One task holding a spawn slot — claimed the house way (a raw
    ``status='running'`` UPDATE is orphan-reconciled back to ready by the
    reclaim phase before the budget gate sees it)."""
    tid = kb.create_task(conn, title=title, assignee="alice", priority=100)
    kb.claim_task(conn, tid)
    return tid


def _make_ready(conn, title: str = "queued card", priority: int = 90) -> str:
    return kb.create_task(conn, title=title, assignee="alice", priority=priority)


def test_full_max_in_progress_is_annotated_not_silent(kanban_home, all_assignees_spawnable):
    """The F1 headline: host cap full -> the tick refuses every spawn BEFORE the
    lane loops, so the ready card is in no list at all. The tick must still name
    why: ``spawn_budget_blocker`` carries the cap and its counts."""
    with kbc.connect() as conn:
        running = _make_running(conn)
        ready = _make_ready(conn)
        res = kbd.dispatch_once(conn, dry_run=True, max_in_progress=1)
    assert res.spawned == []
    assert res.spawn_budget_blocker is not None
    assert res.spawn_budget_blocker.startswith("max_in_progress ")
    assert "1/1" in res.spawn_budget_blocker
    assert "(all boards)" in res.spawn_budget_blocker
    # The invisible-by-construction part of the F1 fault: no skipped_* row.
    assert ready not in res.skipped_unassigned
    assert ready not in res.skipped_nonspawnable
    assert ready not in res.auto_blocked
    assert res.respawn_guarded == []
    # Deferred, never failed or blocked: the card stays queued untouched.
    with kbc.connect() as conn:
        assert kb.get_task(conn, ready).status == "ready"
    _ = running


def test_headroom_dispatches_and_clears_blocker(kanban_home, all_assignees_spawnable):
    """One free slot -> the ready card is admitted (dry-run) and no blocker."""
    with kbc.connect() as conn:
        _make_running(conn)
        ready = _make_ready(conn)
        res = kbd.dispatch_once(conn, dry_run=True, max_in_progress=2)
    assert res.spawn_budget_blocker is None
    assert {tid for (tid, _who, _ws) in res.spawned} == {ready}


def test_full_max_spawn_is_annotated(kanban_home, all_assignees_spawnable):
    """The board-level cap trips the same silent gate; it must be named too."""
    with kbc.connect() as conn:
        _make_running(conn)
        _make_ready(conn)
        res = kbd.dispatch_once(conn, dry_run=True, max_spawn=1)
    assert res.spawned == []
    assert res.spawn_budget_blocker == "max_spawn 1/1 running"


def test_memory_critical_keeps_its_own_annotation(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    """The memory-critical refusal predates F1 and already annotates itself via
    ``memory_pressure``; the new field must not shadow or duplicate it."""
    monkeypatch.setattr(kbd, "_memory_pressure_level", lambda: "critical")
    with kbc.connect() as conn:
        _make_running(conn)
        _make_ready(conn)
        res = kbd.dispatch_once(conn, dry_run=True)
    assert res.memory_pressure == "critical"
    assert res.spawned == []
    assert res.spawn_budget_blocker is None


def test_json_output_carries_the_blocker(kanban_home, all_assignees_spawnable, capsys):
    """``--json`` must surface the blocker — the operator-facing contract that
    failed live at 03:40 on 2026-12-10 (all-empty JSON, no reason anywhere)."""
    from hermes_cli.kanban_ops import _cmd_dispatch

    with kbc.connect() as conn:
        _make_running(conn)
        _make_ready(conn)

    class Args:
        dry_run = True
        json = True
        max = 1  # board cap: 1 running >= 1 -> full

    assert _cmd_dispatch(Args()) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["spawned"] == []
    assert payload["spawn_budget_blocker"] == "max_spawn 1/1 running"
