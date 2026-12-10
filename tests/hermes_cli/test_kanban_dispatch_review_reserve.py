"""Review-lane reservation must not silently swallow the ready lane (t_529013f1).

With ``spawn_budget == 1`` and a spawnable review row present, the
review-lane reservation pins ``ready_budget`` to ``max(1 - 1, 0) = 0`` and the
ready loop breaks at row 0 — BEFORE attempting any ready card. The budget was
never exhausted (``may_spawn`` was True), so the ready card used to print
NOTHING — no Spawned/Deferred/Guarded/Skipped — while the review card showed
under Spawned. Same operator-facing symptom as factory F1 (ready card absent
from every bucket), different code path; ``factory/F1-dispatcher-fault.md``
§ F1b documents it as the second silent path PR #8 did NOT close.

Contract under test (t_529013f1, 2026-12-10): a tick whose ready loop ends on
the budget break with rows never attempted must name them in
``ready_queue_deferred`` — ``(task_id, assignee, priority)`` tuples plus a
reason — surfaced in the CLI JSON and human output. Diagnostics only: the
deferred cards stay ``ready``, never failed, blocked or re-ordered, and a
tick that attempts every ready row annotates nothing.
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


def _make_review(conn, title: str = "review card", reviewer: str = "bob") -> str:
    """One ready card handed to the review lane the house way."""
    tid = kb.create_task(conn, title=title, assignee="alice", priority=95)
    assert kb.request_review(
        conn, tid, summary="Implementation complete\nfull details below", reviewer=reviewer,
    ) is True
    return tid


def test_review_reservation_defers_ready_rows_not_silently(
    kanban_home, all_assignees_spawnable,
):
    """The F1b headline: budget 1 + one spawnable review row -> the reservation
    pins ``ready_budget`` to 0, the ready loop breaks at row 0 and the ready
    card must appear in ``ready_queue_deferred`` (reason: the reservation) —
    in NO other bucket, never silently dropped."""
    with kbc.connect() as conn:
        running = _make_running(conn)
        ready = _make_ready(conn)
        review = _make_review(conn)
        res = kbd.dispatch_once(conn, dry_run=True, max_in_progress=2)
    # The review card took the only slot.
    assert {tid for (tid, _who, _ws) in res.spawned} == {review}
    # The ready card is named in the new bucket, with its lane priority.
    assert res.ready_queue_deferred == [(ready, "alice", 90)]
    assert res.ready_queue_deferred_reason == "slot reserved for review lane"
    # The invisible-by-construction part of the F1b fault: no other bucket.
    assert ready not in res.skipped_unassigned
    assert ready not in res.skipped_nonspawnable
    assert ready not in res.auto_blocked
    assert res.respawn_guarded == []
    # Deferred, never failed or blocked: the card stays queued untouched.
    with kbc.connect() as conn:
        assert kb.get_task(conn, ready).status == "ready"
    _ = running


def test_no_unattempted_rows_no_annotation(kanban_home, all_assignees_spawnable):
    """Headroom for both lanes -> every ready row is attempted, so the
    diagnostics stay empty (the annotation must not cry wolf)."""
    with kbc.connect() as conn:
        running = _make_running(conn)
        ready = _make_ready(conn)
        review = _make_review(conn)
        res = kbd.dispatch_once(conn, dry_run=True, max_in_progress=3)
    assert {tid for (tid, _who, _ws) in res.spawned} == {ready, review}
    assert res.ready_queue_deferred == []
    assert res.ready_queue_deferred_reason is None
    _ = running


def test_budget_exhausted_by_ready_spawns_annotates(kanban_home, all_assignees_spawnable):
    """Plain mid-lane exhaustion (no review rows at all) annotates the rows
    the loop never attempted too — with the budget reason, not the
    reservation reason."""
    with kbc.connect() as conn:
        running = _make_running(conn)
        ready_a = _make_ready(conn, title="queued a", priority=95)
        ready_b = _make_ready(conn, title="queued b", priority=90)
        res = kbd.dispatch_once(conn, dry_run=True, max_in_progress=2)
    assert {tid for (tid, _who, _ws) in res.spawned} == {ready_a}
    assert res.ready_queue_deferred == [(ready_b, "alice", 90)]
    assert res.ready_queue_deferred_reason == "spawn budget exhausted"
    with kbc.connect() as conn:
        assert kb.get_task(conn, ready_b).status == "ready"
    _ = running


def test_json_output_carries_the_deferred_rows(
    kanban_home, all_assignees_spawnable, capsys,
):
    """``--json`` must surface the deferred rows — the operator-facing
    contract that failed live in the F1b class (ready card in no bucket)."""
    from hermes_cli.kanban_ops import _cmd_dispatch

    with kbc.connect() as conn:
        ready = _make_ready(conn)
        review = _make_review(conn)

    class Args:
        dry_run = True
        json = True
        max = 1  # 0 running + max_spawn 1 -> spawn_budget 1, reservation pins ready lane to 0

    assert _cmd_dispatch(Args()) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [row["task_id"] for row in payload["ready_queue_deferred"]] == [ready]
    assert payload["ready_queue_deferred"][0]["assignee"] == "alice"
    assert payload["ready_queue_deferred"][0]["priority"] == 90
    assert payload["ready_queue_deferred_reason"] == "slot reserved for review lane"
    assert {row["task_id"] for row in payload["spawned"]} == {review}


def test_human_output_prints_the_reservation_line(
    kanban_home, all_assignees_spawnable, capsys,
):
    """The human dry-run must print the queued line: count, reason, and the
    top deferred card with its priority — not silence."""
    from hermes_cli.kanban_ops import _cmd_dispatch

    with kbc.connect() as conn:
        ready = _make_ready(conn)
        _make_review(conn)

    class Args:
        dry_run = True
        json = False
        max = 1  # 0 running + max_spawn 1 -> spawn_budget 1, reservation pins ready lane to 0

    assert _cmd_dispatch(Args()) == 0
    out = capsys.readouterr().out
    assert (
        f"Queued (ready lane not attempted this tick — slot reserved for review lane): "
        f"1, top: {ready} (p90)" in out
    )
