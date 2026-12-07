"""Regression test for #t_1433a038: Anthropic OAuth token expires mid-run -> worker dies exit 78.

Root cause: ``resolve_anthropic_token()`` is what the mid-run 401 retry path
(``client_lifecycle._try_refresh_anthropic_client_credentials``) calls to get a fresh bearer. For a
pool-native OAuth grant (``hermes_pkce``, ``manual``, ...) it only ever READS the pool row
(``_resolve_anthropic_pool_token`` is deliberately refresh-free/network-free for diagnostic callers) --
it never checks expiry and never refreshes. Only the borrowed ``claude_code`` file gets a refresh here
(via ``_resolve_claude_code_token_from_credentials``). So a profile running on its OWN pool-native OAuth
grant (not borrowing Claude Code's login) got the exact same expired token back on every 401 retry,
the retry's "did anything change?" check saw no, and the 401 ended the turn instead of recovering.

Incident: two Ripley QC runs on Sonnet died 12:16Z/12:19Z 2026-12-07 with "HTTP 401: OAuth access token
has expired" (exit 78); one lost a 57-minute review. A fresh process moments later worked fine because
*something else* (unrelated to this profile's dying worker) eventually refreshed the singleton -- the
dying worker itself never did.

Fix: ``resolve_anthropic_token(..., stale_token=...)`` force-refreshes the pool entry holding
*stale_token* (via the pool's own ``_refresh_entry(..., force=True)``, which already has a correct,
lock-serialized, single-use-safe refresh implementation for every source) before falling through to
the unchanged legacy resolution. Every existing call site that does not pass ``stale_token`` keeps its
exact prior behavior (verified below).
"""

from __future__ import annotations

import json
import time

import pytest

from agent import anthropic_credentials as AA
from agent.credential_pool import load_pool

MODEL = "claude-sonnet-5"
STALE_ACCESS = "«redacted:sk-ant-oat-stale»"
STALE_REFRESH = "«redacted:sk-ant-ort-stale»"
ROTATED_ACCESS = "«redacted:sk-ant-oat-rotated»"
ROTATED_REFRESH = "«redacted:sk-ant-ort-rotated»"
EXPIRED_MS = 1_000  # long past


@pytest.fixture(autouse=True)
def _clean_spent_registry():
    AA._SPENT_ROTATION_FINGERPRINTS.clear()
    yield
    AA._SPENT_ROTATION_FINGERPRINTS.clear()


@pytest.fixture
def pool_home(tmp_path, monkeypatch):
    """A scratch HERMES_HOME holding one expired pool-native (hermes_pkce) Anthropic OAuth grant,
    with its authoritative singleton file seeded to match (mirrors a real profile's on-disk layout).
    Never touches a real auth.json."""
    home = tmp_path / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_TOKEN", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    (home / "auth.json").write_text(json.dumps({
        "version": 1,
        "credential_pool": {"anthropic": [{
            "id": "e1", "label": "profile-grant", "auth_type": "oauth", "priority": 0,
            "source": "hermes_pkce", "access_token": STALE_ACCESS, "refresh_token": STALE_REFRESH,
            "expires_at_ms": EXPIRED_MS,
        }]},
    }), encoding="utf-8")
    (home / "auth.json").chmod(0o600)
    (home / ".anthropic_oauth.json").write_text(json.dumps({
        "accessToken": STALE_ACCESS, "refreshToken": STALE_REFRESH, "expiresAt": EXPIRED_MS,
    }), encoding="utf-8")
    (home / ".anthropic_oauth.json").chmod(0o600)
    # No Claude Code login borrowed in this scenario — isolates the pool-native path.
    monkeypatch.setattr(AA, "_read_claude_code_credentials_from_keychain", lambda: None)
    monkeypatch.setattr(AA, "claude_code_credentials_path", lambda: tmp_path / "no-claude-code" / ".credentials.json")
    return home


def _rotating_refresh(refresh_token, use_json=False):
    assert refresh_token == STALE_REFRESH, f"must POST the stored refresh_token, got {refresh_token!r}"
    return {
        "access_token": ROTATED_ACCESS, "refresh_token": ROTATED_REFRESH,
        "expires_at_ms": int(time.time() * 1000) + 3_600_000,
    }


def test_401_retry_without_fix_would_replay_the_same_expired_token(pool_home, monkeypatch):
    """Pins the bug precisely: with no refresh ever attempted, repeated resolution is a no-op forever
    (this is exactly what made the mid-run 401 retry's "did the token change?" check see 'no')."""
    monkeypatch.setattr(AA, "refresh_anthropic_oauth_pure", _rotating_refresh)
    assert AA.resolve_anthropic_token(model=MODEL) == STALE_ACCESS
    assert AA.resolve_anthropic_token(model=MODEL) == STALE_ACCESS, (
        "without stale_token, resolution must stay read-only/unrefreshed (back-compat for every "
        "existing call site: diagnostics, cold-start construction with a live token, etc.)"
    )


def test_stale_token_hint_forces_a_real_refresh_and_persists_it(pool_home, monkeypatch):
    """The fix: the 401 retry path's resolve_anthropic_token(stale_token=<the bearer that 401'd>)
    must get back a DIFFERENT, live token, with the rotated pair durably committed."""
    monkeypatch.setattr(AA, "refresh_anthropic_oauth_pure", _rotating_refresh)

    new_token = AA.resolve_anthropic_token(model=MODEL, stale_token=STALE_ACCESS)

    assert new_token == ROTATED_ACCESS, "the 401 retry must receive the freshly rotated access token"
    assert new_token != STALE_ACCESS, "a token identical to the stale one would look like 'no refresh happened'"

    pool = load_pool("anthropic")
    entry = next(e for e in pool.entries() if e.id == "e1")
    assert entry.access_token == ROTATED_ACCESS
    assert entry.refresh_token == ROTATED_REFRESH, "the rotated refresh_token must be committed too (single-use)"

    on_disk = json.loads((pool_home / ".anthropic_oauth.json").read_text(encoding="utf-8"))
    assert on_disk["accessToken"] == ROTATED_ACCESS, "the authoritative singleton must hold the new pair"


def test_stale_token_mismatch_does_not_force_a_spurious_refresh(pool_home, monkeypatch):
    """If the caller's stale_token does not match what the pool currently holds (e.g. a peer process
    already rotated it, or a non-OAuth caller passed something unrelated), no refresh POST fires."""
    posts = []

    def _tracking_refresh(refresh_token, use_json=False):
        posts.append(refresh_token)
        return _rotating_refresh(refresh_token, use_json=use_json)

    monkeypatch.setattr(AA, "refresh_anthropic_oauth_pure", _tracking_refresh)

    token = AA.resolve_anthropic_token(model=MODEL, stale_token="some-other-token-not-in-the-pool")

    assert token == STALE_ACCESS, "resolution falls through unchanged when stale_token doesn't match"
    assert posts == [], "no refresh_token should ever be spent on a stale_token mismatch"


def test_revoked_race_adopts_sibling_rotated_token_without_a_spurious_refresh(pool_home, monkeypatch):
    """Fleet P0 2026-12-07 (t_ae74d863), 401 'OAuth access token has been REVOKED': two kanban workers
    on the SAME profile (ripley, ts-dev, devops all showed this) race the same stale token's 401.
    Whichever wins the pool's lock force-refreshes and commits a brand-new token first; the LOSER's own
    force-refresh attempt then finds no pool entry still holding the stale token it was about to
    replace (the winner already rotated it out from under it). Before this fix that returned None,
    which the caller folded back to the UNCHANGED stale token, so the loser's "did anything change?"
    check saw no and its turn still died (exit 78) on a token it already knows is dead. After this fix,
    the loser re-reads the pool fresh and adopts the winner's already-rotated token directly instead —
    and spends no second refresh_token POST on a grant that's already current."""
    # Simulate the sibling's refresh having already landed on disk: the pool now holds ROTATED_ACCESS,
    # not the STALE_ACCESS our (losing) caller is still holding from before the race.
    (pool_home / "auth.json").write_text(json.dumps({
        "version": 1,
        "credential_pool": {"anthropic": [{
            "id": "e1", "label": "profile-grant", "auth_type": "oauth", "priority": 0,
            "source": "hermes_pkce", "access_token": ROTATED_ACCESS, "refresh_token": ROTATED_REFRESH,
            "expires_at_ms": int(time.time() * 1000) + 3_600_000,
        }]},
    }), encoding="utf-8")
    (pool_home / "auth.json").chmod(0o600)
    (pool_home / ".anthropic_oauth.json").write_text(json.dumps({
        "accessToken": ROTATED_ACCESS, "refreshToken": ROTATED_REFRESH,
        "expiresAt": int(time.time() * 1000) + 3_600_000,
    }), encoding="utf-8")
    (pool_home / ".anthropic_oauth.json").chmod(0o600)

    posts = []

    def _tracking_refresh(refresh_token, use_json=False):
        posts.append(refresh_token)
        return _rotating_refresh(refresh_token, use_json=use_json)

    monkeypatch.setattr(AA, "refresh_anthropic_oauth_pure", _tracking_refresh)

    result = AA._force_refresh_anthropic_pool_entry(STALE_ACCESS)

    assert result == ROTATED_ACCESS, "the loser must adopt the winner's already-rotated token"
    assert posts == [], "no refresh_token should be spent re-refreshing a grant that's already current"


def test_revoked_still_refreshes_for_real_when_nobody_else_won_the_race(pool_home, monkeypatch):
    """The re-read-first guard must not become a silent no-op: when the pool genuinely still holds the
    stale token (no sibling beat us to it), the real force-refresh must still fire and persist."""
    monkeypatch.setattr(AA, "refresh_anthropic_oauth_pure", _rotating_refresh)

    result = AA._force_refresh_anthropic_pool_entry(STALE_ACCESS)

    assert result == ROTATED_ACCESS
    pool = load_pool("anthropic")
    entry = next(e for e in pool.entries() if e.id == "e1")
    assert entry.access_token == ROTATED_ACCESS, "the real refresh must still be committed to the pool"


def test_revoked_race_with_entry_fully_gone_still_fails_closed(pool_home, monkeypatch):
    """If the stale token is gone from the pool AND the fresh re-read can't find any live OAuth token
    either (e.g. the row was removed outright, not just rotated), this must still fail closed (None),
    never fabricate a token or crash."""
    (pool_home / "auth.json").write_text(json.dumps({"version": 1}), encoding="utf-8")
    (pool_home / "auth.json").chmod(0o600)
    monkeypatch.setattr(AA, "_read_claude_code_credentials_from_keychain", lambda: None)

    posts = []
    monkeypatch.setattr(AA, "refresh_anthropic_oauth_pure", lambda *a, **k: posts.append(1) or _rotating_refresh(*a, **k))

    result = AA._force_refresh_anthropic_pool_entry(STALE_ACCESS)

    assert result is None
    assert posts == [], "no refresh should ever be attempted when there is nothing live to refresh"


def test_claude_code_source_is_untouched_by_the_pool_force_refresh(pool_home, monkeypatch, tmp_path):
    """A borrowed claude_code row must keep using its own dedicated refresh path
    (_resolve_claude_code_token_from_credentials), never the pool force-refresh added here."""
    cred_path = tmp_path / "claude" / ".credentials.json"
    cred_path.parent.mkdir(parents=True, exist_ok=True)
    cred_path.write_text(json.dumps({"claudeAiOauth": {
        "accessToken": STALE_ACCESS, "refreshToken": STALE_REFRESH, "expiresAt": EXPIRED_MS,
    }}), encoding="utf-8")
    monkeypatch.setattr(AA, "claude_code_credentials_path", lambda: cred_path)
    # Wipe the pool-native row so the only source for this resolve is the claude_code file.
    (pool_home / "auth.json").write_text(json.dumps({"version": 1}), encoding="utf-8")

    monkeypatch.setattr(AA, "refresh_anthropic_oauth_pure", _rotating_refresh)

    token = AA.resolve_anthropic_token(model=MODEL, stale_token=STALE_ACCESS)
    assert token == ROTATED_ACCESS, "claude_code's own refresh path must still fire (unchanged behavior)"
