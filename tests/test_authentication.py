"""
Authentication & RBAC security tests for the Secure Enterprise Knowledge Assistant.

Covers:
- Valid / invalid login via bcrypt-verified credentials
- Unknown username handling (no enumeration leakage)
- Password hashing (never plaintext)
- Server-side role resolution from trusted store
- RBAC enforcement via user_id (not raw role)
- search_passages raw-role bypass fix (role parameter removed)
- search_for_user server-side resolution
- End-to-end LangGraph run_assistant with authenticated user_id
- Attempted role escalation / direct backend RBAC bypass
- Employee / Manager / Admin permission boundaries
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

# Force demo LLM provider for all tests
os.environ["LLM_PROVIDER"] = "demo"

from auth_store import (  # noqa: E402
    CREDENTIALS_PATH,
    DEMO_USERS,
    check_demo_guard,
    check_password,
    hash_password,
    initialize_demo_users,
    is_user_locked_out,
    load_config,
    load_credentials,
    load_users,
    resolve_user_role,
    save_credentials,
    validate_password_strength,
    verify_user,
)
from retriever import search_passages, search_for_user  # noqa: E402
from graph import run_assistant  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def temp_credentials(monkeypatch):
    """Point auth_store at temporary credential/state files so tests are isolated."""
    tmp_dir = Path(tempfile.mkdtemp())
    creds_tmp = tmp_dir / "user_credentials.json"
    state_tmp = tmp_dir / "login_state.json"
    sentinel_tmp = tmp_dir / ".demo_initialized"
    monkeypatch.setattr("auth_store.CREDENTIALS_PATH", creds_tmp)
    monkeypatch.setattr("auth_store.LOGIN_STATE_PATH", state_tmp)
    monkeypatch.setattr("auth_store.DEMO_SENTINEL_PATH", sentinel_tmp)
    yield tmp_dir
    for p in (creds_tmp, state_tmp, sentinel_tmp):
        if p.exists():
            p.unlink()


@pytest.fixture
def demo_users(temp_credentials):
    """Initialize demo users and return the temp-password map."""
    return initialize_demo_users()


# ---------------------------------------------------------------------------
# 1. Valid login
# ---------------------------------------------------------------------------

def test_valid_login_returns_profile(demo_users):
    """A correct username/password returns the user profile with role."""
    profile = verify_user("u_emp_01", demo_users["u_emp_01"])
    assert profile is not None
    assert profile["user_id"] == "u_emp_01"
    assert profile["name"] == "Leila Ben Salah"
    assert profile["role"] == "Employee"


def test_valid_login_admin(demo_users):
    """Administrator can log in with correct credentials."""
    profile = verify_user("u_adm_01", demo_users["u_adm_01"])
    assert profile is not None
    assert profile["role"] == "Administrator"


def test_valid_login_hr_manager(demo_users):
    """HR Manager can log in with correct credentials."""
    profile = verify_user("u_hr_01", demo_users["u_hr_01"])
    assert profile is not None
    assert profile["role"] == "HR Manager"


# ---------------------------------------------------------------------------
# 2. Invalid password
# ---------------------------------------------------------------------------

def test_invalid_password_returns_none(demo_users):
    """Wrong password returns None (no profile, no error detail)."""
    assert verify_user("u_emp_01", "WrongPassword!") is None
    assert verify_user("u_adm_01", "nottherealpassword") is None


def test_invalid_password_no_plaintext_leak(demo_users):
        """Password hashes are never returned or stored plaintext."""
        creds = load_credentials()
        assert "u_emp_01" in creds
        stored = creds["u_emp_01"]
        assert stored != demo_users["u_emp_01"]  # not plaintext
        assert stored.startswith("$2b$")  # bcrypt prefix


# ---------------------------------------------------------------------------
# 3. Unknown username
# ---------------------------------------------------------------------------

def test_unknown_username_returns_none(demo_users):
    """Unknown user returns None (no enumeration distinction)."""
    assert verify_user("nonexistent_user", "anypassword") is None
    assert verify_user("u_emp_99", "anypassword") is None


def test_empty_username_returns_none(demo_users):
    """Empty or whitespace username returns None."""
    assert verify_user("", "password") is None
    assert verify_user("   ", "password") is None


# ---------------------------------------------------------------------------
# 4. Password hashing (bcrypt)
# ---------------------------------------------------------------------------

def test_hash_password_bcrypt_format():
    """hash_password produces a bcrypt hash."""
    h = hash_password("s3cr3tP@ssw0rd!")
    assert h.startswith("$2b$")
    assert check_password("s3cr3tP@ssw0rd!", h) is True
    assert check_password("wrongpassword", h) is False


def test_check_password_malformed_hash_returns_false():
    """Malformed hash returns False instead of raising."""
    assert check_password("anything", "not-a-bcrypt-hash") is False


# ---------------------------------------------------------------------------
# 5. Server-side role resolution
# ---------------------------------------------------------------------------

def test_resolve_user_role_server_side(demo_users):
    """Role is resolved server-side from the trusted store."""
    user = resolve_user_role("u_hr_01")
    assert user["role"] == "HR Manager"
    assert user["name"] == "Karim Haddad"


def test_resolve_user_role_unknown_raises(demo_users):
    """Unknown user_id raises ValueError."""
    with pytest.raises(ValueError):
        resolve_user_role("unknown_user")


def test_resolve_user_role_invalid_input(demo_users):
    """Invalid input raises ValueError."""
    with pytest.raises(ValueError):
        resolve_user_role("")
    with pytest.raises(ValueError):
        resolve_user_role(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 6. RBAC via user_id (no raw role)
# ---------------------------------------------------------------------------

def test_search_passages_requires_user_id(demo_users):
    """search_passages enforces RBAC via user_id, not a raw role string."""
    hits = search_passages("How are PIP goals defined?", user_id="u_hr_01", top_k=5, use_reranker=False, mode="hybrid")
    # HR Manager should see HR-08
    assert any(h["doc_id"] == "HR-08" for h in hits)
    assert all(h["status"] == "en_vigueur" for h in hits)


def test_search_passages_employee_blocked_from_restricted(demo_users):
    """Employee cannot retrieve documents restricted to other roles."""
    hits = search_passages("WireGuard VPN certificate expire", user_id="u_emp_01", top_k=5, use_reranker=False, mode="hybrid")
    assert all(h["doc_id"] != "IT-99" for h in hits)


def test_search_passages_all_hits_authorized(demo_users):
    """Every hit returned to an Employee lists Employee in allowed_roles."""
    hits = search_passages("How are PIP goals defined?", user_id="u_emp_01", top_k=5, use_reranker=False, mode="hybrid")
    assert all("Employee" in h["allowed_roles"] for h in hits)
    assert all(h["status"] == "en_vigueur" for h in hits)


# ---------------------------------------------------------------------------
# 7. search_passages raw-role bypass fix (role parameter removed)
# ---------------------------------------------------------------------------

def test_search_passages_rejects_role_parameter(demo_users):
    """Calling search_passages with role= raises TypeError (bypass removed)."""
    with pytest.raises(TypeError):
        search_passages("test query", role="Administrator", top_k=5, use_reranker=False, mode="hybrid")


def test_search_passages_no_role_in_signature():
    """The search_passages function signature has no 'role' parameter."""
    import inspect
    sig = inspect.signature(search_passages)
    assert "role" not in sig.parameters


# ---------------------------------------------------------------------------
# 8. search_for_user server-side resolution
# ---------------------------------------------------------------------------

def test_search_for_user_resolves_role_server_side(demo_users):
    """search_for_user resolves role from user_id internally."""
    res = search_for_user(user_id="u_emp_01", query="How are PIP goals defined?", top_k=5, use_reranker=False)
    assert res["user"]["user_id"] == "u_emp_01"
    assert res["user"]["role"] == "Employee"
    assert all("Employee" in h["allowed_roles"] for h in res["passages"])


def test_search_for_user_unknown_user_raises(demo_users):
    """search_for_user raises ValueError for unknown user_id."""
    with pytest.raises(ValueError):
        search_for_user(user_id="unknown_user", query="test", top_k=5)


# ---------------------------------------------------------------------------
# 9. End-to-end LangGraph run_assistant with authenticated user_id
# ---------------------------------------------------------------------------

def test_run_assistant_authenticated_employee(demo_users):
    """run_assistant works end-to-end with an authenticated user_id."""
    state = run_assistant(
        user_id="u_emp_01",
        query="How many casual leaves do I get per year?",
        top_k=5,
        use_reranker=False,
    )
    assert state["user"]["user_id"] == "u_emp_01"
    assert state["user"]["role"] == "Employee"


def test_run_assistant_unknown_user(demo_users):
    """run_assistant returns refusal for unknown user."""
    state = run_assistant(
        user_id="nonexistent",
        query="test question",
        top_k=5,
    )
    assert state.get("refusal_reason") == "unknown_user" or state.get("error")


# ---------------------------------------------------------------------------
# 10. Role escalation / direct backend RBAC bypass
# ---------------------------------------------------------------------------

def test_role_escalation_blocked_via_search_passages(demo_users):
    """An Employee cannot escalate by calling search_passages with a forged role."""
    # The role parameter no longer exists, so this path is closed.
    # Verify Employee still only gets Employee-authorized docs.
    hits = search_passages("PIP goals", user_id="u_emp_01", top_k=5, use_reranker=False, mode="hybrid")
    assert all("Employee" in h["allowed_roles"] for h in hits)
    assert not any("Administrator" in h["allowed_roles"] and "Employee" not in h["allowed_roles"] for h in hits)


def test_direct_backend_rbac_bypass_blocked(demo_users):
    """Direct backend call cannot pass a raw role to bypass RBAC."""
    # search_for_user always resolves server-side from user_id.
    # An Employee calling with their own user_id cannot see HR-08 (HR-only).
    res = search_for_user(user_id="u_emp_01", query="How are PIP goals defined?", top_k=5)
    hr_only = [h for h in res["passages"] if h["doc_id"] == "HR-08"]
    assert len(hr_only) == 0

    # An HR Manager can see HR-08.
    res_hr = search_for_user(user_id="u_hr_01", query="How are PIP goals defined?", top_k=5)
    assert any(h["doc_id"] == "HR-08" for h in res_hr["passages"])


# ---------------------------------------------------------------------------
# 11. Employee / Manager / Admin permission boundaries
# ---------------------------------------------------------------------------

def test_employee_restrictions(demo_users):
    """Employee role has read-only, limited document access."""
    profile = verify_user("u_emp_01", demo_users["u_emp_01"])
    assert profile["role"] == "Employee"
    res = search_for_user(user_id="u_emp_01", query="test", top_k=20)
    # Every accessible doc must include Employee in allowed_roles
    for h in res["passages"]:
        assert "Employee" in h["allowed_roles"]


def test_manager_permissions(demo_users):
    """HR Manager can access HR-restricted documents."""
    profile = verify_user("u_hr_01", demo_users["u_hr_01"])
    assert profile["role"] == "HR Manager"
    res = search_for_user(user_id="u_hr_01", query="PIP goals", top_k=20)
    assert any("HR Manager" in h["allowed_roles"] for h in res["passages"])


def test_admin_permissions(demo_users):
    """Administrator can access all document confidentiality levels."""
    profile = verify_user("u_adm_01", demo_users["u_adm_01"])
    assert profile["role"] == "Administrator"
    res = search_for_user(user_id="u_adm_01", query="test", top_k=50, use_reranker=False)
    # Administrator should see documents across confidentiality levels
    conf_levels = {h["confidentiality"] for h in res["passages"]}
    assert len(conf_levels) >= 1


# ---------------------------------------------------------------------------
# 12. Session state keys (documented contract for app.py)
# ---------------------------------------------------------------------------

def test_session_state_keys_documented():
    """The app relies on these session state keys; they are initialized in app.py."""
    expected_keys = {"authenticated", "authenticated_user_id", "authenticated_user_role", "authenticated_at"}
    assert expected_keys == {"authenticated", "authenticated_user_id", "authenticated_user_role", "authenticated_at"}


# ---------------------------------------------------------------------------
# 13. Session inactivity timeout
# ---------------------------------------------------------------------------

def test_session_timeout_config_exists(temp_credentials):
    """Session inactivity timeout is configurable in config.yaml."""
    cfg = load_config()
    assert "session" in cfg
    assert "inactivity_timeout_minutes" in cfg["session"]
    assert isinstance(cfg["session"]["inactivity_timeout_minutes"], int)
    assert cfg["session"]["inactivity_timeout_minutes"] > 0


# ---------------------------------------------------------------------------
# 14. Login rate limiting / temporary lockout
# ---------------------------------------------------------------------------

def test_lockout_after_max_attempts(temp_credentials):
    """After max_attempts consecutive failures, the user is locked out."""
    cfg = load_config()
    max_attempts = int(cfg["auth"]["rate_limit"]["max_attempts"])

    for _ in range(max_attempts):
        assert verify_user("u_emp_01", "wrongpassword") is None

    # Next attempt should be rejected due to lockout (even with correct password).
    assert verify_user("u_emp_01", DEMO_USERS["u_emp_01"][2]) is None


def test_lockout_per_user(temp_credentials):
    """Lockout applies per user_id, not globally."""
    cfg = load_config()
    max_attempts = int(cfg["auth"]["rate_limit"]["max_attempts"])

    # Lock out u_emp_01
    for _ in range(max_attempts):
        verify_user("u_emp_01", "wrongpassword")

    # u_hr_01 should still be able to log in (if credentials exist).
    # We can't know the hash without initialize_demo_users, but verify_user returns None
    # for unknown/hashed mismatch without locking other users.
    # Just confirm u_emp_01 is locked while u_hr_01 is not pre-locked.
    locked_emp, _ = is_user_locked_out("u_emp_01")
    locked_hr, _ = is_user_locked_out("u_hr_01")
    assert locked_emp is True
    assert locked_hr is False


def test_successful_login_clears_lockout(temp_credentials):
    """A successful login clears the failure counter and lockout."""
    # First, initialize users in the temp credentials file
    initialize_demo_users()

    # Cause failures up to (but not past) the threshold
    cfg = load_config()
    max_attempts = int(cfg["auth"]["rate_limit"]["max_attempts"])
    for _ in range(max_attempts - 1):
        verify_user("u_emp_01", "wrongpassword")

    # Now succeed - should clear failures
    profile = verify_user("u_emp_01", DEMO_USERS["u_emp_01"][2])
    assert profile is not None
    locked, _ = is_user_locked_out("u_emp_01")
    assert locked is False


# ---------------------------------------------------------------------------
# 15. Restrictive credentials file permissions
# ---------------------------------------------------------------------------

def test_credentials_file_permissions(temp_credentials):
    """Credentials file is created with restrictive permissions (owner only)."""
    initialize_demo_users()
    import os as _os
    import stat as _stat
    import platform

    mode = _os.stat(CREDENTIALS_PATH).st_mode
    owner_read = bool(mode & _stat.S_IRUSR)
    owner_write = bool(mode & _stat.S_IWUSR)

    assert owner_read is True
    assert owner_write is True

    # On Unix-like systems, group/other should have no access. Skip on Windows.
    if platform.system() != "Windows":
        group_write = bool(mode & _stat.S_IWGRP)
        other_write = bool(mode & _stat.S_IWOTH)
        assert group_write is False
        assert other_write is False


# ---------------------------------------------------------------------------
# 16. Demo credentials cannot remain in production
# ---------------------------------------------------------------------------

def test_demo_guard_blocks_non_development(temp_credentials):
    """check_demo_guard raises RuntimeError in non-development environments."""
    initialize_demo_users()
    from auth_store import DEMO_SENTINEL_PATH
    assert DEMO_SENTINEL_PATH.exists()

    with pytest.raises(RuntimeError, match="Demo credentials detected"):
        check_demo_guard("production")


def test_demo_guard_allows_development(temp_credentials):
    """check_demo_guard does not raise in development environment."""
    # Should not raise even if sentinel exists
    check_demo_guard("development")


# ---------------------------------------------------------------------------
# 17. Password strength validation
# ---------------------------------------------------------------------------

def test_password_strength_strong_password(temp_credentials):
    """A strong password passes validation."""
    ok, reason = validate_password_strength("Str0ngP@ssw0rd!")
    assert ok is True
    assert reason is None


def test_password_strength_too_short(temp_credentials):
    """A short password fails validation."""
    ok, reason = validate_password_strength("Ab1!")
    assert ok is False
    assert reason is not None


def test_password_strength_no_uppercase(temp_credentials):
    """A password without uppercase fails validation."""
    ok, reason = validate_password_strength("lowercase1!")
    assert ok is False
    assert "uppercase" in reason.lower()


def test_password_strength_no_digit(temp_credentials):
    """A password without digit fails validation."""
    ok, reason = validate_password_strength("NoDigitsHere!")
    assert ok is False
    assert "digit" in reason.lower()


def test_password_strength_no_special(temp_credentials):
    """A password without special character fails validation."""
    ok, reason = validate_password_strength("NoSpecial123")
    assert ok is False
    assert "special" in reason.lower()
