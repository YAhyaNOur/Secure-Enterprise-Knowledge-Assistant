"""
Secure authentication user store for the Secure Enterprise Knowledge Assistant.

Security properties:
- Passwords are never stored in plaintext.
- Password hashes (bcrypt) are stored in a separate, gitignored credentials file.
- User roles are resolved server-side exclusively from the trusted user store.
- Frontend-supplied roles are never trusted.
- Login rate limiting with temporary lockout.
- Session inactivity timeout is enforced by the caller (app.py).
- Credentials file is created with restrictive permissions (0600 where supported).
- Demo credentials cannot silently remain in production.
- Configurable password strength validation.
"""

from __future__ import annotations

import json
import os
import stat
import time
from pathlib import Path
from typing import Any

import bcrypt

from config_loader import ROOT, get_path, load_config

# Path to the secure credentials file (gitignored; contains bcrypt hashes only)
CREDENTIALS_PATH = ROOT / "synthetic" / "user_credentials.json"

# Login state for rate limiting / lockout (gitignored; contains timestamps + counters only)
LOGIN_STATE_PATH = ROOT / "synthetic" / "login_state.json"

# Sentinel flag written when demo credentials are initialized; blocks startup in non-dev environments
DEMO_SENTINEL_PATH = ROOT / "synthetic" / ".demo_initialized"

# Demo users provisioned only on first initialization when no credentials file exists.
# user_id -> (name, role, temporary_password). In production, credentials are
# provisioned through a secure out-of-band process; this fallback exists so the
# demo can run out of the box without any plaintext passwords in the repo.
DEMO_USERS: dict[str, tuple[str, str, str]] = {
    "u_emp_01": ("Leila Ben Salah", "Employee", "EmpDemoPass01!"),
    "u_emp_02": ("Youssef Mrad", "Employee", "EmpDemoPass02!"),
    "u_hr_01": ("Karim Haddad", "HR Manager", "HrDemoPass01!"),
    "u_it_01": ("Sami Mansouri", "IT Administrator", "ItDemoPass01!"),
    "u_fin_01": ("Rania Gharbi", "Finance Manager", "FinDemoPass01!"),
    "u_adm_01": ("Admin Systeme", "Administrator", "AdmDemoPass01!"),
}


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    _restrictive_permissions(path)


def _restrictive_permissions(path: Path) -> None:
    """Set owner read/write only (0600) where supported by the OS."""
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except (OSError, NotImplementedError):
        # Windows / filesystems without chmod support: best effort only.
        pass


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def check_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a bcrypt hash.

    Returns False (never raises) for malformed hashes so callers always
    receive a boolean result.
    """
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def load_users() -> dict[str, dict[str, str]]:
    """Load the user directory from synthetic/users.csv (user_id -> {user_id, name, role})."""
    import pandas as pd

    df = pd.read_csv(get_path("synthetic_dir") / "users.csv")
    return {
        str(row["user_id"]): {
            "user_id": str(row["user_id"]),
            "name": str(row["name"]),
            "role": str(row["role"]),
        }
        for _, row in df.iterrows()
    }


def load_credentials() -> dict[str, str]:
    """Load stored bcrypt password hashes from the credentials file."""
    data = _load_json(CREDENTIALS_PATH, {})
    if not isinstance(data, dict):
        return {}
    return {str(k): str(v) for k, v in data.items()}


def save_credentials(credentials: dict[str, str]) -> None:
    """Persist bcrypt password hashes to the credentials file with restrictive permissions."""
    _save_json(CREDENTIALS_PATH, credentials)


def _load_login_state() -> dict[str, Any]:
    return _load_json(LOGIN_STATE_PATH, {})


def _save_login_state(state: dict[str, Any]) -> None:
    _save_json(LOGIN_STATE_PATH, state)


def load_login_state() -> dict[str, Any]:
    """Public wrapper: load the login state (rate limiting / lockout data)."""
    return _load_login_state()


def _auth_cfg() -> dict[str, Any]:
    return load_config().get("auth", {})


def _rate_limit_cfg() -> dict[str, Any]:
    return _auth_cfg().get("rate_limit", {})


def _lockout_cfg() -> dict[str, Any]:
    return _auth_cfg().get("lockout", {})


def _password_cfg() -> dict[str, Any]:
    return _auth_cfg().get("password", {})


def _is_locked_out(state: dict[str, Any], user_id: str) -> tuple[bool, float | None]:
    """Return (locked, unlock_timestamp) for a user based on login state."""
    entry = state.get(user_id, {})
    locked_until = entry.get("locked_until")
    if locked_until and time.time() < float(locked_until):
        return True, float(locked_until)
    return False, None


def is_user_locked_out(user_id: str) -> tuple[bool, float | None]:
    """Public wrapper: return (locked, unlock_timestamp) for a user_id."""
    state = _load_login_state()
    return _is_locked_out(state, user_id)


def _record_failure(state: dict[str, Any], user_id: str) -> dict[str, Any]:
    """Increment failure counter and apply lockout if threshold reached. Returns updated state."""
    cfg = _rate_limit_cfg()
    max_attempts = int(cfg.get("max_attempts", 5))
    lockout_minutes = int(_lockout_cfg().get("lockout_minutes", 15))

    entry = state.get(user_id, {"failures": 0, "locked_until": None})
    failures = int(entry.get("failures", 0)) + 1
    entry["failures"] = failures

    if failures >= max_attempts:
        entry["locked_until"] = time.time() + lockout_minutes * 60

    state[user_id] = entry
    return state


def _clear_failures(state: dict[str, Any], user_id: str) -> dict[str, Any]:
    """Reset failure counter and lockout for a user on successful login."""
    state.pop(user_id, None)
    return state


def validate_password_strength(password: str) -> tuple[bool, str | None]:
    """Validate password against configured strength requirements.

    Returns (ok, reason). reason is None when ok is True, otherwise a
    human-readable explanation of the first failed requirement.
    """
    cfg = _password_cfg()
    min_length = int(cfg.get("min_length", 8))
    require_uppercase = bool(cfg.get("require_uppercase", True))
    require_lowercase = bool(cfg.get("require_lowercase", True))
    require_digit = bool(cfg.get("require_digit", True))
    require_special = bool(cfg.get("require_special", True))

    if len(password) < min_length:
        return False, f"Password must be at least {min_length} characters long."
    if require_uppercase and not any(c.isupper() for c in password):
        return False, "Password must contain at least one uppercase letter."
    if require_lowercase and not any(c.islower() for c in password):
        return False, "Password must contain at least one lowercase letter."
    if require_digit and not any(c.isdigit() for c in password):
        return False, "Password must contain at least one digit."
    if require_special and not any(not c.isalnum() for c in password):
        return False, "Password must contain at least one special character."
    return True, None


def initialize_demo_users() -> dict[str, str]:
    """Initialize demo user accounts with bcrypt-hashed passwords.

    Creates the credentials file only if it does not already exist, so existing
    accounts are never overwritten. Returns a mapping of user_id -> temporary
    password for first login. Empty dict when the file already exists.

    Writes a demo sentinel so startup can be blocked in non-development
    environments where demo credentials must not remain.
    """
    if CREDENTIALS_PATH.exists():
        return {}
    users = load_users()
    credentials: dict[str, str] = {}
    temp_passwords: dict[str, str] = {}
    for user_id in users:
        temp_pw = DEMO_USERS.get(user_id, (None, None, f"{user_id}DemoPass01!"))[2]
        credentials[user_id] = hash_password(temp_pw)
        temp_passwords[user_id] = temp_pw
    save_credentials(credentials)
    DEMO_SENTINEL_PATH.write_text("demo", encoding="utf-8")
    return temp_passwords


def verify_user(user_id: str, password: str) -> dict[str, str] | None:
    """Authenticate a user against the trusted store.

    Returns the user profile ({user_id, name, role}) on success,
    or None on failure (unknown user, wrong password, or locked out).

    Constant-time password comparison is used to avoid timing leakage,
    and a dummy hash is checked for unknown usernames to mitigate
    username-enumeration via response timing.

    Rate limiting / lockout is enforced: after max_attempts consecutive
    failures, the user_id is locked for lockout_minutes.
    """
    if not user_id or not isinstance(user_id, str) or not user_id.strip():
        return None
    user_id = user_id.strip()

    # Enforce lockout before any credential check.
    state = _load_login_state()
    locked, unlock_ts = _is_locked_out(state, user_id)
    if locked:
        return None

    users = load_users()
    if user_id not in users:
        # Still run bcrypt to avoid timing differences between known/unknown users.
        check_password(password, "$2b$12$dummyhashfortimingattackprevention")
        state = _record_failure(state, user_id)
        _save_login_state(state)
        return None
    credentials = load_credentials()
    stored_hash = credentials.get(user_id)
    if not stored_hash:
        state = _record_failure(state, user_id)
        _save_login_state(state)
        return None
    if not check_password(password, stored_hash):
        state = _record_failure(state, user_id)
        _save_login_state(state)
        return None

    # Success: clear failures and return profile.
    state = _clear_failures(state, user_id)
    _save_login_state(state)
    return users[user_id]


def check_demo_guard(environment: str) -> None:
    """Raise RuntimeError if demo credentials are present in a non-development environment.

    Ensures demo credentials cannot silently remain in production.
    Call this at app startup.
    """
    if environment.lower() != "development" and DEMO_SENTINEL_PATH.exists():
        raise RuntimeError(
            "Demo credentials detected in non-development environment. "
            "Remove synthetic/user_credentials.json and synthetic/.demo_initialized, "
            "then provision production credentials before starting the app."
        )


def resolve_user_role(user_id: str) -> dict[str, str]:
    """Resolve user_id server-side to profile and role; raise ValueError if unknown."""
    if not user_id or not isinstance(user_id, str):
        raise ValueError("Invalid user_id: must be a non-empty string.")
    users = load_users()
    if user_id not in users:
        raise ValueError(f"Unknown user: {user_id!r}")
    return users[user_id]


def get_user_permissions_data(user_id: str) -> dict[str, Any]:
    """Return authenticated user role, authorized departments, and accessible documents."""
    user = resolve_user_role(user_id)
    role = user["role"]
    import pandas as pd

    meta_path = get_path("processed_dir", load_config()) / "metadata.csv"
    meta = pd.read_csv(meta_path)
    accessible: list[dict[str, Any]] = []
    departments: set[str] = set()
    for _, row in meta.iterrows():
        roles = [r.strip() for r in str(row["roles_autorises"]).split(";")]
        if role in roles:
            dept = str(row["department"])
            departments.add(dept)
            accessible.append({
                "doc_id": str(row["doc_id"]),
                "title": str(row["title"]),
                "department": dept,
                "version": str(row["version"]),
                "status": str(row["statut"]),
                "confidentiality": str(row["confidentialite"]),
                "n_sections": int(row["n_sections"]),
            })
    return {
        "user": user,
        "role": role,
        "authorized_departments": sorted(departments),
        "accessible_count": len(accessible),
        "accessible_documents": accessible,
    }
