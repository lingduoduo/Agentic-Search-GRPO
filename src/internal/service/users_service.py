"""Password hashing for the users API (stdlib PBKDF2 only)."""

from __future__ import annotations

import hashlib
import hmac
import secrets

_PASSWORD_ITERATIONS = 600_000


# ---------------------------------------------------------------------------
# Password helpers (stdlib only)
# ---------------------------------------------------------------------------


def _hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _PASSWORD_ITERATIONS)
    return f"pbkdf2_sha256${_PASSWORD_ITERATIONS}${salt.hex()}${dk.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    if not isinstance(stored_hash, str):
        return False
    try:
        if "$" not in stored_hash:
            # Legacy fixed-salt hashes are upgraded after successful login.
            expected = bytes.fromhex(stored_hash)
            salt, iterations = b"agentic-search", 100_000
        else:
            algorithm, count, encoded_salt, encoded_hash = stored_hash.split("$")
            if algorithm != "pbkdf2_sha256" or count != str(_PASSWORD_ITERATIONS):
                return False
            salt, expected = bytes.fromhex(encoded_salt), bytes.fromhex(encoded_hash)
            if len(salt) != 16:
                return False
            iterations = _PASSWORD_ITERATIONS
        if len(expected) != 32:
            return False
    except ValueError:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return hmac.compare_digest(actual, expected)
