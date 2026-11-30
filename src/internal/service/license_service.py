"""File-backed license store behind the license API.

The license lives as a plain file in AGENTIC_SEARCH_DATA_DIR alongside
enterprise settings, with a small JSON sidecar recording its source.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from datetime import timezone
from pathlib import Path

from src.internal.schema.license_schema import LicenseSource


# ---------------------------------------------------------------------------
# File-backed license store
# ---------------------------------------------------------------------------


def _license_dir() -> Path:
    path = Path(
        os.environ.get(
            "AGENTIC_SEARCH_DATA_DIR",
            Path.home() / ".local/share/agentic_search",
        )
    )
    path.mkdir(parents=True, exist_ok=True)
    return path


def _license_dat_path() -> Path:
    return _license_dir() / "license.dat"


def _license_meta_path() -> Path:
    return _license_dir() / "license_meta.json"


def _save_license(license_data: str, source: LicenseSource) -> None:
    _license_dat_path().write_text(license_data)
    meta = {"source": source.value, "stored_at": datetime.now(timezone.utc).isoformat()}
    _license_meta_path().write_text(json.dumps(meta))


def _load_license_data() -> str | None:
    path = _license_dat_path()
    return path.read_text().strip() if path.exists() else None


def _load_license_source() -> LicenseSource | None:
    path = _license_meta_path()
    if not path.exists():
        return None
    try:
        return LicenseSource(json.loads(path.read_text()).get("source"))
    except (ValueError, KeyError):
        return None


def _delete_license_files() -> bool:
    dat = _license_dat_path()
    meta = _license_meta_path()
    deleted = dat.exists()
    dat.unlink(missing_ok=True)
    meta.unlink(missing_ok=True)
    return deleted
