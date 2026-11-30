"""Push local profile.toml into the GitHub Actions PROFILE_TOML secret."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .config import ROOT

PROFILE_PATH = ROOT / "profile" / "profile.toml"
SECRET_NAME = "PROFILE_TOML"


def sync_profile_toml(
    path: Path | None = None,
    *,
    gh_bin: str | None = None,
) -> str:
    """Upload ``profile.toml`` to the PROFILE_TOML Actions secret.

    Returns a short human-readable status line. Raises RuntimeError on failure.
    """
    profile = path or PROFILE_PATH
    if not profile.is_file():
        raise RuntimeError(f"missing profile file: {profile}")
    binary = gh_bin or shutil.which("gh")
    if not binary:
        raise RuntimeError("gh not found on PATH; install GitHub CLI and run gh auth login")
    try:
        subprocess.run(
            [binary, "secret", "set", SECRET_NAME],
            input=profile.read_bytes(),
            check=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(detail or f"gh secret set {SECRET_NAME} failed") from exc
    return (
        f"Updated GitHub secret {SECRET_NAME} from {profile}. "
        "git push does not update this secret."
    )
