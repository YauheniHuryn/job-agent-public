#!/usr/bin/env bash
# Push local profile/profile.toml to the GitHub Actions PROFILE_TOML secret.
# git push does not update this secret — run this after every profile.toml edit
# that should affect the morning cloud digest.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

if [[ ! -f profile/profile.toml ]]; then
    echo "error: profile/profile.toml not found" >&2
    exit 1
fi

PYTHON="${REPO}/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    PYTHON=python3
fi
exec "$PYTHON" -c "
from jobagent.cloud_profile import sync_profile_toml
print(sync_profile_toml())
"
