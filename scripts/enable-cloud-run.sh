#!/usr/bin/env bash
# Move the 08:00 run off this laptop onto GitHub Actions, which fires whether
# the machine is open, asleep, or powered off.
#
# Prerequisites: `gh` authenticated against the origin repo, .env filled in,
# profile/cv_de.txt present (or a CV PDF that has already been extracted).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

if ! command -v gh >/dev/null 2>&1; then
    echo "error: GitHub CLI is not installed. https://cli.github.com/" >&2
    echo "  Debian/Ubuntu: sudo apt install gh && gh auth login" >&2
    exit 1
fi
if ! gh auth status >/dev/null 2>&1; then
    echo "error: GitHub CLI is not logged in. Run: gh auth login" >&2
    exit 1
fi
if [[ ! -f .env ]]; then
    echo "error: .env is missing. Copy .env.example and fill in the keys first." >&2
    exit 1
fi
if [[ ! -f profile/cv_de.txt ]]; then
    echo "error: profile/cv_de.txt is missing. Run the pipeline once locally so the CV is extracted." >&2
    exit 1
fi
if [[ ! -f data/jobs.db ]]; then
    echo "error: data/jobs.db is missing. Run the pipeline once locally before seeding cloud state." >&2
    exit 1
fi

env_value() {
    grep -E "^${1}=" .env | head -1 | cut -d= -f2-
}

set_secret() {
    local key="$1"
    local val
    val="$(env_value "$key")"
    if [[ -z "$val" ]]; then
        echo "error: $key is empty in .env" >&2
        exit 1
    fi
    printf '%s' "$val" | gh secret set "$key"
    echo "  set secret $key"
}

if ! grep -q '^STATE_PASSPHRASE=' .env; then
    pass="$(openssl rand -base64 32 | tr -d '\n')"
    printf '\nSTATE_PASSPHRASE=%s\n' "$pass" >> .env
    echo "Generated STATE_PASSPHRASE and appended it to .env (gitignored)."
fi

echo "Writing GitHub Actions secrets..."
set_secret OPENAI_API_KEY
set_secret TELEGRAM_BOT_TOKEN
set_secret TELEGRAM_CHAT_ID
set_secret STATE_PASSPHRASE
gh secret set JOBAGENT_CV_TEXT < profile/cv_de.txt
echo "  set secret JOBAGENT_CV_TEXT"
if [[ -f profile/profile.toml ]]; then
    chmod +x scripts/sync-profile-secret.sh
    ./scripts/sync-profile-secret.sh
fi

if [[ -n "$(env_value OPENAI_MODEL)" ]]; then
    set_secret OPENAI_MODEL
fi
if [[ -n "$(env_value ADZUNA_APP_ID)" && -n "$(env_value ADZUNA_APP_KEY)" ]]; then
    set_secret ADZUNA_APP_ID
    set_secret ADZUNA_APP_KEY
fi

echo "Seeding origin/state with the current database..."
chmod +x scripts/cloud-state.sh
./scripts/cloud-state.sh push

if systemctl --user disable --now job-agent.timer >/dev/null 2>&1; then
    echo "Disabled the local systemd timer so the digest is not sent twice."
else
    echo "No local timer was enabled (that is fine)."
fi

cat <<EOF

Cloud run is configured. One more step: the workflow only exists on GitHub
after you commit and push this repo, including .github/workflows/daily.yml.

  git add .github scripts jobagent requirements.txt
  git commit -m "Run the morning digest on GitHub Actions"
  git push

Never commit profile/profile.toml (it is gitignored). Cloud uses the
PROFILE_TOML Actions secret from ./scripts/sync-profile-secret.sh instead.

Then: GitHub → Actions → Daily digest → Run workflow, to verify a Telegram
message arrives while this laptop can stay off.

Run cloud digest only on a private repo or private fork — the state branch
holds encrypted personal CV/DB blobs.

To log an application against a cloud digest, pull state first:

  ./scripts/cloud-state.sh restore
  jobagent log-outcome 3 --status sent
  ./scripts/cloud-state.sh push
EOF
