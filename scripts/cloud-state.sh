#!/usr/bin/env bash
# Encrypt and sync the local SQLite DB to the `state` git branch so GitHub
# Actions can resume where the laptop left off, and vice versa.
#
#   ./scripts/cloud-state.sh restore   # pull origin/state into data/jobs.db
#   ./scripts/cloud-state.sh push      # encrypt local DB and force-push state
#
# The branch holds only *.gpg files. The passphrase lives in STATE_PASSPHRASE
# (GitHub Actions secret / .env), never in the repo.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

load_passphrase() {
    if [[ -z "${STATE_PASSPHRASE:-}" && -f .env ]]; then
        STATE_PASSPHRASE="$(grep -E '^STATE_PASSPHRASE=' .env | head -1 | cut -d= -f2- || true)"
    fi
    if [[ -z "${STATE_PASSPHRASE:-}" ]]; then
        echo "error: STATE_PASSPHRASE is not set (environment or .env)" >&2
        exit 1
    fi
    export STATE_PASSPHRASE
}

gpg_sym() {
    # stdin is the passphrase; remaining args go to gpg.
    gpg --batch --yes --passphrase-fd 0 --pinentry-mode loopback "$@"
}

encrypt() {
    load_passphrase
    if [[ ! -f data/jobs.db ]]; then
        echo "error: no data/jobs.db to encrypt" >&2
        exit 1
    fi
    mkdir -p data profile
    gpg_sym --symmetric --cipher-algo AES256 --output data/jobs.db.gpg data/jobs.db <<<"$STATE_PASSPHRASE"
    if [[ -f profile/cv_en.txt ]]; then
        gpg_sym --symmetric --cipher-algo AES256 --output profile/cv_en.txt.gpg profile/cv_en.txt <<<"$STATE_PASSPHRASE"
    fi
}

decrypt() {
    load_passphrase
    if [[ ! -f data/jobs.db.gpg ]]; then
        return 1
    fi
    mkdir -p data profile
    gpg_sym --decrypt --output data/jobs.db data/jobs.db.gpg <<<"$STATE_PASSPHRASE"
    if [[ -f profile/cv_en.txt.gpg ]]; then
        gpg_sym --decrypt --output profile/cv_en.txt profile/cv_en.txt.gpg <<<"$STATE_PASSPHRASE"
    fi
}

cmd_restore() {
    mkdir -p data profile
    if ! git fetch origin state --depth=1 2>/dev/null; then
        echo "No state branch yet; starting with an empty database."
        return 0
    fi
    if ! git cat-file -e origin/state:data/jobs.db.gpg 2>/dev/null; then
        echo "state branch has no database yet; starting empty."
        return 0
    fi
    git show origin/state:data/jobs.db.gpg > data/jobs.db.gpg
    if git cat-file -e origin/state:profile/cv_en.txt.gpg 2>/dev/null; then
        git show origin/state:profile/cv_en.txt.gpg > profile/cv_en.txt.gpg
    fi
    decrypt
    echo "Restored data/jobs.db from origin/state"
}

cmd_push() {
    encrypt
    work="$(mktemp -d)"
    cleanup() {
        git worktree remove --force "$work" 2>/dev/null || true
        rm -rf "$work"
    }
    trap cleanup EXIT

    if git fetch origin state --depth=1 2>/dev/null; then
        git worktree add --detach "$work" origin/state
    else
        git worktree add --detach "$work" HEAD
        git -C "$work" checkout --orphan state
        git -C "$work" rm -rf --ignore-unmatch . >/dev/null 2>&1 || true
    fi

    mkdir -p "$work/data" "$work/profile"
    cp data/jobs.db.gpg "$work/data/"
    if [[ -f profile/cv_en.txt.gpg ]]; then
        cp profile/cv_en.txt.gpg "$work/profile/"
    fi
    printf '*.gpg binary\n' > "$work/.gitattributes"

    git -C "$work" add -f data/jobs.db.gpg .gitattributes
    if [[ -f "$work/profile/cv_en.txt.gpg" ]]; then
        git -C "$work" add -f profile/cv_en.txt.gpg
    fi
    if git -C "$work" diff --cached --quiet; then
        echo "State unchanged; nothing to push."
        return 0
    fi
    git -C "$work" \
        -c user.email="41898282+github-actions[bot]@users.noreply.github.com" \
        -c user.name="job-agent" \
        commit -m "state $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    git -C "$work" push -f origin HEAD:state
    echo "Pushed encrypted state to origin/state"
}

case "${1:-}" in
    restore) cmd_restore ;;
    push)    cmd_push ;;
    *)
        echo "usage: $0 restore|push" >&2
        exit 2
        ;;
esac
