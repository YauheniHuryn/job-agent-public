#!/usr/bin/env bash
# Install a systemd *user* timer that runs the agent every morning at 08:00.
#
# This cannot fire while the laptop is powered off. Persistent=true only
# catches up after the next boot. For a digest at 08:00 regardless of whether
# this machine is on, use GitHub Actions instead:
#   ./scripts/enable-cloud-run.sh
#
# Persistent=true is the reason for using a timer rather than cron: if the
# machine was asleep or off at 08:00, the run fires once shortly after boot
# instead of being silently skipped.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$REPO/.venv/bin/python"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
RUN_AT="${RUN_AT:-08:00}"

if [[ ! -x "$PYTHON" ]]; then
  echo "error: no virtualenv python at $PYTHON" >&2
  exit 1
fi

mkdir -p "$UNIT_DIR"

cat > "$UNIT_DIR/job-agent.service" <<EOF
[Unit]
Description=Daily German job search agent
After=network-online.target
Wants=network-online.target
# A catch-up run after boot can start before the network is up. Allow a few
# retries rather than delivering an empty digest.
StartLimitIntervalSec=2h
StartLimitBurst=5

[Service]
Type=oneshot
WorkingDirectory=$REPO
ExecStart=$PYTHON -m jobagent.cli run
# The agent exits non-zero only when every source was unreachable; a partial
# failure still produces a digest and counts as success.
Restart=on-failure
RestartSec=180
StandardOutput=journal
StandardError=journal
EOF

cat > "$UNIT_DIR/job-agent.timer" <<EOF
[Unit]
Description=Run the job search agent every morning

[Timer]
OnCalendar=*-*-* $RUN_AT:00
# Catch up after the machine was off at the scheduled time.
Persistent=true
# Avoid hammering the APIs at exactly the same second every day.
RandomizedDelaySec=300
Unit=job-agent.service

[Install]
WantedBy=timers.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now job-agent.timer

echo "Installed. Timer status:"
systemctl --user list-timers job-agent.timer --no-pager || true

cat <<EOF

Next steps
  Run once now:      systemctl --user start job-agent.service
  Follow the log:     journalctl --user -u job-agent.service -f
  Change the time:    RUN_AT=08:30 $0
  Remove:             systemctl --user disable --now job-agent.timer

If this machine is a laptop that you log out of, enable lingering so the timer
runs without an active session:
  sudo loginctl enable-linger $USER

The timer still cannot run while the laptop is powered off. For that:
  ./scripts/enable-cloud-run.sh
EOF
