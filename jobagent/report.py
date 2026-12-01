"""Descriptive outcome reporting.

Deliberately useful long before calibration activates. At forty applications you
cannot fit anything, but you can already see that one source answers three times
more often than another, or that applying within two days doubles your response
rate. Those are decisions you can act on this week.
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from contextlib import suppress
from datetime import date

from .config import Profile
from .models import OutcomeStatus

SCORE_BANDS = [(0, 40), (40, 55), (55, 70), (70, 85), (85, 101)]


def _bucket_days(value: int | None) -> str:
    if value is None:
        return "unknown"
    if value <= 2:
        return "0-2 days"
    if value <= 7:
        return "3-7 days"
    if value <= 21:
        return "8-21 days"
    return "22+ days"


def _bucket_score(score: float | None) -> str:
    if score is None:
        return "unscored"
    for low, high in SCORE_BANDS:
        if low <= score < high:
            return f"{low}-{high - 1}"
    return "unscored"


class Breakdown:
    def __init__(self) -> None:
        self.counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    def add(self, key: str, responded: bool) -> None:
        cell = self.counts[key]
        cell[0] += 1
        cell[1] += int(responded)

    def rows(self) -> list[tuple[str, int, int, float | None]]:
        out = []
        for key, (total, responded) in sorted(self.counts.items()):
            rate = (responded / total * 100) if total else None
            out.append((key, total, responded, rate))
        return out


def build(conn: sqlite3.Connection, profile: Profile) -> dict:
    rows = conn.execute(
        """SELECT a.*, s.score, s.subscores, j.source, j.company, j.title
           FROM applications a
           LEFT JOIN scores s ON s.job_id = a.job_id
           LEFT JOIN jobs j ON j.job_id = a.job_id"""
    ).fetchall()

    by_source = Breakdown()
    by_speed = Breakdown()
    by_score = Breakdown()
    by_german = Breakdown()
    by_referral = Breakdown()
    status_counts: dict[str, int] = defaultdict(int)

    cutoff_days = profile.outcomes.maturity_days
    total = len(rows)
    resolved = 0
    responded_total = 0

    for row in rows:
        status = OutcomeStatus(row["status"])
        status_counts[status.value] += 1
        if status is OutcomeStatus.UNKNOWN:
            continue
        applied = date.fromisoformat(row["applied_at"])
        immature = (
            status in (OutcomeStatus.SENT, OutcomeStatus.NO_ANSWER)
            and (date.today() - applied).days < cutoff_days
        )
        if immature:
            continue

        resolved += 1
        responded = status.is_human_response
        responded_total += int(responded)

        by_source.add(row["source"] or "unknown", responded)
        by_speed.add(_bucket_days(row["days_since_posted_at_apply"]), responded)
        by_score.add(_bucket_score(row["score"]), responded)
        by_referral.add("with referral" if row["had_referral"] else "no referral", responded)

        german = "unstated"
        if row["subscores"]:
            with suppress(json.JSONDecodeError):
                german = (json.loads(row["subscores"]) or {}).get(
                    "german_level_required"
                ) or "unstated"
        by_german.add(str(german), responded)

    return {
        "total": total,
        "resolved": resolved,
        "responded": responded_total,
        "response_rate": (responded_total / resolved * 100) if resolved else None,
        "status_counts": dict(status_counts),
        "breakdowns": {
            "By source": by_source,
            "By how fast you applied": by_speed,
            "By score band": by_score,
            "By German level demanded": by_german,
            "By referral": by_referral,
        },
    }


def render(data: dict, profile: Profile) -> str:
    lines = ["# Application outcomes", ""]
    if not data["total"]:
        return (
            "# Application outcomes\n\n"
            "No applications logged yet. Record one with:\n"
            "  jobagent log-outcome <job_id> --status sent --days-since-posted 2\n\n"
            "Then update it as things develop:\n"
            "  jobagent log-outcome <job_id> --status human_reject\n"
        )

    rate = data["response_rate"]
    lines += [
        f"Logged: {data['total']}   Resolved: {data['resolved']}   "
        f"Human responses: {data['responded']}"
        + (f"   Response rate: {rate:.0f}%" if rate is not None else ""),
        "",
        "Status counts: " + ", ".join(f"{k}={v}" for k, v in sorted(data["status_counts"].items())),
        "",
    ]

    immature = data["total"] - data["resolved"] - data["status_counts"].get("unknown", 0)
    if immature > 0:
        lines += [
            f"{immature} application(s) are younger than {profile.outcomes.maturity_days} days "
            "with no reply yet, so they are excluded as unresolved rather than counted "
            "as rejections.",
            "",
        ]

    for title, breakdown in data["breakdowns"].items():
        rows = breakdown.rows()
        if not rows:
            continue
        lines.append(f"## {title}")
        lines.append(f"{'group':<26}{'n':>5}{'responses':>11}{'rate':>8}")
        for key, total, responded, key_rate in rows:
            rate_text = f"{key_rate:.0f}%" if key_rate is not None else "-"
            lines.append(f"{key:<26}{total:>5}{responded:>11}{rate_text:>8}")
        lines.append("")

    need = profile.outcomes.min_resolved_for_calibration - data["resolved"]
    if need > 0:
        lines.append(
            f"Calibration needs {need} more resolved outcome(s). Until then the daily "
            "chance uses the assumed base response rate from profile.toml."
        )
    else:
        lines.append(
            "Enough resolved outcomes to calibrate; the daily chance is fitted to this data."
        )
    return "\n".join(lines)
