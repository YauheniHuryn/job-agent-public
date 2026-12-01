"""Morning digest rendering."""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from .chance import Calibration
from .config import Profile
from .models import ScoredJob, Track

RECENT_DIGEST_DAYS = 3

_VISA_BADGE = {
    "blocked": "visa blocked",
    "below_threshold": "below Blue Card minimum",
    "unlikely": "sponsorship unlikely",
    "unknown": "sponsorship unconfirmed",
    "likely": "sponsorship plausible",
    "not_applicable": "",
}


@dataclass
class DigestStats:
    """Run counts shown above the job list so thin days are self-explanatory."""

    fetched: int = 0
    new: int = 0
    kept: int = 0
    filtered: int = 0
    scored_today: int = 0
    showing: int = 0
    recent_days: int = RECENT_DIGEST_DAYS
    top_filters: list[tuple[str, int]] = field(default_factory=list)


def select_entries(scored: list[ScoredJob], profile: Profile) -> list[ScoredJob]:
    """The postings the digest will show, in display order.

    Shared by both renderers and by the pipeline, which persists this exact order
    so the numbers in the message resolve back to job_ids.
    """
    ranked = sorted(scored, key=lambda s: s.score, reverse=True)
    return [s for s in ranked if s.score >= profile.digest.min_score_to_show][
        : profile.digest.top_n
    ]


def merge_digest_pool(
    today: list[ScoredJob],
    recent: list[ScoredJob],
) -> list[ScoredJob]:
    """Union by job_id; today's row wins when both exist."""
    by_id: dict[str, ScoredJob] = {}
    for item in recent:
        by_id[item.job.job_id] = item
    for item in today:
        by_id[item.job.job_id] = item
    return list(by_id.values())


def recent_since(days: int = RECENT_DIGEST_DAYS) -> datetime:
    return datetime.now() - timedelta(days=days)


def ordered_job_ids(scored: list[ScoredJob], profile: Profile) -> list[str]:
    return [item.job.job_id for item in _flatten(select_entries(scored, profile))]


def _flatten(shown: list[ScoredJob]) -> list[ScoredJob]:
    """Display order across sections, which is what the numbering follows."""
    return [item for _, group in _group_by_track(shown) for item in group]


def _stats_lines(stats: DigestStats | None, *, html_mode: bool) -> list[str]:
    if stats is None:
        return []
    line = (
        f"Fetched {stats.fetched} · new {stats.new} · kept after filters {stats.kept} · "
        f"scored today {stats.scored_today} · showing {stats.showing} "
        f"(includes last {stats.recent_days} days)"
    )
    lines = [f"<i>{html.escape(line)}</i>" if html_mode else line, ""]
    if stats.top_filters and stats.scored_today <= 5 and stats.filtered > 0:
        bits = ", ".join(f"{reason} ({n})" for reason, n in stats.top_filters)
        extra = f"Top rejects today: {bits}"
        lines.append(f"<i>{html.escape(extra)}</i>" if html_mode else extra)
        lines.append("")
    return lines


def render_telegram(
    scored: list[ScoredJob],
    chance: float,
    calibration: Calibration,
    profile: Profile,
    rolling: float | None = None,
    day: date | None = None,
    stats: DigestStats | None = None,
) -> str:
    """Telegram HTML. Only b, i, a and code are safe across clients."""
    day = day or date.today()
    shown = select_entries(scored, profile)
    if stats is not None:
        stats.showing = len(shown)

    lines = [
        f"<b>Job digest {day.isoformat()}</b>",
        f"Chance today: <b>{chance:.0f}/100</b>"
        + (f"  (7-day avg {rolling:.0f})" if rolling is not None else ""),
        f"<i>odds of at least one human reply if you apply to the best "
        f"{profile.chance.applications_per_day} below</i>",
        "",
    ]
    lines.extend(_stats_lines(stats, html_mode=True))

    if not shown:
        lines.append(
            f"<i>No postings scored at or above {profile.digest.min_score_to_show} "
            f"in the display window.</i>"
        )

    # Numbering runs continuously across sections so that `log-outcome 3` is
    # unambiguous; the headings still group the two tracks visually.
    rank = 0
    for heading, group in _group_by_track(shown):
        if heading:
            lines.append(f"<b>{heading}</b>")
        for item in group:
            rank += 1
            # A blank line makes each posting its own block, so the Telegram
            # splitter can pack whole jobs and never cuts an HTML tag in half.
            lines.append(_render_item(rank, item))
            lines.append("")

    if shown:
        lines.append("<i>Applied to one? <code>jobagent log-outcome 1 --status sent</code></i>")
    lines.append(_render_footer(calibration, profile, len(scored)))
    return "\n".join(lines)


def _group_by_track(shown: list[ScoredJob]) -> list[tuple[str, list[ScoredJob]]]:
    """Split into full-time and student sections, but only when both are present.

    A single-track digest reads better as one flat list, so the headings only
    appear when there is something to separate.
    """
    fulltime = [s for s in shown if s.track is not Track.STUDENT]
    student = [s for s in shown if s.track is Track.STUDENT]
    if not fulltime or not student:
        return [("", shown)]
    return [("Full-time", fulltime), ("Student roles", student)]


def _render_item(rank: int, item: ScoredJob) -> str:
    esc = html.escape
    title = esc(item.job.title[:110])
    company = esc(item.job.company or "unknown employer")
    where = esc(item.job.location or ("remote" if item.job.remote else "location unstated"))

    head = f"<b>{rank}. {item.score:.0f}</b> - {title}"
    if item.job.url:
        head = f'<b>{rank}. {item.score:.0f}</b> - <a href="{esc(item.job.url)}">{title}</a>'

    tags = [company, where]
    if item.track is Track.STUDENT:
        tags.append("student role")
    badge = _VISA_BADGE.get(item.visa.state if item.visa else "", "")
    if badge:
        tags.append(badge)

    parts = [head, f"   {' · '.join(t for t in tags if t)}"]
    if item.rubric and item.rubric.reason:
        parts.append(f"   <i>{esc(item.rubric.reason[:160])}</i>")
    if item.visa and item.visa.state in ("blocked", "below_threshold"):
        parts.append(f"   <i>{esc(item.visa.reason[:160])}</i>")
    return "\n".join(parts)


def _render_footer(calibration: Calibration, profile: Profile, n_scored: int) -> str:
    if calibration.fitted:
        body = (
            f"Calibrated on {calibration.n_resolved} resolved applications "
            f"({calibration.n_positive} with a human response). "
            f"Valid for scores {calibration.score_min:.0f}-{calibration.score_max:.0f}; "
            "outside that range it extrapolates."
        )
    else:
        needed = profile.outcomes.min_resolved_for_calibration - calibration.n_resolved
        body = (
            f"<b>Uncalibrated:</b> this is a fit estimate, not a measured probability. "
            f"{calibration.n_resolved} resolved outcomes logged, {max(needed, 0)} more needed "
            f"before it is fitted to your actual response rate."
        )
    return f"<i>{n_scored} postings in the digest pool. {body}</i>"


def render_markdown(
    scored: list[ScoredJob],
    chance: float,
    calibration: Calibration,
    profile: Profile,
    rolling: float | None = None,
    day: date | None = None,
    stats: DigestStats | None = None,
) -> str:
    """Plain-text rendering for `--dry-run` and local review."""
    day = day or date.today()
    shown = select_entries(scored, profile)
    if stats is not None:
        stats.showing = len(shown)
    lines = [
        f"# Job digest {day.isoformat()}",
        "",
        f"Chance today: {chance:.0f}/100" + (f" (7-day avg {rolling:.0f})" if rolling else ""),
        "",
    ]
    lines.extend(_stats_lines(stats, html_mode=False))
    rank = 0
    for heading, group in _group_by_track(shown):
        if heading:
            lines.append(f"## {heading}")
            lines.append("")
        for item in group:
            rank += 1
            badge = _VISA_BADGE.get(item.visa.state if item.visa else "", "")
            lines.append(
                f"{rank}. [{item.score:5.1f}] {item.job.title} - {item.job.company or '?'} "
                f"({item.job.location or 'n/a'})"
                + (f" [{badge}]" if badge else "")
                + (" [student]" if item.track is Track.STUDENT else "")
            )
            if item.rubric:
                sub = item.rubric
                extra = ""
                if profile.weights.degree and sub.degree is not None:
                    extra = f" degree {sub.degree}"
                lines.append(
                    f"          skills {sub.skills} seniority {sub.seniority} "
                    f"domain {sub.domain} language {sub.language} location {sub.location}"
                    f"{extra}"
                )
                if sub.reason:
                    lines.append(f"          {sub.reason}")
                if sub.hard_blockers():
                    lines.append(f"          blockers: {', '.join(sub.hard_blockers())}")
            if item.visa and item.visa.reason:
                lines.append(f"          visa: {item.visa.reason}")
            if item.job.url:
                lines.append(f"          {item.job.url}")
            lines.append("")
    lines.append(
        _render_footer(calibration, profile, len(scored))
        .replace("<b>", "")
        .replace("</b>", "")
        .replace("<i>", "")
        .replace("</i>", "")
    )
    return "\n".join(lines)
