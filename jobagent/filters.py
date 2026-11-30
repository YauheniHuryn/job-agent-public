"""Hard filters: no LLM, no tokens.

Rejections are recorded as a `filter_reason` on the row rather than dropped, so
`jobagent audit` can show what was thrown away. False negatives are the real
failure mode of keyword filtering, and silent ones are unfixable.
"""

from __future__ import annotations

import logging

from .config import Profile
from .models import Job, Track
from .normalize import any_keyword_matches, fold, keyword_matches

log = logging.getLogger(__name__)


def filter_reason(job: Job, track: Track, profile: Profile) -> str | None:
    """None means the posting survives. Otherwise a short, auditable reason."""
    filters = profile.filters
    title = job.title
    folded_title = fold(title)

    if not title.strip():
        return "no_title"

    if len(job.description) < filters.min_description_chars:
        return f"description_too_short:{len(job.description)}"

    for banned in filters.company_blocklist:
        if banned and fold(banned) in fold(job.company or ""):
            return f"company_blocked:{banned}"

    # Seniority exclusions apply only to the full-time track: "Werkstudent im
    # Bereich Management" is not a management role.
    if track is Track.FULLTIME:
        for token in filters.title_exclude:
            if keyword_matches(folded_title, token):
                return f"title_excluded:{token.strip()}"

    if not _track_enabled(track, profile):
        return f"track_disabled:{track.value}"

    if not location_ok(job, profile):
        return f"location_out_of_scope:{job.location or job.region or 'unknown'}"

    haystack = fold(f"{title}\n{job.description[:6000]}")
    profile_match = any_keyword_matches(haystack, filters.require_keyword_any)
    master_match = any_keyword_matches(haystack, filters.master_keywords)
    if not profile_match and not master_match:
        return "no_relevant_keyword"

    return None


def _track_enabled(track: Track, profile: Profile) -> bool:
    if track is Track.STUDENT:
        return profile.tracks.student_enabled
    return profile.tracks.fulltime_enabled


def location_ok(job: Job, profile: Profile) -> bool:
    if job.remote and profile.search.include_remote:
        return True
    if profile.search.include_germany_wide:
        return True
    target = {fold(c) for c in profile.search.locations}
    where = fold(f"{job.location or ''} {job.region or ''}")
    return any(city in where for city in target)


_location_ok = location_ok


def apply_filters(
    jobs: list[tuple[Job, Track]], profile: Profile
) -> tuple[list[tuple[Job, Track]], dict[str, str]]:
    """Returns (survivors, {job_id: reason})."""
    survivors: list[tuple[Job, Track]] = []
    rejected: dict[str, str] = {}
    for job, track in jobs:
        reason = filter_reason(job, track, profile)
        if reason:
            rejected[job.job_id] = reason
        else:
            survivors.append((job, track))
    log.info("Filters: %d kept, %d rejected", len(survivors), len(rejected))
    return survivors, rejected
