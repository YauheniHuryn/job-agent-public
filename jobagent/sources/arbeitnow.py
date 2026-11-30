"""Arbeitnow job board feed.

One paginated endpoint returning full HTML descriptions inline, so no per-job
detail call. The feed is not searchable, so filtering happens locally.
"""

from __future__ import annotations

import logging
from datetime import date, datetime

from ..config import Profile
from ..models import Job
from ..normalize import any_keyword_matches, fold, strip_html
from .base import HttpClient

log = logging.getLogger(__name__)

FEED_URL = "https://www.arbeitnow.com/api/job-board-api"
MAX_PAGES = 5


class ArbeitnowSource:
    name = "arbeitnow"

    def __init__(self, client: HttpClient | None = None) -> None:
        self.client = client or HttpClient(delay=0.5)

    def available(self) -> bool:
        return True

    def fetch(self, profile: Profile) -> list[Job]:
        # The curated relevance list only. Splitting the search queries into words
        # would leak terms like "business" out of "Business Intelligence Analyst"
        # and drag in every sales posting on the board.
        keywords = profile.filters.require_keyword_any
        master_keywords = profile.filters.master_keywords

        jobs: list[Job] = []
        for page in range(1, MAX_PAGES + 1):
            payload = self.client.get_json(FEED_URL, params={"page": page})
            if not payload:
                break
            entries = payload.get("data") or []
            if not entries:
                break
            for entry in entries:
                job = self._to_job(entry)
                if job and self._relevant(job, keywords, master_keywords):
                    jobs.append(job)
            if not (payload.get("links") or {}).get("next"):
                break
        log.info("arbeitnow: kept %d postings", len(jobs))
        return jobs

    def _relevant(
        self,
        job: Job,
        keywords: list[str],
        master_keywords: list[str] | None = None,
    ) -> bool:
        """Cheap pre-gate: the feed carries every industry, most of it irrelevant."""
        curated = fold(f"{job.title} {' '.join(job.extra.get('tags') or [])}")
        full_text = fold(f"{curated}\n{job.description}")
        return any_keyword_matches(curated, keywords) or any_keyword_matches(
            full_text, master_keywords or []
        )

    def _to_job(self, entry: dict) -> Job | None:
        slug = entry.get("slug")
        if not slug:
            return None
        created = entry.get("created_at")
        published = None
        if isinstance(created, (int, float)):
            published = datetime.fromtimestamp(created).date()
        elif isinstance(created, str):
            published = _parse_date(created)
        return Job(
            source=self.name,
            source_id=slug,
            title=entry.get("title") or "",
            company=entry.get("company_name"),
            location=entry.get("location"),
            remote=bool(entry.get("remote")),
            url=entry.get("url"),
            description=strip_html(entry.get("description") or ""),
            published=published,
            extra={
                "tags": entry.get("tags") or [],
                "job_types": entry.get("job_types") or [],
            },
        )


def _parse_date(value: str) -> date | None:
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None
