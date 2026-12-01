"""Adzuna Germany. Optional: skipped unless ADZUNA_APP_ID and ADZUNA_APP_KEY are set.

Descriptions come back truncated, which is worth knowing: the rubric sees less
context for these than for the other sources.
"""

from __future__ import annotations

import logging
from datetime import date

from ..config import Profile, load_secrets
from ..models import Job
from ..normalize import strip_html
from .base import HttpClient

log = logging.getLogger(__name__)

SEARCH_URL = "https://api.adzuna.com/v1/api/jobs/de/search/{page}"


class AdzunaSource:
    name = "adzuna"

    def __init__(self, client: HttpClient | None = None) -> None:
        self.client = client or HttpClient(delay=0.5)
        self.secrets = load_secrets()

    def available(self) -> bool:
        return self.secrets.has_adzuna

    def fetch(self, profile: Profile) -> list[Job]:
        if not self.available():
            log.info("adzuna: no credentials, skipping")
            return []
        queries = []
        if profile.tracks.fulltime_enabled:
            queries += profile.search.fulltime_queries
        if profile.tracks.student_enabled:
            queries += profile.search.student_queries
        queries += [
            word.strip() for word in profile.filters.master_keywords[:5] if word and word.strip()
        ]
        queries = list(dict.fromkeys(queries))
        places = [city.strip() for city in profile.search.locations if city and city.strip()]
        if not places:
            places = ["Berlin"]

        seen: dict[str, Job] = {}
        for query in queries:
            for where in places:
                params = {
                    "app_id": self.secrets.adzuna_app_id,
                    "app_key": self.secrets.adzuna_app_key,
                    "what": query,
                    "where": where,
                    "distance": profile.search.radius_km,
                    "results_per_page": 50,
                    "max_days_old": profile.search.published_within_days,
                    "content-type": "application/json",
                }
                payload = self.client.get_json(SEARCH_URL.format(page=1), params=params)
                if not payload:
                    continue
                for entry in payload.get("results", []) or []:
                    job = self._to_job(entry)
                    if job:
                        seen.setdefault(job.source_id, job)
        log.info("adzuna: kept %d postings", len(seen))
        return list(seen.values())

    def _to_job(self, entry: dict) -> Job | None:
        ident = entry.get("id")
        if not ident:
            return None
        location = (entry.get("location") or {}).get("display_name")
        salary_min = entry.get("salary_min")
        salary_max = entry.get("salary_max")
        return Job(
            source=self.name,
            source_id=str(ident),
            title=entry.get("title") or "",
            company=(entry.get("company") or {}).get("display_name"),
            location=location,
            url=entry.get("redirect_url"),
            description=strip_html(entry.get("description") or ""),
            published=_parse_date(entry.get("created")),
            extra={
                "salary_min": salary_min,
                "salary_max": salary_max,
                "salary_is_predicted": entry.get("salary_is_predicted"),
                "category": (entry.get("category") or {}).get("label"),
                "description_truncated": True,
            },
        )


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None
