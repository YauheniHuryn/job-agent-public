"""Public career-page feeds for companies the profile already names.

Personio, Greenhouse, and Lever each publish every open job for one employer.
They do not search by city or keyword. Bundesagentur and Arbeitnow still do that.
A missing or renamed slug is skipped. One dead feed does not drop the others.
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from datetime import date, datetime

from ..config import PROFILE_PATH, CompanyBoards, Profile, load_profile
from ..models import Job
from ..normalize import strip_html
from .base import HttpClient

log = logging.getLogger(__name__)

_SLUG = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")

PERSONIO_URL = "https://{slug}.jobs.personio.de/xml"
GREENHOUSE_URL = "https://boards-api.greenhouse.io/v1/boards/{slug}/jobs"
LEVER_EU_URL = "https://api.eu.lever.co/v0/postings/{slug}"
LEVER_URL = "https://api.lever.co/v0/postings/{slug}"


class CompanyBoardsSource:
    name = "company_boards"

    def __init__(self, client: HttpClient | None = None) -> None:
        self.client = client or HttpClient(delay=0.35)

    def available(self) -> bool:
        return True

    def fetch(self, profile: Profile) -> list[Job]:
        boards = _boards_for(profile)
        jobs: list[Job] = []
        for slug in _slugs(boards.personio):
            jobs.extend(self._personio(slug))
        for slug in _slugs(boards.greenhouse):
            jobs.extend(self._greenhouse(slug))
        for slug in _slugs(boards.lever):
            jobs.extend(self._lever(slug))
        log.info("company_boards: kept %d postings", len(jobs))
        return jobs

    def _personio(self, slug: str) -> list[Job]:
        body = self.client.get_text(PERSONIO_URL.format(slug=slug), params={"language": "en"})
        if not body:
            log.info("personio: no feed for %s", slug)
            return []
        try:
            return parse_personio(body, slug)
        except ET.ParseError:
            log.warning("personio: %s returned XML that could not be parsed", slug)
            return []

    def _greenhouse(self, slug: str) -> list[Job]:
        payload = self.client.get_json(GREENHOUSE_URL.format(slug=slug), params={"content": "true"})
        if not isinstance(payload, dict):
            log.info("greenhouse: no feed for %s", slug)
            return []
        return parse_greenhouse(payload, slug)

    def _lever(self, slug: str) -> list[Job]:
        params = {"mode": "json"}
        payload = self.client.get_json(LEVER_EU_URL.format(slug=slug), params=params)
        if not payload:
            payload = self.client.get_json(LEVER_URL.format(slug=slug), params=params)
        if not isinstance(payload, list):
            log.info("lever: no feed for %s", slug)
            return []
        return parse_lever(payload, slug)


def _boards_for(profile: Profile) -> CompanyBoards:
    """Use this profile's slugs, or the morning profile.toml list when it has none.

    Streamlit overlays start from the example profile, so an empty board list
    there still follows the employers named for the CLI and cloud digest.
    """
    boards = profile.search.boards
    if boards.personio or boards.greenhouse or boards.lever or not PROFILE_PATH.exists():
        return boards
    return load_profile().search.boards


def _slugs(values: list[str]) -> list[str]:
    chosen: list[str] = []
    seen: set[str] = set()
    for value in values:
        slug = value.strip().lower()
        if not slug or slug in seen:
            continue
        if not _SLUG.fullmatch(slug):
            log.warning("company board slug rejected: %s", value)
            continue
        seen.add(slug)
        chosen.append(slug)
    return chosen


def parse_personio(body: str, slug: str) -> list[Job]:
    root = ET.fromstring(body)
    jobs: list[Job] = []
    for position in root.findall(".//position"):
        ident = (position.findtext("id") or "").strip()
        title = (position.findtext("name") or "").strip()
        if not ident or not title:
            continue
        offices = [
            (node.text or "").strip()
            for node in position.findall("office")
            if (node.text or "").strip()
        ]
        sections: list[str] = []
        for block in position.findall(".//jobDescription"):
            heading = (block.findtext("name") or "").strip()
            text = strip_html(block.findtext("value") or "")
            if not text:
                continue
            sections.append(f"{heading}\n{text}" if heading else text)
        jobs.append(
            Job(
                source="personio",
                source_id=f"{slug}:{ident}",
                title=title,
                company=slug,
                location=", ".join(offices) or None,
                url=f"https://{slug}.jobs.personio.de/job/{ident}",
                description="\n\n".join(sections),
                published=_parse_date(position.findtext("createdAt") or ""),
            )
        )
    return jobs


def parse_greenhouse(payload: dict, slug: str) -> list[Job]:
    jobs: list[Job] = []
    for entry in payload.get("jobs") or []:
        if not isinstance(entry, dict):
            continue
        ident = entry.get("id")
        title = (entry.get("title") or "").strip()
        if ident is None or not title:
            continue
        location = entry.get("location") or {}
        place = location.get("name") if isinstance(location, dict) else None
        jobs.append(
            Job(
                source="greenhouse",
                source_id=f"{slug}:{ident}",
                title=title,
                company=slug,
                location=(place or "").strip() or None,
                url=entry.get("absolute_url"),
                description=strip_html(entry.get("content") or ""),
                published=_parse_date(str(entry.get("updated_at") or "")),
            )
        )
    return jobs


def parse_lever(entries: list, slug: str) -> list[Job]:
    jobs: list[Job] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        ident = (entry.get("id") or "").strip()
        title = (entry.get("text") or "").strip()
        if not ident or not title:
            continue
        categories = entry.get("categories") or {}
        place = categories.get("location") if isinstance(categories, dict) else None
        description = entry.get("descriptionPlain") or strip_html(entry.get("description") or "")
        jobs.append(
            Job(
                source="lever",
                source_id=f"{slug}:{ident}",
                title=title,
                company=slug,
                location=(place or "").strip() or None,
                url=entry.get("hostedUrl"),
                description=str(description).strip(),
                published=_parse_millis(entry.get("createdAt")),
            )
        )
    return jobs


def _parse_date(value: str) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def _parse_millis(value: object) -> date | None:
    if not isinstance(value, (int, float)):
        return None
    try:
        return datetime.fromtimestamp(value / 1000).date()
    except (OverflowError, OSError, ValueError):
        return None
