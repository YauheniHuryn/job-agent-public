"""Bundesagentur fuer Arbeit Jobsuche API.

Two-stage by necessity: `/pc/v6/jobs` returns no description, only enough to
identify a posting, so the body comes from `/pc/v4/jobdetails/{base64(refnr)}`.
Details are cached in the DB forever, since a refnr's body never changes.

Auth is the published client id `jobboerse-jobsuche` sent as X-API-Key.
Spec: https://jobsuche.api.bund.dev/openapi.yaml
"""

from __future__ import annotations

import base64
import logging
from datetime import date

from ..config import Profile
from ..models import Job
from ..normalize import strip_html
from .base import HttpClient

log = logging.getLogger(__name__)

BASE = "https://rest.arbeitsagentur.de/jobboerse/jobsuche-service"
SEARCH_URL = f"{BASE}/pc/v6/jobs"
DETAIL_URL = f"{BASE}/pc/v4/jobdetails/{{code}}"
API_KEY = "jobboerse-jobsuche"
PORTAL_URL = "https://www.arbeitsagentur.de/jobsuche/jobdetail/{refnr}"

# v6 returns results under 'ergebnisliste'; older revisions used
# 'stellenangebote'. Accept both so a rename degrades to a warning, not to a
# silent zero across every query.
RESULT_KEYS = ("ergebnisliste", "stellenangebote")


def encode_refnr(refnr: str) -> str:
    return base64.b64encode(refnr.encode("utf-8")).decode("ascii")


class BundesagenturSource:
    name = "bundesagentur"

    def __init__(self, client: HttpClient | None = None, detail_cache=None) -> None:
        # Slightly slower than the default: this source drives the most requests.
        self.client = client or HttpClient(delay=0.4)
        self.client.session.headers["X-API-Key"] = API_KEY
        # Callable(refnr) -> str | None, wired to the DB by the pipeline.
        self.detail_cache = detail_cache

    def available(self) -> bool:
        return True

    def fetch(self, profile: Profile) -> list[Job]:
        queries: list[tuple[str, str]] = []
        if profile.tracks.fulltime_enabled:
            queries += [(q, "fulltime") for q in profile.search.fulltime_queries]
        if profile.tracks.student_enabled:
            queries += [(q, "student") for q in profile.search.student_queries]
        master = [
            word.strip() for word in profile.filters.master_keywords[:5] if word and word.strip()
        ]
        if profile.tracks.fulltime_enabled:
            queries += [(word, "fulltime") for word in master]
        if profile.tracks.student_enabled:
            queries += [(word, "student") for word in master]
        deduped: list[tuple[str, str]] = []
        seen_queries: set[str] = set()
        for query, track in queries:
            key = query.strip().casefold()
            if not key or key in seen_queries:
                continue
            seen_queries.add(key)
            deduped.append((query.strip(), track))
        queries = deduped

        seen: dict[str, Job] = {}
        for query, _track in queries:
            for where in profile.search.locations:
                for stub in self._search(query, where, profile):
                    refnr = _refnr(stub)
                    if refnr not in seen:
                        seen[refnr] = self._to_job(stub)
        jobs = list(seen.values())
        self._attach_descriptions(jobs)
        return jobs

    def _search(self, query: str, where: str, profile: Profile) -> list[dict]:
        params = {
            "was": query,
            "wo": where,
            "umkreis": profile.search.radius_km,
            "size": min(profile.search.max_per_query, 100),
            "page": 1,
            "veroeffentlichtseit": min(profile.search.published_within_days, 100),
            # Staffing agencies repost the same roles endlessly and rarely sponsor.
            "zeitarbeit": "false",
        }
        payload = self.client.get_json(SEARCH_URL, params=params)
        if payload is None:
            log.warning(
                "bundesagentur: %-38s %-8s -> NO RESPONSE (request failed or non-JSON)",
                query,
                where,
            )
            return []

        entries = None
        for key in RESULT_KEYS:
            if isinstance(payload.get(key), list):
                entries = payload[key]
                break
        if entries is None:
            # On a genuine no-match the API omits the list rather than sending
            # an empty one, so only treat a missing list as a schema change when
            # it claims to have found something.
            if payload.get("maxErgebnisse"):
                log.warning(
                    "bundesagentur: %-38s %-8s -> 200 OK claiming %s results but none of "
                    "%s present; keys were: %s. Run scripts/probe_bundesagentur.py",
                    query,
                    where,
                    payload["maxErgebnisse"],
                    list(RESULT_KEYS),
                    sorted(payload.keys())[:8],
                )
            else:
                log.info("bundesagentur: %-38s %-8s -> 0 hits", query, where)
            return []

        out = [entry for entry in entries if _refnr(entry) and is_in_germany(entry)]
        total = payload.get("maxErgebnisse")
        dropped = len(entries) - len(out)
        log.info(
            "bundesagentur: %-38s %-8s -> %d hits%s%s",
            query,
            where,
            len(out),
            f" (of {total} total)" if total else "",
            f", {dropped} outside Germany" if dropped else "",
        )
        return out

    def _to_job(self, entry: dict) -> Job:
        refnr = _refnr(entry)
        adresse = _first_address(entry)
        location = ", ".join(str(p) for p in [adresse.get("ort"), adresse.get("plz")] if p)
        published = entry.get("datumErsteVeroeffentlichung") or (
            entry.get("veroeffentlichungszeitraum") or {}
        ).get("von")
        return Job(
            source=self.name,
            source_id=refnr,
            title=entry.get("stellenangebotsTitel")
            or entry.get("titel")
            or entry.get("hauptberuf")
            or "",
            company=entry.get("firma") or entry.get("arbeitgeber"),
            location=location or None,
            region=adresse.get("region"),
            url=entry.get("externeURL")
            or entry.get("externeUrl")
            or PORTAL_URL.format(refnr=refnr),
            published=_parse_date(published),
            extra={"beruf": entry.get("hauptberuf") or entry.get("beruf"), **_extras(entry)},
        )

    def _attach_descriptions(self, jobs: list[Job]) -> None:
        for job in jobs:
            cached = self.detail_cache(job.source_id) if self.detail_cache else None
            if cached:
                job.description = cached
                continue
            detail = self.client.get_json(DETAIL_URL.format(code=encode_refnr(job.source_id)))
            if not detail:
                continue
            body = (
                detail.get("stellenangebotsBeschreibung") or detail.get("stellenbeschreibung") or ""
            )
            employer_blurb = detail.get("arbeitgeberdarstellung") or ""
            job.description = strip_html(f"{body}\n\n{employer_blurb}")
            job.title = detail.get("stellenangebotsTitel") or detail.get("titel") or job.title
            # Fields the visa gate and filters depend on. Only the detail call
            # exposes the staffing-agency flag.
            job.extra.update(_extras(detail))
            if not job.location:
                job.location = _first_address(detail).get("ort")


def _refnr(entry: dict) -> str:
    return entry.get("referenznummer") or entry.get("refnr") or ""


def _first_address(entry: dict) -> dict:
    """v6 nests the address; older revisions had a flat `arbeitsort`."""
    for lokation in entry.get("stellenlokationen") or []:
        adresse = (lokation or {}).get("adresse")
        if isinstance(adresse, dict):
            return adresse
    arbeitsort = entry.get("arbeitsort")
    return arbeitsort if isinstance(arbeitsort, dict) else {}


def is_in_germany(entry: dict) -> bool:
    """A bare `was` query happily returns Austrian and Swiss postings."""
    land = _first_address(entry).get("land")
    return not land or str(land).upper().startswith("DEUTSCH")


def _extras(entry: dict) -> dict:
    """Map the v6 field names onto the keys the rest of the app reads.

    Keeping the translation here means the visa gate, filters and rubric never
    learn that the upstream schema was renamed.
    """
    # v6 replaced the free-text working-time field with one boolean each. The
    # short codes are what detect_remote and the filters already understand.
    modelle = []
    if entry.get("homeofficemoeglich"):
        modelle.append("HO")
    if entry.get("arbeitszeitVollzeit"):
        modelle.append("VZ")
    if any(
        entry.get(key)
        for key in (
            "arbeitszeitTeilzeitFlexibel",
            "arbeitszeitTeilzeitVormittag",
            "arbeitszeitTeilzeitNachmittag",
            "arbeitszeitTeilzeitAbend",
        )
    ):
        modelle.append("TZ")

    # 'KEINE_ANGABEN' is the enum for "employer said nothing", not a salary.
    pay = entry.get("verguetungsangabe") or entry.get("verguetung")
    if pay in ("KEINE_ANGABEN", "KEINE_ANGABE"):
        pay = None

    extras = {
        "verguetung": pay,
        "arbeitszeitmodelle": modelle or None,
        "befristung": entry.get("vertragsdauer") or entry.get("befristung"),
        "angebotsart": entry.get("stellenangebotsart") or entry.get("angebotsart"),
        "eintrittsdatum": (entry.get("eintrittszeitraum") or {}).get("von"),
        "zeitarbeit": entry.get("istArbeitnehmerUeberlassung"),
        "geringfuegig": entry.get("istGeringfuegigeBeschaeftigung"),
    }
    if "betriebsgroesse" in entry:
        extras["betriebsgroesse"] = entry["betriebsgroesse"]
    return {key: value for key, value in extras.items() if value is not None}


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None
