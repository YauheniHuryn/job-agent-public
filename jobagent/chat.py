"""LangGraph ReAct agent for the interactive chat UI.

The daily ingest graph in `graph.py` stays a fixed pipeline. This module is the
chat path: the model picks among profile, scope, search, and read-only DB tools.
"""

from __future__ import annotations

import json
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import LLMResult
from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field

from . import db
from . import llm as llm_mod
from . import score as score_mod
from .brief import (
    SearchBrief,
    apply_brief,
    concrete_skills,
    extract_brief,
    format_search_brief,
    geography_from_notes,
)
from .config import (
    INTERACTIVE_DB_PATH,
    Profile,
    load_profile,
    load_secrets,
    save_profile,
)
from .filters import location_ok
from .graph import serialize_scored
from .models import Track
from .normalize import fold

DEFAULT_RESULT_LIMIT = 25
MAX_RESULT_LIMIT = 100
RECENT_RESULT_DAYS = 3

_DISPLAY_LIMIT = re.compile(
    r"""(?ix)
    (?:
        (?:top|best|show(?:\s+me)?|list|find)\s+(\d{1,3})\b
        | \b(\d{1,3})\s+(?:best|top|most\s+suitable)\b
        | \b(\d{1,3})\s+(?:jobs?|openings?|roles?|results?|matches)\b
    )
    """
)


class ProfileCard(BaseModel):
    """Structured identity dump for the chat UI."""

    name: str
    home_city: str
    degree: str = ""
    languages: dict[str, str] = Field(default_factory=dict)
    tracks: dict[str, bool] = Field(default_factory=dict)
    queries: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    search_cities: list[str] = Field(default_factory=list)


class SearchRequirements(BaseModel):
    """This chat's search and scoring setup for inspection in the UI."""

    tracks: dict[str, bool] = Field(default_factory=dict)
    locations: list[str] = Field(default_factory=list)
    include_remote: bool = False
    include_germany_wide: bool = False
    fulltime_queries: list[str] = Field(default_factory=list)
    student_queries: list[str] = Field(default_factory=list)
    degree: str = ""
    degree_fields: list[str] = Field(default_factory=list)
    weights: dict[str, float] = Field(default_factory=dict)
    master_keywords: list[str] = Field(default_factory=list)
    note: str = (
        "This chat's settings. Morning Telegram uses profile/profile.toml "
        "(GitHub PROFILE_TOML), not this chat."
    )


class ChatScope(BaseModel):
    """Search setup that belongs to one chat, not the person's CV card."""

    locations: list[str] = Field(default_factory=list)
    include_germany_wide: bool = False
    include_remote: bool = False
    student_enabled: bool = True
    fulltime_enabled: bool = True
    fulltime_queries: list[str] = Field(default_factory=list)
    student_queries: list[str] = Field(default_factory=list)
    master_keywords: list[str] = Field(default_factory=list)
    skill_adds: list[str] = Field(default_factory=list)
    skill_removes: list[str] = Field(default_factory=list)


class SkillList(BaseModel):
    skills: list[str] = Field(default_factory=list)


class ScoreFactor(BaseModel):
    name: str
    grade: int | None = None
    weight: float = 0.0
    points: float = 0.0


class JobScoreExplain(BaseModel):
    title: str = ""
    company: str = ""
    score: float = 0.0
    fit_raw: float | None = None
    weighted_fit: float | None = None
    factors: list[ScoreFactor] = Field(default_factory=list)
    master_keyword: str = ""
    master_bump: float = 0.0
    blockers: list[str] = Field(default_factory=list)
    blocker_cap_applied: bool = False
    reason: str = ""
    visa_state: str = ""
    visa_reason: str = ""
    visa_multiplier: float = 1.0
    visa_cap: int | None = None


class ResultsSummary(BaseModel):
    count: int
    top_titles: list[str] = Field(default_factory=list)
    scores: list[float] = Field(default_factory=list)
    jobs: list[JobScoreExplain] = Field(default_factory=list)
    visa_flags: list[str] = Field(default_factory=list)
    note: str = ""


@dataclass
class ChatSession:
    """Mutable chat memory. The Streamlit app keeps one of these in session_state."""

    cv_text: str = ""
    profile: Profile | None = None
    dry_run: bool = False
    student_enabled: bool | None = None
    fulltime_enabled: bool | None = None
    brief: SearchBrief | None = None
    overlay: Profile | None = None
    last_state: dict[str, Any] | None = None
    last_results: list[dict[str, Any]] = field(default_factory=list)
    profile_card: ProfileCard | None = None
    skills: list[str] | None = None
    messages: list[BaseMessage] = field(default_factory=list)
    db_path: Path | None = None
    profile_path: Path | None = None
    person_id: str | None = None
    chat_id: str | None = None
    scope: ChatScope | None = None
    brief_base: Profile | None = None
    skill_extractor: Callable[[str], list[str]] | None = None
    brief_extractor: Callable[[str, list[str]], SearchBrief] | None = None
    last_listed: list[dict[str, Any]] = field(default_factory=list)
    last_scope: dict[str, Any] | None = None
    last_matching: dict[str, Any] | None = None
    last_audit: dict[str, Any] | None = None
    last_requirements: SearchRequirements | None = None


@dataclass
class ChatTurn:
    text: str
    tool_name: str | None = None
    payload: Any = None
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    embed_tokens: int = 0


SYSTEM_PROMPT = """You are a German-market job-search assistant.
You never invent applications, never claim you applied, and never browse the web.
For questions about the user's identity, skills, degree, city, languages, or profile, call show_profile.
For questions about search settings, weights, master keywords, degree fields, locations, tracks, or queries, call show_search_requirements. Do not invent those values.
To add or remove skills or queries, or to change the search city, call edit_profile. Those stay in this chat. Name and degree update the person's profile.
Only apply the values the user named; never invent skills or queries.
To change search geography (cities, Germany-wide, remote), call set_scope. This does not fetch jobs.
Every city the user names is in scope, and no other city is. Call set_scope with every named city, include_germany_wide false, and include_remote false. Do not ask a clarifying question.
Set include_germany_wide true only when they explicitly say anywhere in Germany, germany-wide, whole germany, deutschlandweit, or bundesweit. That does not include remote.
Set include_remote true only when they explicitly include remote roles from other cities, for example "remote from other cities can be included too". That does not include the rest of Germany.
For requests to find openings, jobs, Werkstudent roles, internships, or a shortlist, call search_jobs. The app reads the user's own message for topics, city, and track. Notes are optional extra constraints.
If the user has not asked for jobs, do not call search_jobs.
Never call search_jobs just to tighten the city or track of an existing shortlist. After a search, "only Berlin" or a similar narrower filter means set_scope (if geography) then list_scored.
To list already-scored jobs from this person's database, call list_scored (optional city or track). Does not ingest or score.
Search and list results always include scored jobs first seen in the last 3 days for the current scope, merged with any newly scored jobs, capped at 25 unless the user asked for another count (for example "show me 35").
To recap the last search — including per-factor grades, weights, and point contributions — call explain_results. Do not search again.
If they ask why matching is empty, what was filtered, or rejection reasons, call audit_filters.
If they ask how matching, embeddings, scoring, or ranking works, call how_matching. Do not invent the pipeline.
Keep replies short. After search_jobs or list_scored, do not list titles, scores, companies, or cities. The UI already shows the job cards. One short sentence is enough, or no sentence.
"""

STORED_MATCHES_NOTE = (
    "No new jobs to score; showing scored matches from the last 3 days for this scope."
)
RECENT_MATCHES_NOTE = "Showing newly scored jobs merged with scored matches from the last 3 days."

SKILLS_PROMPT = """Extract a short list of concrete occupational skills and tools from this CV.
Return skills as they would appear on a profile card (Python, SQL, Kellnerin, Archivarbeit).
Do not invent skills that are not in the text.
Leave out personality traits (Motivation, Zuverlässigkeit, Teamfähigkeit) and
language names (Deutsch, Englisch, Polnisch). At most 12 items.

CV:
---
{cv}
---
"""


class _TokenCallback(BaseCallbackHandler):
    """Collects ChatOpenAI usage that does not go through llm.USAGE."""

    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        usage: dict[str, Any] = {}
        llm_output = getattr(response, "llm_output", None)
        if isinstance(llm_output, dict):
            raw = llm_output.get("token_usage") or llm_output.get("usage") or {}
            if isinstance(raw, dict):
                usage = raw
        prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        completion = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        if prompt or completion:
            self.prompt_tokens += prompt
            self.completion_tokens += completion
            return
        for gen_list in getattr(response, "generations", None) or []:
            for gen in gen_list:
                message = getattr(gen, "message", None)
                meta = getattr(message, "usage_metadata", None) if message is not None else None
                if meta is None:
                    continue
                if isinstance(meta, dict):
                    self.prompt_tokens += int(meta.get("input_tokens") or 0)
                    self.completion_tokens += int(meta.get("output_tokens") or 0)
                else:
                    self.prompt_tokens += int(getattr(meta, "input_tokens", 0) or 0)
                    self.completion_tokens += int(getattr(meta, "output_tokens", 0) or 0)


def extract_skills(cv_text: str) -> list[str]:
    """Structured JSON call over the CV. Empty list if there is no key or no text."""
    if not (cv_text or "").strip():
        return []
    result = llm_mod.complete_json(
        SKILLS_PROMPT.format(cv=cv_text[:8000]),
        SkillList,
        schema_name="skills",
        max_tokens=400,
    )
    if result is None:
        return []
    return concrete_skills([s.strip() for s in result.skills if s and s.strip()])


def reset_derived(session: ChatSession) -> None:
    """Drop cached brief / skills when the CV changes."""
    session.brief = None
    session.overlay = None
    session.profile_card = None
    session.skills = None


def _languages(profile: Profile) -> dict[str, str]:
    langs = {
        "german": profile.languages.german,
        "english": profile.languages.english,
    }
    if profile.languages.other:
        langs["other"] = ", ".join(profile.languages.other)
    return langs


def _queries(profile: Profile) -> list[str]:
    queries: list[str] = []
    if profile.tracks.fulltime_enabled:
        queries.extend(profile.search.fulltime_queries)
    if profile.tracks.student_enabled:
        queries.extend(profile.search.student_queries)
    return queries


def _student_on(session: ChatSession, profile: Profile) -> bool:
    if session.student_enabled is not None:
        return session.student_enabled
    return profile.tracks.student_enabled


def _fulltime_on(session: ChatSession, profile: Profile) -> bool:
    if session.fulltime_enabled is not None:
        return session.fulltime_enabled
    return profile.tracks.fulltime_enabled


def locked_profile_note(profile: Profile) -> str:
    """Facts the profiler must copy rather than replace from the CV."""
    return (
        "User-locked profile (do not replace unless the user asked to change them):\n"
        f"name: {profile.identity.name}\n"
        f"home_city: {profile.identity.home_city}\n"
        f"degree: {profile.experience.degree}\n"
        f"fulltime_queries: {', '.join(profile.search.fulltime_queries)}\n"
        f"student_queries: {', '.join(profile.search.student_queries)}\n"
        f"locations: {', '.join(profile.search.locations)}\n"
        f"include_germany_wide: {profile.search.include_germany_wide}\n"
        f"include_remote: {profile.search.include_remote}\n"
        f"skills: {', '.join(profile.experience.skills)}\n"
    )


def cv_with_locked_skills(cv_text: str, skills: list[str]) -> str:
    if not skills:
        return cv_text
    return (cv_text or "").rstrip() + "\n\nUser-locked skills: " + ", ".join(skills)


def scope_from_profile(profile: Profile) -> ChatScope:
    """Copy the search setup a person already has into the first chat."""
    city = (profile.identity.home_city or "").strip()
    locations = list(profile.search.locations) or ([city] if city else [])
    return ChatScope(
        locations=locations,
        include_germany_wide=profile.search.include_germany_wide,
        include_remote=profile.search.include_remote,
        student_enabled=profile.tracks.student_enabled,
        fulltime_enabled=profile.tracks.fulltime_enabled,
        fulltime_queries=list(profile.search.fulltime_queries),
        student_queries=list(profile.search.student_queries),
        master_keywords=list(profile.filters.master_keywords),
    )


def fresh_scope(profile: Profile) -> ChatScope:
    """A new chat starts from the home city and the CV queries."""
    city = (profile.identity.home_city or "").strip()
    return ChatScope(
        locations=[city] if city else list(profile.search.locations),
        student_enabled=profile.tracks.student_enabled,
        fulltime_enabled=profile.tracks.fulltime_enabled,
        fulltime_queries=list(profile.search.fulltime_queries),
        student_queries=list(profile.search.student_queries),
    )


def effective_skills(skills: list[str], scope: ChatScope) -> list[str]:
    """CV skills, plus this chat's adds, minus this chat's removals."""
    kept = _remove_ci(list(skills), scope.skill_removes)
    return _add_unique(kept, scope.skill_adds)


def working_profile(profile: Profile, scope: ChatScope) -> Profile:
    """Person card plus this chat's search setup. Never saved as the person file."""
    merged = profile.model_copy(deep=True)
    merged.search.locations = list(scope.locations)
    merged.search.include_germany_wide = scope.include_germany_wide
    merged.search.include_remote = scope.include_remote
    merged.search.fulltime_queries = list(scope.fulltime_queries)
    merged.search.student_queries = list(scope.student_queries)
    merged.tracks.student_enabled = scope.student_enabled
    merged.tracks.fulltime_enabled = scope.fulltime_enabled
    merged.filters.master_keywords = list(scope.master_keywords)
    merged.experience.skills = effective_skills(profile.experience.skills, scope)
    return merged


def ensure_scope(session: ChatSession) -> ChatScope:
    if session.scope is None:
        base = session.profile or load_profile()
        session.scope = scope_from_profile(base)
    if session.student_enabled is not None:
        session.scope.student_enabled = session.student_enabled
    if session.fulltime_enabled is not None:
        session.scope.fulltime_enabled = session.fulltime_enabled
    return session.scope


def _person_base(session: ChatSession) -> Profile:
    """Person profile, with one CV brief applied in memory for the card."""
    if session.profile is None:
        session.profile = load_profile()
    if session.brief_base is not None:
        return session.brief_base
    if session.overlay is not None and session.brief_extractor is None:
        session.brief_base = session.profile.model_copy(deep=True)
        return session.brief_base
    base = session.profile.model_copy(deep=True)
    if (session.cv_text or "").strip():
        extractor = session.brief_extractor or extract_brief
        brief = extractor(session.cv_text, [locked_profile_note(base)])
        session.brief = brief
        base = apply_brief(base, brief)
    session.brief_base = base
    return base


def ensure_overlay(session: ChatSession) -> Profile:
    """Working profile for this chat. Sidebar track ticks are part of the chat."""
    base = _person_base(session)
    scope = ensure_scope(session)
    merged = working_profile(base, scope)
    person = session.profile or base
    merged.identity.home_city = person.identity.home_city
    merged.experience.skills = _cv_skills(session, person)
    merged.experience.skills = effective_skills(merged.experience.skills, scope)
    session.overlay = merged
    return merged


def _cv_skills(session: ChatSession, profile: Profile) -> list[str]:
    """Skills from the CV. Chat adds and removals are applied separately."""
    if profile.experience.skills:
        return list(profile.experience.skills)
    if session.skills is not None:
        return list(session.skills)
    extractor = session.skill_extractor or extract_skills
    session.skills = list(extractor(session.cv_text or ""))
    return list(session.skills)


def ensure_skills(session: ChatSession) -> list[str]:
    profile = session.profile or load_profile()
    return effective_skills(_cv_skills(session, profile), ensure_scope(session))


def build_profile_card(session: ChatSession) -> ProfileCard:
    overlay = ensure_overlay(session)
    scope = ensure_scope(session)
    card = ProfileCard(
        name=overlay.identity.name,
        home_city=(session.profile or overlay).identity.home_city,
        degree=overlay.experience.degree or "",
        languages=_languages(overlay),
        tracks={
            "student": scope.student_enabled,
            "fulltime": scope.fulltime_enabled,
        },
        queries=_queries(overlay),
        skills=ensure_skills(session),
        search_cities=list(scope.locations),
    )
    session.profile_card = card
    return card


def build_search_requirements(session: ChatSession) -> SearchRequirements:
    """Dump this chat's geography, queries, degree boost, weights, and keywords."""
    overlay = ensure_overlay(session)
    scope = ensure_scope(session)
    person = session.profile or overlay
    card = SearchRequirements(
        tracks={
            "student": scope.student_enabled,
            "fulltime": scope.fulltime_enabled,
        },
        locations=list(scope.locations),
        include_remote=bool(scope.include_remote),
        include_germany_wide=bool(scope.include_germany_wide),
        fulltime_queries=list(scope.fulltime_queries),
        student_queries=list(scope.student_queries),
        degree=person.experience.degree or "",
        degree_fields=list(person.experience.degree_fields),
        weights=overlay.weights.as_dict(),
        master_keywords=list(scope.master_keywords),
    )
    session.last_requirements = card
    return card


def _remove_ci(items: list[str], remove: list[str]) -> list[str]:
    drop = {item.strip().lower() for item in remove if item and item.strip()}
    return [item for item in items if item.strip().lower() not in drop]


def _add_unique(items: list[str], add: list[str]) -> list[str]:
    seen = {item.strip().lower() for item in items}
    out = list(items)
    for item in add:
        text = (item or "").strip()
        if not text or text.lower() in seen:
            continue
        out.append(text)
        seen.add(text.lower())
    return out


def _session_db(session: ChatSession) -> Path:
    return session.db_path or INTERACTIVE_DB_PATH


def _commit_person(session: ChatSession, profile: Profile, persist: bool = True) -> None:
    """Save name, degree, and the other person fields. Leaves the chat scope alone."""
    session.profile = profile
    session.brief_base = profile.model_copy(deep=True)
    session.profile_card = None
    session.overlay = None
    if not persist:
        return
    path = getattr(session, "profile_path", None)
    if path is None:
        return
    save_profile(profile, path)
    session.profile = load_profile(path)
    session.brief_base = session.profile.model_copy(deep=True)


def _commit_scope(session: ChatSession, persist: bool = True) -> None:
    session.profile_card = None
    session.overlay = None
    if not persist or not session.person_id or not session.chat_id or session.scope is None:
        return
    from .people import write_chat_scope

    write_chat_scope(session.person_id, session.chat_id, session.scope)


def current_scope(session: ChatSession) -> dict[str, Any]:
    scope = ensure_scope(session)
    return {
        "locations": list(scope.locations),
        "include_germany_wide": scope.include_germany_wide,
        "include_remote": scope.include_remote,
        "student_enabled": scope.student_enabled,
        "fulltime_enabled": scope.fulltime_enabled,
    }


def apply_scope(
    session: ChatSession,
    *,
    locations: list[str] | None = None,
    include_germany_wide: bool | None = None,
    include_remote: bool | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Patch this chat's search geography. Does not change the person's home city."""
    scope = ensure_scope(session)
    profile = session.profile or load_profile()
    if locations is not None:
        cleaned = [item.strip() for item in locations if item and str(item).strip()]
        if cleaned:
            scope.locations = cleaned
    if include_germany_wide is not None:
        scope.include_germany_wide = include_germany_wide
        if not include_germany_wide and not scope.locations:
            city = (profile.identity.home_city or "").strip()
            if city:
                scope.locations = [city]
    if include_remote is not None:
        scope.include_remote = include_remote
    _commit_scope(session, persist=persist)
    session.overlay = ensure_overlay(session)
    session.last_scope = current_scope(session)
    return session.last_scope


def matching_explanation(session: ChatSession) -> dict[str, Any]:
    """Fixed pipeline description plus the current overlay flags. No LLM call."""
    overlay = ensure_overlay(session)
    flags = current_scope(session)
    secrets = load_secrets()
    text = (
        "How matching works (this is the real pipeline; do not invent another):\n"
        "1. Ingest stores every fetched posting in this person's SQLite jobs table.\n"
        "2. Hard filters (no LLM) reject rows and store a filter_reason "
        "(title, keywords, location, track, company blocklist).\n"
        f"3. Multi-channel shortlist: {secrets.openai_embed_model}. Qualifications stay "
        "in the German/English CV vectors; preferences form a separate intent vector. "
        "Both semantic channels use cosine similarity. "
        "Up to 5 exact master-keyword hits and 5 intent-similar jobs have reserved slots, "
        "then CV similarity fills every unused slot. "
        f"Each channel considers up to {overlay.scoring.embed_shortlist} rows.\n"
        "4. LLM-as-judge: one structured JSON rubric call per shortlisted job "
        f"(cap {overlay.scoring.max_llm_jobs_per_run} per run). Python weights the 0-10 "
        "sub-scores (skills, seniority, domain, language, location, optional degree). "
        "explain_results shows each factor's grade, weight share, and points. "
        "Already-scored rows are skipped — a second search does not re-judge them.\n"
        "5. Results always merge newly scored jobs with already-scored jobs first seen "
        f"in the last {RECENT_RESULT_DAYS} days (same scope), then take the top "
        f"{DEFAULT_RESULT_LIMIT} unless the user asked for another count.\n"
        "6. Visa arithmetic (Blue Card thresholds) is applied in Python after the rubric.\n"
        f"Current scope: locations={flags['locations']}, "
        f"germany_wide={flags['include_germany_wide']}, remote={flags['include_remote']}, "
        f"student={flags['student_enabled']}, fulltime={flags['fulltime_enabled']}."
    )
    payload = {
        "text": text,
        "embed_model": secrets.openai_embed_model,
        "embed_shortlist": overlay.scoring.embed_shortlist,
        "max_llm_jobs_per_run": overlay.scoring.max_llm_jobs_per_run,
        **flags,
    }
    session.last_matching = payload
    return payload


def _parse_track(track: str | None) -> Track | None:
    if not track or not str(track).strip():
        return None
    value = str(track).strip().lower()
    if value in ("student", "werkstudent", "intern", "internship", "praktikum"):
        return Track.STUDENT
    if value in ("fulltime", "full-time", "full_time"):
        return Track.FULLTIME
    try:
        return Track(value)
    except ValueError:
        return None


def display_limit_from_text(text: str, default: int = DEFAULT_RESULT_LIMIT) -> int:
    """Pick a result count from phrases like 'show me 35' or '35 best jobs'."""
    if not (text or "").strip():
        return default
    match = _DISPLAY_LIMIT.search(text)
    if match is None:
        return default
    raw = next((group for group in match.groups() if group), None)
    if raw is None:
        return default
    return max(1, min(int(raw), MAX_RESULT_LIMIT))


def merge_ranked_results(
    primary: list[dict[str, Any]],
    secondary: list[dict[str, Any]],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    """Union by job_id (primary wins), highest score first, then cut to limit."""
    by_id: dict[str, dict[str, Any]] = {}
    extras: list[dict[str, Any]] = []
    for row in secondary:
        job_id = str(row.get("job_id") or "")
        if job_id:
            by_id[job_id] = row
        else:
            extras.append(row)
    for row in primary:
        job_id = str(row.get("job_id") or "")
        if job_id:
            by_id[job_id] = row
        else:
            extras.append(row)
    rows = list(by_id.values()) + extras
    rows.sort(key=lambda row: float(row.get("score") or 0), reverse=True)
    return rows[: max(0, limit)]


def list_scored_jobs(
    session: ChatSession,
    city: str | None = None,
    track: str | None = None,
    *,
    use_overlay_scope: bool = False,
    limit: int = DEFAULT_RESULT_LIMIT,
    recent_days: int | None = RECENT_RESULT_DAYS,
) -> list[dict[str, Any]]:
    """Scored rows from this person's DB. City is a substring; germany-wide does not leak.

    When ``recent_days`` is set, only jobs first seen in that window are listed.
    """
    overlay = ensure_overlay(session)
    wanted = _parse_track(track)
    needle = fold(city) if city and city.strip() else ""
    with db.connect(_session_db(session)) as conn:
        if recent_days is not None:
            since = datetime.now() - timedelta(days=recent_days)
            items = db.load_scored_since(conn, since)
        else:
            items = db.load_scored(conn)
    rows: list[dict[str, Any]] = []
    for item in items:
        if wanted is not None and item.track != wanted:
            continue
        if needle:
            where = fold(f"{item.job.location or ''} {item.job.region or ''}")
            if needle not in where:
                continue
        elif use_overlay_scope:
            if not location_ok(item.job, overlay):
                continue
            if item.track is Track.STUDENT and not overlay.tracks.student_enabled:
                continue
            if item.track is Track.FULLTIME and not overlay.tracks.fulltime_enabled:
                continue
        score_mod.recompute(item, overlay)
        rows.append(serialize_scored(item, overlay.weights.as_dict()))
    rows.sort(key=lambda row: float(row.get("score") or 0), reverse=True)
    return rows[:limit]


def recompute_result_rows(session: ChatSession, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply this chat's weights and master keywords to cards already on screen.

    The database score stays as it was. Keywords belong to one chat, and the
    jobs table is shared by every chat for this person.
    """
    ids = [str(row.get("job_id")) for row in rows if row.get("job_id")]
    if not ids:
        return list(rows)
    overlay = ensure_overlay(session)
    weights = overlay.weights.as_dict()
    with db.connect(_session_db(session)) as conn:
        stored = {item.job.job_id: item for item in db.load_scored(conn, ids)}
    updated: list[dict[str, Any]] = []
    for row in rows:
        item = stored.get(str(row.get("job_id") or ""))
        if item is None or item.rubric is None:
            updated.append(row)
            continue
        score_mod.recompute(item, overlay)
        updated.append(serialize_scored(item, weights))
    updated.sort(key=lambda row: float(row.get("score") or 0), reverse=True)
    return updated


def regrade_recent_scores(session: ChatSession, days: int = 3) -> dict[str, Any]:
    """New rubric calls for scored jobs first seen within `days`. Overwrites scores."""
    if not llm_mod.available():
        return {"error": "OpenAI is not configured."}
    cv_text = cv_with_locked_skills(session.cv_text or "", ensure_skills(session))
    if not cv_text.strip():
        return {"error": "Upload a CV first."}
    overlay = ensure_overlay(session)
    before = llm_mod.USAGE.snapshot()
    with db.connect(_session_db(session)) as conn:
        result = score_mod.regrade_recent(conn, overlay, cv_text, days=days)
    after = llm_mod.USAGE.snapshot()
    result["cost_usd"] = llm_mod.estimate_cost_usd(
        after[0] - before[0], after[1] - before[1], after[2] - before[2]
    )
    return result


def audit_filter_reasons(session: ChatSession) -> dict[str, Any]:
    """Rejection counts from this person's jobs table, plus current scope flags."""
    with db.connect(_session_db(session)) as conn:
        total = conn.execute("SELECT COUNT(*) n FROM jobs").fetchone()["n"]
        scored = conn.execute("SELECT COUNT(*) n FROM scores").fetchone()["n"]
        rows = conn.execute(
            """SELECT filter_reason, COUNT(*) n FROM jobs
               WHERE filter_reason IS NOT NULL
               GROUP BY filter_reason ORDER BY n DESC"""
        ).fetchall()
    payload = {
        "total_jobs": int(total),
        "scored": int(scored),
        "reasons": [{"reason": row["filter_reason"], "count": int(row["n"])} for row in rows],
        "scope": current_scope(session),
    }
    session.last_audit = payload
    return payload


def _set_skill_delta(scope: ChatScope, baseline: list[str], wanted: list[str]) -> None:
    have = {item.strip().lower() for item in wanted if item and item.strip()}
    scope.skill_removes = [item for item in baseline if item.strip().lower() not in have]
    known = {item.strip().lower() for item in baseline}
    scope.skill_adds = [item for item in wanted if item.strip().lower() not in known]


def apply_profile_edits(
    session: ChatSession,
    *,
    add_skills: list[str] | None = None,
    remove_skills: list[str] | None = None,
    add_queries: list[str] | None = None,
    remove_queries: list[str] | None = None,
    name: str | None = None,
    home_city: str | None = None,
    degree: str | None = None,
    persist: bool = True,
) -> ProfileCard:
    """Name and degree update the person. Skills, queries, and search city stay in the chat.

    Never writes the daily cron profile.toml.
    """
    profile = (session.profile or load_profile()).model_copy(deep=True)
    scope = ensure_scope(session)
    person_changed = False

    if add_skills or remove_skills:
        baseline = _cv_skills(session, profile)
        wanted = effective_skills(baseline, scope)
        if remove_skills:
            wanted = _remove_ci(wanted, remove_skills)
        if add_skills:
            wanted = _add_unique(wanted, add_skills)
        _set_skill_delta(scope, baseline, wanted)

    if home_city and home_city.strip():
        scope.locations = [home_city.strip()]

    fulltime_queries = list(scope.fulltime_queries)
    student_queries = list(scope.student_queries)
    if remove_queries:
        fulltime_queries = _remove_ci(fulltime_queries, remove_queries)
        student_queries = _remove_ci(student_queries, remove_queries)
    if add_queries:
        student = _student_on(session, profile)
        fulltime = _fulltime_on(session, profile)
        if fulltime or not student:
            fulltime_queries = _add_unique(fulltime_queries, add_queries)
        if student:
            student_queries = _add_unique(student_queries, add_queries)
    scope.fulltime_queries = fulltime_queries
    scope.student_queries = student_queries

    if name and name.strip():
        profile.identity.name = name.strip()
        person_changed = True
    if degree is not None and degree.strip():
        profile.experience.degree = degree.strip()
        person_changed = True
    if person_changed:
        _commit_person(session, profile, persist=persist)
    _commit_scope(session, persist=persist)
    return build_profile_card(session)


def _factors_from_row(row: dict[str, Any], weights: dict[str, float] | None) -> list[ScoreFactor]:
    raw = row.get("factors")
    if isinstance(raw, list) and raw:
        out: list[ScoreFactor] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            out.append(
                ScoreFactor(
                    name=str(item.get("name") or ""),
                    grade=item.get("grade"),
                    weight=float(item.get("weight") or 0),
                    points=float(item.get("points") or 0),
                )
            )
        if out:
            return out
    if not weights:
        return []
    grades = {
        "skills": row.get("skills"),
        "seniority": row.get("seniority"),
        "domain": row.get("domain"),
        "language": row.get("language"),
        "location": row.get("location_score"),
        "degree": row.get("degree"),
    }
    if all(
        grades[name] is None for name in ("skills", "seniority", "domain", "language", "location")
    ):
        return []
    from .models import RubricScores

    rubric = RubricScores(
        skills=int(grades["skills"] if grades["skills"] is not None else 5),
        seniority=int(grades["seniority"] if grades["seniority"] is not None else 5),
        domain=int(grades["domain"] if grades["domain"] is not None else 5),
        language=int(grades["language"] if grades["language"] is not None else 5),
        location=int(grades["location"] if grades["location"] is not None else 5),
        degree=int(grades["degree"]) if grades["degree"] is not None else None,
    )
    return [ScoreFactor(**factor) for factor in score_mod.score_factor_breakdown(rubric, weights)]


def _job_explain_from_row(
    row: dict[str, Any], weights: dict[str, float] | None = None
) -> JobScoreExplain:
    factors = _factors_from_row(row, weights)
    weighted_fit = row.get("weighted_fit")
    if weighted_fit is None and factors:
        weighted_fit = round(sum(f.points for f in factors), 2)
    master = str(row.get("master_keyword") or "")
    bump = row.get("master_bump")
    if bump is None:
        bump = score_mod.MASTER_BUMP if master else 0.0
    raw_blockers = row.get("blockers")
    blockers_list: list[Any] = list(raw_blockers) if isinstance(raw_blockers, list) else []
    return JobScoreExplain(
        title=str(row.get("title") or ""),
        company=str(row.get("company") or ""),
        score=float(row.get("score") or 0),
        fit_raw=float(row["fit_raw"]) if row.get("fit_raw") is not None else None,
        weighted_fit=float(weighted_fit) if weighted_fit is not None else None,
        factors=factors,
        master_keyword=master,
        master_bump=float(bump or 0),
        blockers=[str(b) for b in blockers_list],
        blocker_cap_applied=bool(row.get("blocker_cap_applied") or blockers_list),
        reason=str(row.get("reason") or ""),
        visa_state=str(row.get("visa_state") or ""),
        visa_reason=str(row.get("visa_reason") or ""),
        visa_multiplier=float(row.get("visa_multiplier") or 1.0),
        visa_cap=int(row["visa_cap"]) if row.get("visa_cap") is not None else None,
    )


def summarize_results(
    results: list[dict[str, Any]] | None,
    limit: int = 8,
    weights: dict[str, float] | None = None,
) -> ResultsSummary:
    rows = list(results or [])
    if not rows:
        return ResultsSummary(
            count=0,
            note="No search has been run yet. Ask to find jobs first.",
        )
    top = rows[:limit]
    visa_flags: list[str] = []
    jobs: list[JobScoreExplain] = []
    for row in top:
        state = row.get("visa_state") or ""
        if state and state not in ("not_applicable", ""):
            title = row.get("title") or "untitled"
            visa_flags.append(f"{title}: {state}")
        jobs.append(_job_explain_from_row(row, weights))
    return ResultsSummary(
        count=len(rows),
        top_titles=[str(row.get("title") or "") for row in top],
        scores=[float(row.get("score") or 0) for row in top],
        jobs=jobs,
        visa_flags=visa_flags,
    )


def latest_user_text(session: ChatSession, notes: str = "") -> str:
    """The user's own turn. Tool notes are only a fallback when the turn is missing."""
    for message in reversed(session.messages):
        if isinstance(message, HumanMessage):
            text = _message_text(message).strip()
            if text:
                return text
    return (notes or "").strip()


def run_search(session: ChatSession, notes: str = "") -> dict[str, Any]:
    """Call the existing ingest / filter / judge pipeline. Stores results on session."""
    from .graph import run_interactive

    user_text = latest_user_text(session, notes)
    hints = geography_from_notes(user_text)
    if (
        hints.locations
        or hints.include_germany_wide is not None
        or hints.include_remote is not None
    ):
        apply_scope(
            session,
            locations=hints.locations or None,
            include_germany_wide=hints.include_germany_wide,
            include_remote=hints.include_remote,
        )

    profile = ensure_overlay(session)

    messages: list[str] = [locked_profile_note(profile)]
    if user_text:
        messages.append("User message:\n" + user_text)
    extra = notes.strip()
    if extra and extra != user_text:
        messages.append("Tool notes:\n" + extra)

    cv_text = cv_with_locked_skills(session.cv_text, ensure_skills(session))
    limit = display_limit_from_text(user_text)
    state = run_interactive(
        cv_text,
        messages,
        profile=profile,
        db_path=session.db_path or INTERACTIVE_DB_PATH,
        dry_run=session.dry_run,
    )
    dumped: dict[str, Any] = dict(state)
    if dumped.get("brief"):
        session.brief = SearchBrief.model_validate(dumped["brief"])
    # Topic queries belong to this search. The chat scope already has the city.
    session.overlay = None
    session.profile_card = None
    session.overlay = ensure_overlay(session)
    fresh_raw = dumped.get("results")
    fresh: list[dict[str, Any]] = list(fresh_raw) if isinstance(fresh_raw, list) else []
    # Fetch a wide recent pool, then cut after merge so new + stored share one limit.
    stored = list_scored_jobs(
        session,
        use_overlay_scope=True,
        limit=max(limit, DEFAULT_RESULT_LIMIT) * 4,
        recent_days=RECENT_RESULT_DAYS,
    )
    merged = merge_ranked_results(fresh, stored, limit=limit)
    dumped["results"] = merged
    dumped["limit"] = limit
    if not fresh and merged:
        dumped["note"] = STORED_MATCHES_NOTE
    elif fresh and stored:
        dumped["note"] = RECENT_MATCHES_NOTE

    def _as_int(value: object) -> int:
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return int(value)
        if isinstance(value, str) and value.strip():
            return int(value)
        return 0

    fetched = _as_int(dumped.get("fetched"))
    filtered = _as_int(dumped.get("filtered"))
    kept = _as_int(dumped.get("kept"))
    scored_n = _as_int(dumped.get("scored"))
    dumped["status_line"] = (
        f"Fetched {fetched} · kept after filters {kept} · filtered {filtered} · "
        f"scored {scored_n} · showing {len(merged)} "
        f"(merged last {RECENT_RESULT_DAYS} days, limit {limit})"
    )
    session.last_results = merged
    session.last_state = dumped
    return dumped


def tool_help() -> list[tuple[str, str, str]]:
    """Name, one-line purpose, and an example the user can type.

    Same order as ``make_tools``. Typing the name or the example can call the tool.
    """
    return [
        (
            "show_profile",
            "Identity card: name, home city, degree, languages, queries, and skills.",
            "What is my profile?",
        ),
        (
            "show_search_requirements",
            "Locations, tracks, queries, degree fields, weights, and master keywords.",
            "What are my search requirements?",
        ),
        (
            "edit_profile",
            "Add or remove skills or queries, or set the name and degree.",
            "Add Tableau to my skills.",
        ),
        (
            "set_scope",
            "Set cities, Germany-wide, or remote. Does not fetch jobs.",
            "Only Berlin and Hamburg.",
        ),
        (
            "search_jobs",
            "Fetch the boards and score new postings for the current scope.",
            "Find me jobs in Berlin and Hamburg.",
        ),
        (
            "list_scored",
            "Show jobs already scored in the last 3 days. Does not fetch.",
            "Only Berlin.",
        ),
        (
            "explain_results",
            "Factor bars for the last shortlist: grade, weight, and points.",
            "How was this score computed?",
        ),
        (
            "audit_filters",
            "Count why unscored rows were rejected.",
            "Why were jobs filtered out?",
        ),
        (
            "how_matching",
            "The fixed pipeline explanation: filters, embeddings, rubric, and visa.",
            "How does matching work?",
        ),
    ]


def make_tools(session: ChatSession) -> list[BaseTool]:
    @tool
    def show_profile() -> str:
        """Return the user's structured profile card: name, home city, degree, languages, tracks, queries, and skills.

        Call this for identity questions ("what is my profile?", "what are my skills?").
        """
        card = build_profile_card(session)
        return card.model_dump_json()

    @tool
    def show_search_requirements() -> str:
        """Return this chat's search and scoring setup: locations, remote, tracks, queries, degree, degree fields, weights, and master keywords.

        Call this for search-settings questions ("what are my weights?", "show my master keywords",
        "what are my search requirements?"). Not the identity profile card.
        """
        card = build_search_requirements(session)
        return card.model_dump_json()

    @tool
    def edit_profile(
        add_skills: list[str] | None = None,
        remove_skills: list[str] | None = None,
        add_queries: list[str] | None = None,
        remove_queries: list[str] | None = None,
        name: str | None = None,
        home_city: str | None = None,
        degree: str | None = None,
    ) -> str:
        """Add or remove skills or queries, or set the search city, for this chat.

        Name and degree update the person's profile. Skills, queries, and the search
        city stay in this chat. Does not change the daily digest profile.
        Only pass values the user named. Do not invent skills.
        """
        card = apply_profile_edits(
            session,
            add_skills=add_skills,
            remove_skills=remove_skills,
            add_queries=add_queries,
            remove_queries=remove_queries,
            name=name,
            home_city=home_city,
            degree=degree,
        )
        return card.model_dump_json()

    @tool
    def set_scope(
        locations: list[str] | None = None,
        include_germany_wide: bool | None = None,
        include_remote: bool | None = None,
    ) -> str:
        """Set this chat's search geography: cities, Germany-wide, remote.

        Saves the chat only. Does not change the person's home city or fetch jobs.
        Pass every city the user named. Those cities only: include_germany_wide false
        and include_remote false unless they also asked for Germany-wide or remote.
        Set include_germany_wide true only for an explicit Germany-wide request.
        Set include_remote true only when remote roles from other cities were requested.
        After an existing search, follow with list_scored instead of search_jobs.
        """
        scope = apply_scope(
            session,
            locations=locations,
            include_germany_wide=include_germany_wide,
            include_remote=include_remote,
        )
        return json.dumps(scope, ensure_ascii=False)

    @tool
    def search_jobs(notes: str = "") -> str:
        """Search German job boards for openings matching this person's profile and message.

        Call this only when the user asks for jobs, openings, Werkstudent roles,
        internships, or a ranked shortlist. The app reads the user's message for
        topics, city, and track. Notes are optional extra constraints.
        """
        state = run_search(session, notes)
        overlay = ensure_overlay(session)
        summary = summarize_results(session.last_results, weights=overlay.weights.as_dict())
        if state.get("note"):
            summary.note = str(state["note"])
        payload = {
            **summary.model_dump(),
            "fetched": state.get("fetched") or 0,
            "filtered": state.get("filtered") or 0,
            "kept": state.get("kept") or 0,
            "scored": state.get("scored") or 0,
            "limit": state.get("limit") or DEFAULT_RESULT_LIMIT,
            "status_line": state.get("status_line") or "",
            "cost_usd": state.get("cost_usd") or 0,
            "errors": list(state.get("errors") or []),
            "results": list(session.last_results),
        }
        if state.get("note"):
            payload["note"] = state["note"]
        if session.brief is not None:
            payload["search_brief"] = format_search_brief(session.brief)
            payload["brief"] = session.brief.model_dump()
        return json.dumps(payload, ensure_ascii=False)

    @tool
    def list_scored(city: str = "", track: str = "") -> str:
        """List recently scored jobs from this person's database.

        Shows scored jobs first seen in the last 3 days for the current scope.
        Optional city is a location substring (Germany-wide does not apply).
        Optional track is student or fulltime. Does not ingest or score.
        The user message may raise the card count (default 25).
        """
        user_text = latest_user_text(session)
        limit = display_limit_from_text(user_text)
        rows = list_scored_jobs(
            session,
            city=city or None,
            track=track or None,
            use_overlay_scope=not (city and city.strip()),
            limit=limit,
            recent_days=RECENT_RESULT_DAYS,
        )
        session.last_listed = rows
        overlay = ensure_overlay(session)
        summary = summarize_results(rows, weights=overlay.weights.as_dict())
        payload = {
            **summary.model_dump(),
            "results": rows,
            "city": city,
            "track": track,
            "limit": limit,
            "recent_days": RECENT_RESULT_DAYS,
        }
        return json.dumps(payload, ensure_ascii=False)

    @tool
    def explain_results() -> str:
        """Summarize the last search with per-factor score contributions.

        Includes titles, final scores, each dimension's 0-10 grade, weight share,
        and points, plus master-keyword bump and visa. Does not fetch new jobs.
        """
        overlay = ensure_overlay(session)
        summary = summarize_results(session.last_results, weights=overlay.weights.as_dict())
        payload = summary.model_dump()
        if session.brief is not None:
            payload["search_brief"] = format_search_brief(session.brief)
        return json.dumps(payload, ensure_ascii=False)

    @tool
    def audit_filters() -> str:
        """Count hard-filter rejection reasons in this person's job database."""
        return json.dumps(audit_filter_reasons(session), ensure_ascii=False)

    @tool
    def how_matching() -> str:
        """Explain how this app matches the CV to jobs (embeddings, filters, rubric)."""
        return json.dumps(matching_explanation(session), ensure_ascii=False)

    return [
        show_profile,
        show_search_requirements,
        edit_profile,
        set_scope,
        search_jobs,
        list_scored,
        explain_results,
        audit_filters,
        how_matching,
    ]


def build_agent(session: ChatSession, model: Any | None = None):
    """Compile a ReAct agent bound to this session's tools."""
    from langchain_openai import ChatOpenAI

    tools = make_tools(session)
    if model is None:
        secrets = load_secrets()
        model = ChatOpenAI(
            model=secrets.openai_model,
            temperature=0,
            api_key=secrets.openai_api_key,
        )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="create_react_agent has been moved",
        )
        return create_react_agent(model, tools, prompt=SYSTEM_PROMPT)


def _message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
        return "\n".join(p for p in parts if p)
    return str(content or "")


def parse_turn(session: ChatSession, messages: list[BaseMessage]) -> ChatTurn:
    """Read the latest assistant text and which tool ran last (if any)."""
    last_human = -1
    for index, message in enumerate(messages):
        if isinstance(message, HumanMessage):
            last_human = index
    new = messages[last_human + 1 :] if last_human >= 0 else messages

    tool_name: str | None = None
    for message in new:
        if isinstance(message, ToolMessage) and message.name:
            tool_name = message.name
        elif isinstance(message, AIMessage) and message.tool_calls:
            for call in message.tool_calls:
                name = call.get("name") if isinstance(call, dict) else getattr(call, "name", None)
                if name:
                    tool_name = name

    text = ""
    for message in reversed(new):
        if isinstance(message, AIMessage) and not message.tool_calls:
            text = _message_text(message)
            if text:
                break

    return ChatTurn(text=text, tool_name=tool_name, payload=_tool_payload(session, tool_name))


def _tool_payload(session: ChatSession, tool_name: str | None) -> Any:
    """The structured card the UI draws after a tool runs."""
    if tool_name in ("show_profile", "edit_profile"):
        return session.profile_card.model_dump() if session.profile_card is not None else None
    if tool_name == "show_search_requirements":
        if session.last_requirements is not None:
            return session.last_requirements.model_dump()
        return build_search_requirements(session).model_dump()
    if tool_name == "search_jobs":
        return session.last_state
    if tool_name == "list_scored":
        return {"results": list(session.last_listed), "count": len(session.last_listed)}
    if tool_name == "explain_results":
        overlay = ensure_overlay(session)
        payload = summarize_results(
            session.last_results, weights=overlay.weights.as_dict()
        ).model_dump()
        if session.brief is not None:
            payload["search_brief"] = format_search_brief(session.brief)
        return payload
    if tool_name == "set_scope":
        return session.last_scope
    if tool_name == "how_matching":
        return session.last_matching
    if tool_name == "audit_filters":
        return session.last_audit
    return None


def run_named_tool(session: ChatSession, name: str) -> ChatTurn:
    """Run one chat tool by name. No model call and no invented arguments."""
    chosen = next((tool for tool in make_tools(session) if tool.name == name), None)
    if chosen is None:
        raise KeyError(name)
    chosen.invoke({})
    return ChatTurn(text="", tool_name=name, payload=_tool_payload(session, name))


def format_query_cost(turn: ChatTurn) -> str:
    def tokens(count: int) -> str:
        if count >= 1000:
            text = f"{count / 1000:.1f}k"
            return text.replace(".0k", "k")
        return str(count)

    return (
        f"This query: ${turn.cost_usd:.3f} · "
        f"{tokens(turn.prompt_tokens)} in / {tokens(turn.completion_tokens)} out"
    )


_PROFILE_ASK = re.compile(
    r"\b(my profile|mein profil|my skills|meine f(ä|ae)higkeiten|who am i)\b",
    re.IGNORECASE,
)


def ensure_profile_card(session: ChatSession, user_text: str, turn: ChatTurn) -> ChatTurn:
    """Show the same profile card when the model answers a profile question in prose."""
    if turn.tool_name:
        return turn
    if not _PROFILE_ASK.search(user_text or ""):
        return turn
    card = build_profile_card(session)
    turn.tool_name = "show_profile"
    turn.payload = card.model_dump()
    return turn


def run_turn(
    session: ChatSession,
    user_text: str,
    *,
    model: Any | None = None,
    agent: Any | None = None,
) -> ChatTurn:
    compiled = agent or build_agent(session, model=model)
    session.messages.append(HumanMessage(content=user_text))
    before = llm_mod.USAGE.snapshot()
    callback = _TokenCallback()
    result = compiled.invoke(
        {"messages": session.messages},
        config={"callbacks": [callback]},
    )
    session.messages = list(result["messages"])
    turn = parse_turn(session, session.messages)
    turn.prompt_tokens = llm_mod.USAGE.prompt_tokens - before[0] + callback.prompt_tokens
    turn.completion_tokens = (
        llm_mod.USAGE.completion_tokens - before[1] + callback.completion_tokens
    )
    turn.embed_tokens = llm_mod.USAGE.embed_tokens - before[2]
    turn.cost_usd = llm_mod.estimate_cost_usd(
        turn.prompt_tokens, turn.completion_tokens, turn.embed_tokens
    )
    return ensure_profile_card(session, user_text, turn)
