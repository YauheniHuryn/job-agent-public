"""Turn a CV plus chat notes into a SearchBrief, then overlay it on a Profile.

The profiler is the only new LLM role in the interactive path. Retrieval and
judging stay in the existing pipeline.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from .config import Profile
from .normalize import fold

_NOT_A_CITY = {
    "germany",
    "deutschland",
    "the",
    "a",
    "an",
    "my",
    "your",
    "other",
    "remote",
    "general",
    "this",
}
_GERMANY_WIDE = re.compile(
    r"germany[-\s]?wide|anywhere in germany|whole germany|\bin germany\b|"
    r"deutschlandweit|ganz deutschland|bundesweit",
    re.IGNORECASE,
)
_STUDENT_TRACK = re.compile(
    r"\b(?:werkstudent\w*|praktik\w*|internships?|student\w*)\b",
    re.IGNORECASE,
)
_FULLTIME_TRACK = re.compile(r"\b(?:full[-\s]?time|vollzeit)\b", re.IGNORECASE)
_TOPIC_STOP = {
    "find",
    "me",
    "jobs",
    "job",
    "openings",
    "opening",
    "please",
    "show",
    "search",
    "for",
    "some",
    "which",
    "contain",
    "containing",
    "something",
    "about",
    "related",
    "student",
    "students",
    "werkstudent",
    "praktikum",
    "internship",
    "internships",
    "full",
    "time",
    "fulltime",
    "vollzeit",
    "only",
    "just",
    "can",
    "whole",
    "germany",
    "deutschland",
    "wide",
    "anywhere",
    "remote",
    "not",
    "necessary",
    "across",
    "and",
    "with",
    "your",
    "roles",
    "role",
    "from",
    "that",
    "this",
}
_REMOTE = re.compile(
    r"include remote|including remote|remote from other|remote too|"
    r"also remote|remote is fine|remote jobs|remote roles|remote work|"
    r"home\s*office",
    re.IGNORECASE,
)
_CONJ = r"(?:and|or|und|oder)"
# A city token is one word. Conjunctions and "in" stay out so "Berlin and Hamburg"
# and "Berlin and in Hamburg" both keep every city.
_CITY_WORD = (
    r"(?!(?:and|or|und|oder|in|the|a|an|jobs?|openings?|please)\b)"
    r"[A-Za-zÄÖÜäöüß][\wÄÖÜäöüß-]*"
)
_CITY_SEP = rf"(?:\s*,\s*(?:{_CONJ}\s+)?|\s+{_CONJ}\s+)"
_CITY_LIST = re.compile(
    rf"\b(?:only|just|restrict\s+to|in)\s+({_CITY_WORD}(?:{_CITY_SEP}{_CITY_WORD})*)",
    re.IGNORECASE,
)
_CITY_SPLIT = re.compile(rf"\s*(?:,|\b{_CONJ}\b)\s*", re.IGNORECASE)


class SearchBrief(BaseModel):
    """What the user wants this search to cover. Every field is optional."""

    name: str | None = None
    home_city: str | None = None
    degree: str | None = None
    # Fields that degree stands for. Empty when this brief did not read a CV degree.
    degree_fields: list[str] = Field(default_factory=list)
    focus: str | None = None
    seniority: str | None = None
    years_relevant: float | None = None
    student_enabled: bool | None = None
    fulltime_enabled: bool | None = None
    needs_sponsorship: bool | None = None
    relocate_within_germany: bool | None = None
    fulltime_queries: list[str] = Field(default_factory=list)
    student_queries: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    include_germany_wide: bool | None = None
    include_remote: bool | None = None
    # Subject phrases from this message ("gentrification", "real estate research").
    # Empty means the user did not name a new subject.
    topics: list[str] = Field(default_factory=list)
    # The user's own words for this search. Empty when this brief is not a chat search.
    request: str = ""
    extra_notes: str = ""


PROFILER_PROMPT = """Extract a German job-search brief from the CV and the user's notes.
Fill only what is supported by the text. Leave fields null or empty rather than guessing.
Queries should be short job-title searches a board can match, taken from the CV's
actual roles (for example "Kellnerin", "Servicekraft", "Data Analyst"), at most 8
full-time and 8 student queries. Put the field of study in degree, not in every query.
If they are still studying, student_queries are Werkstudent or Praktikum plus that
occupation ("Werkstudent Service", "Praktikum Archiv"), and fulltime_queries are the
occupations themselves.
Set focus to their line of work in a few words (for example "gastronomy" or
"data analysis"). Do not leave focus as a field copied from an unrelated example.
If the user names a city, put it in home_city and locations.
If they name a field of study (Studiengang such as Betriebswirtschaftslehre, Informatik),
put it in degree. Put the fields that degree stands for into degree_fields, in the CV's
own words (Wirtschaftswissenschaften, Maschinenbau, Informatik). One field each. Leave
degree_fields empty when the CV names no field.
If they say they only want internships / Werkstudent / Praktikum, set student_enabled true
and fulltime_enabled false (and the reverse for only full-time).
Every named city is in scope, and no other city is. Set locations to each city
the notes name, include_germany_wide false, and include_remote false. Do this for
"jobs in Leipzig" and for "jobs in Berlin and Hamburg", as well as "only Leipzig".
Set include_germany_wide true only when the notes explicitly say anywhere in Germany,
germany-wide, whole germany, deutschlandweit, or bundesweit. That does not turn remote on.
Set include_remote true only when the notes explicitly include remote work from other
cities (for example "remote from other cities can be included"). That does not turn
Germany-wide on.
If the notes do not mention a city, Germany-wide, or remote, leave locations empty and
both flags null.
The block labeled "User message" is the assignment. Copy every subject the user
named into topics, including phrases that are not job titles (gentrification,
real estate research). Do not drop them and do not replace them with the locked
query list. Leave fulltime_queries and student_queries empty unless this message
names new job titles.
If the user message does not name a city, Germany-wide, or remote, leave locations
empty and both flags null. Do not copy a locked city into locations.
If the user message does not name Werkstudent, Praktikum, student, or full-time,
leave student_enabled and fulltime_enabled null. The sidebar ticks decide then.
If the user message names only one of those, set that track true and the other false.
If the notes contain a "User-locked profile" block, copy name, home_city, and degree.
Do not copy its query list or its city over the user message.

CV:
---
{cv}
---

User notes:
---
{chat}
---
"""


def _cities_from_notes(text: str) -> list[str]:
    """Every city after in / only / just / restrict to. First spelling wins."""
    found: list[str] = []
    seen: set[str] = set()
    for match in _CITY_LIST.finditer(text or ""):
        for part in _CITY_SPLIT.split(match.group(1)):
            name = part.strip()
            if not name or name.lower() in _NOT_A_CITY:
                continue
            label = name[:1].upper() + name[1:]
            key = fold(label)
            if key in seen:
                continue
            seen.add(key)
            found.append(label)
    return found


def geography_from_notes(text: str) -> SearchBrief:
    """Cities, Germany-wide, and remote flags stated in the text. No LLM.

    Named cities turn both flags off unless the same text explicitly asks
    for Germany-wide or for remote roles from other cities.
    """
    raw = text or ""
    wide = bool(_GERMANY_WIDE.search(raw))
    remote = bool(_REMOTE.search(raw))
    cities = _cities_from_notes(raw)
    brief = SearchBrief()
    if cities:
        brief.locations = cities
        brief.include_germany_wide = wide
        brief.include_remote = remote
    elif wide:
        brief.include_germany_wide = True
    elif remote:
        brief.include_remote = True
    return brief


def tracks_from_text(text: str) -> tuple[bool | None, bool | None]:
    """Student and full-time flags named in this message.

    ``(None, None)`` means the message did not name a track, so the sidebar ticks stand.
    Naming only one track turns the other off for this search.
    """
    raw = text or ""
    student = bool(_STUDENT_TRACK.search(raw))
    fulltime = bool(_FULLTIME_TRACK.search(raw))
    if student and fulltime:
        return True, True
    if student:
        return True, False
    if fulltime:
        return False, True
    return None, None


def topic_phrases(text: str) -> list[str]:
    """Subject phrases the user named after about / contain / regarding.

    A plain "jobs in Leipzig" has no subject list, so this returns nothing and
    the standing keywords stay.
    """
    raw = text or ""
    match = re.search(
        r"(?:about|contain(?:ing)?|regarding|zum thema|(?:with|wirt)\s+words|keywords?)\s*:?\s*(.+)",
        raw,
        re.IGNORECASE,
    )
    if not match:
        return []
    body = match.group(1)
    body = re.split(
        r"\b(?:can be|not necessary|germany-wide|whole germany|anywhere in germany)\b",
        body,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    cities = {fold(city) for city in geography_from_notes(raw).locations}
    kept: list[str] = []
    seen: set[str] = set()
    for part in re.split(r"[,;/]|\band\b", body):
        words = re.findall(r"[A-Za-zÄÖÜäöüß][\wÄÖÜäöüß-]*", part)
        content = [
            word
            for word in words
            if fold(word) not in _TOPIC_STOP and fold(word) not in cities and len(fold(word)) > 2
        ]
        if not content:
            continue
        phrase = " ".join(content)
        folded = fold(phrase)
        if folded in seen:
            continue
        seen.add(folded)
        kept.append(phrase)
        if len(kept) >= 8:
            break
    return kept


def topic_keywords(topics: list[str]) -> list[str]:
    """Phrases, plus the longer words inside them. Short glue words are left out."""
    keys: list[str] = []
    seen: set[str] = set()
    for phrase in topics:
        text = phrase.strip()
        if not text:
            continue
        folded = fold(text)
        if folded and folded not in seen:
            seen.add(folded)
            keys.append(text)
        for word in text.split():
            if len(fold(word)) < 6 or fold(word) in seen:
                continue
            seen.add(fold(word))
            keys.append(word)
    return keys


def bind_user_request(brief: SearchBrief, user_text: str) -> SearchBrief:
    """Keep this message's topics, track, and geography. Do not fill gaps from an older search."""
    text = (user_text or "").strip()
    brief.request = text
    merged: list[str] = []
    seen: set[str] = set()
    geo = geography_from_notes(text)
    cities = {fold(city) for city in geo.locations}
    user_folded = fold(text)
    for phrase in list(brief.topics) + topic_phrases(text):
        cleaned = phrase.strip()
        folded = fold(cleaned)
        if (
            not cleaned
            or not folded
            or folded in seen
            or folded in cities
            or folded in _TOPIC_STOP
            or folded not in user_folded
        ):
            continue
        seen.add(folded)
        merged.append(cleaned)
    brief.topics = merged[:8]
    # Standing title queries stay on the profile. This message only adds its topics.
    brief.fulltime_queries = []
    brief.student_queries = []

    student, fulltime = tracks_from_text(text)
    brief.student_enabled = student
    brief.fulltime_enabled = fulltime

    if geo.locations or geo.include_germany_wide is not None or geo.include_remote is not None:
        brief.locations = list(geo.locations)
        brief.include_germany_wide = geo.include_germany_wide
        brief.include_remote = geo.include_remote
    else:
        brief.locations = []
        brief.include_germany_wide = None
        brief.include_remote = None
    return brief


def format_search_brief(brief: SearchBrief | dict) -> str:
    """One readable block of what this search was told to find."""
    data = brief if isinstance(brief, dict) else brief.model_dump()
    lines: list[str] = []
    request = (data.get("request") or "").strip()
    if request:
        lines.append(request)
    topics = [item for item in data.get("topics") or [] if str(item).strip()]
    if topics:
        lines.append("Topics: " + ", ".join(topics))
    places: list[str] = []
    if data.get("locations"):
        places.append(", ".join(data["locations"]))
    if data.get("include_germany_wide") is True:
        places.append("Germany-wide")
    elif data.get("include_germany_wide") is False:
        places.append("not Germany-wide")
    if data.get("include_remote") is True:
        places.append("remote from other cities")
    elif data.get("include_remote") is False:
        places.append("no remote")
    lines.append("Place: " + (", ".join(places) if places else "sidebar / saved profile"))
    student = data.get("student_enabled")
    fulltime = data.get("fulltime_enabled")
    if student is None and fulltime is None:
        lines.append("Tracks: sidebar")
    else:
        chosen = []
        if student:
            chosen.append("student")
        if fulltime:
            chosen.append("full-time")
        lines.append("Tracks: " + (", ".join(chosen) if chosen else "none"))
    return "\n".join(lines)


def user_message_from(messages: list[str]) -> str:
    """The assignment text. Prefers a labeled User message, else the latest plain note."""
    labeled = ""
    for message in messages:
        text = message or ""
        if text.startswith("User message:"):
            labeled = text.split("\n", 1)[1].strip() if "\n" in text else ""
    if labeled:
        return labeled
    for message in reversed(messages):
        text = (message or "").strip()
        if not text or text.startswith("User-locked profile"):
            continue
        if text.startswith("Include student roles") or text.startswith("Tool notes:"):
            continue
        return text
    return ""


def extract_brief(cv_text: str, messages: list[str]) -> SearchBrief:
    """Structured JSON call. Falls back to an empty brief."""
    from .config import load_secrets
    from .llm import complete_json

    secrets = load_secrets()
    if not secrets.has_openai:
        return SearchBrief(extra_notes="No OPENAI_API_KEY; using the base profile as-is.")

    chat = "\n".join(m for m in messages if m.strip()) or "(none)"
    result = complete_json(
        PROFILER_PROMPT.format(cv=cv_text[:8000], chat=chat[:4000]),
        SearchBrief,
        schema_name="search_brief",
        max_tokens=1200,
    )
    return result if isinstance(result, SearchBrief) else SearchBrief()


# Personality lines and language names. They are not search keywords.
_SOFT_SKILLS = {
    "motivation",
    "flexibilitat",
    "zuverlassigkeit",
    "anpassungsfahigkeit",
    "kreativitat",
    "teamarbeit",
    "teamfahigkeit",
    "interkulturelle kompetenzen",
    "sprachliche kompetenzen",
    "kommunikationsfahigkeit",
    "belastbarkeit",
    "englisch",
    "deutsch",
    "polnisch",
    "english",
    "german",
    "polish",
    "french",
    "franzosisch",
}
_KEYWORD_STOP = {
    "und",
    "and",
    "the",
    "mit",
    "fur",
    "fuer",
    "von",
    "vom",
    "im",
    "in",
    "der",
    "die",
    "das",
    "of",
    "for",
    "with",
    "oder",
}


def concrete_skills(skills: list[str], limit: int = 12) -> list[str]:
    """Occupational skills only. Drops personality lines and language names."""
    kept: list[str] = []
    seen: set[str] = set()
    for skill in skills:
        text = (skill or "").strip()
        folded = fold(text)
        if not folded or folded in _SOFT_SKILLS or folded in seen or len(folded) < 3:
            continue
        seen.add(folded)
        kept.append(text)
        if len(kept) >= limit:
            break
    return kept


def search_keywords(
    queries: list[str],
    degree: str = "",
    skills: list[str] | None = None,
    limit: int = 24,
) -> list[str]:
    """Words a posting must match for this person. Empty when the CV gave us nothing."""
    keys: list[str] = []
    seen: set[str] = set()

    def add(word: str) -> None:
        text = word.strip()
        folded = fold(text)
        if len(folded) < 4 or folded in _KEYWORD_STOP or folded in _SOFT_SKILLS or folded in seen:
            return
        seen.add(folded)
        keys.append(text)
        if folded.endswith("in") and len(folded) > 6:
            stem = folded[:-2]
            if len(stem) >= 5 and stem not in seen:
                seen.add(stem)
                keys.append(text[:-2] if text.lower().endswith("in") else stem)

    sources = list(queries)
    if degree.strip():
        sources.append(degree)
    sources.extend(skills or [])
    for source in sources:
        for word in re.split(r"[^\wÄÖÜäöüß]+", source or ""):
            add(word)
            if len(keys) >= limit:
                return keys
    return keys


def apply_brief(base: Profile, brief: SearchBrief) -> Profile:
    """Copy `base` and overlay anything the profiler actually filled in."""
    overlay = base.model_copy(deep=True)
    if brief.name:
        overlay.identity.name = brief.name
    if brief.home_city:
        overlay.identity.home_city = brief.home_city
        if not brief.locations:
            overlay.search.locations = [brief.home_city]
    if brief.locations:
        overlay.search.locations = list(brief.locations)
    if brief.degree:
        overlay.experience.degree = brief.degree
    if brief.degree_fields:
        overlay.experience.degree_fields = [
            field.strip() for field in brief.degree_fields if field and field.strip()
        ]
    if brief.focus:
        overlay.experience.focus = brief.focus
    if brief.seniority:
        overlay.experience.seniority = brief.seniority
    if brief.years_relevant is not None:
        overlay.experience.years_relevant = brief.years_relevant
    if brief.student_enabled is not None:
        overlay.tracks.student_enabled = brief.student_enabled
    if brief.fulltime_enabled is not None:
        overlay.tracks.fulltime_enabled = brief.fulltime_enabled
    if brief.needs_sponsorship is not None:
        overlay.visa.needs_sponsorship = brief.needs_sponsorship
    if brief.relocate_within_germany is not None:
        overlay.identity.relocate_within_germany = brief.relocate_within_germany
    if brief.fulltime_queries:
        overlay.search.fulltime_queries = list(brief.fulltime_queries)
    if brief.student_queries:
        overlay.search.student_queries = list(brief.student_queries)
    named_city = bool(brief.locations or brief.home_city)
    if brief.include_germany_wide is not None:
        overlay.search.include_germany_wide = brief.include_germany_wide
    elif named_city:
        overlay.search.include_germany_wide = False
    if brief.include_remote is not None:
        overlay.search.include_remote = brief.include_remote
    elif named_city:
        overlay.search.include_remote = False
    topics = [item.strip() for item in brief.topics if item and item.strip()]
    if topics:
        if overlay.tracks.fulltime_enabled:
            overlay.search.fulltime_queries = _merge_queries(
                overlay.search.fulltime_queries, topics
            )
        if overlay.tracks.student_enabled:
            overlay.search.student_queries = _merge_queries(overlay.search.student_queries, topics)
        keys = topic_keywords(topics)
        if keys:
            overlay.filters.require_keyword_any = keys
        overlay.experience.focus = ", ".join(topics[:4])
    return overlay


def _merge_queries(current: list[str], extra: list[str]) -> list[str]:
    seen = {item.strip().lower() for item in current}
    out = list(current)
    for item in extra:
        text = item.strip()
        if not text or text.lower() in seen:
            continue
        out.append(text)
        seen.add(text.lower())
    return out
