"""Grade one pasted or fetched posting against a person's CV.

This does not ingest the posting and does not write jobs.db. The morning digest
does not use it.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

from pydantic import BaseModel, Field

from . import llm
from .config import Profile
from .models import Job, RubricScores, Track
from .normalize import fold, keyword_matches
from .score import PROMPT, _asked_line, _degree_prompt_parts, explain_scored, finish_score

MIN_PAGE_CHARS = 200
_SKIP_TAGS = {"script", "style", "noscript", "nav", "footer", "header"}

EXTRACT_PROMPT = """Read this job posting and fill a job profile. Use only the posting.
Leave a field empty when the posting does not state it.
title: the role name.
company: the employer.
locations: each city or region where the job can be done.
employment: full-time, Teilzeit, Werkstudent, Praktikum, or the contract type the posting states.
degree: the required field of study, including alternatives and "oder vergleichbar" when the posting says so.
languages: each language the posting asks for, with the level when stated.
skills: concrete tools, methods, and domain topics the posting asks the candidate to know.
One phrase each. A "z. B." or "e.g." list is one skill: keep the category and the examples in parentheses.
If German and English name the same skill, keep one phrase.
Do not add the job title itself as a skill.

POSTING
---
{description}
---
"""

COMPARE_PROMPT = """Compare the job profile to the CV profile. Return one verdict for every
skill, language, the degree, the employment type, and the locations on the job profile.
item is the job-profile phrase, copied as written. Do not split one phrase into several verdicts.
met is true when the CV shows the same capability, even in other words or the other language.
Datenanalysen, Datenanalyse, Data Analytics, and data analysis are one skill. A CV focused on
Data Science, or one that lists analysis tools such as Python, SQL, pandas, or Tableau, meets them.
A "z. B." or "e.g." list is met when the CV has any one example or a tool of that kind.
A degree line with alternatives or "oder vergleichbar" is met when the CV degree is one of those
fields or a comparable one. Bachelor (IBA) and International Business Administration are
Wirtschaftswissenschaften.
Locations are met when the home city is one of them, or the CV is willing to relocate within Germany.
A named tool the CV does not mention is met false.
Do not add requirements that are not on the job profile.

JOB PROFILE
{job_profile}

CV PROFILE
{cv_profile}

CV TEXT
---
{cv}
---
"""


class JobProfile(BaseModel):
    """What one posting asks for, in the same shape as the CV card."""

    title: str = ""
    company: str = ""
    locations: list[str] = Field(default_factory=list)
    employment: str = ""
    degree: str = ""
    languages: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)


class RequirementVerdict(BaseModel):
    item: str
    met: bool


class ProfileComparison(BaseModel):
    verdicts: list[RequirementVerdict] = Field(default_factory=list)


class _VisibleText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:  # noqa: ANN001
        if tag.lower() in _SKIP_TAGS:
            self._skip += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in _SKIP_TAGS and self._skip:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        text = data.strip()
        if text:
            self.parts.append(text)


def page_text(html: str) -> str:
    """Visible text with scripts, styles, and navigation removed."""
    parser = _VisibleText()
    parser.feed(html or "")
    parser.close()
    return re.sub(r"\s+", " ", " ".join(parser.parts)).strip()


def usable_page_text(html: str) -> str:
    """Posting text, or empty when the page is too short to be a description."""
    text = page_text(html)
    if len(text) < MIN_PAGE_CHARS:
        return ""
    return text


def fetch_posting_text(url: str, timeout: float = 20) -> str:
    """Download a page and return its posting text. Empty when the page has none."""
    import requests

    response = requests.get(
        url,
        timeout=timeout,
        headers={"User-Agent": "job-agent/1.0"},
    )
    response.raise_for_status()
    return usable_page_text(response.text)


def resolve_posting(url: str, pasted: str) -> tuple[str, str]:
    """Text to score, and a note when the link had no description.

    An empty string with an empty note means the user sent neither a link nor text.
    """
    pasted = (pasted or "").strip()
    url = (url or "").strip()
    if not url:
        return pasted, ""
    try:
        fetched = fetch_posting_text(url)
    except Exception:
        fetched = ""
    if fetched:
        return fetched, ""
    if pasted:
        return pasted, "This page did not include a job description. Using the pasted text."
    return "", "This page did not include a job description. Paste the text."


def _title_from(text: str) -> str:
    line = " ".join((text or "").strip().split())
    return line[:120] or "Job posting"


_ANALYSIS = ("data analytics", "data analysis", "datenanalyse", "datenanalysen", "data science")
_BUSINESS = (
    "wirtschaftswissenschaft",
    "betriebswirtschaft",
    "international business",
    "business administration",
    "volkswirtschaft",
)
_QUANT = ("mathematik", "statistik", "informatik", "data science", "wirtschaftsinformatik")


def degree_gloss(degree: str) -> str:
    """Spell out abbreviations the comparison would otherwise miss."""
    folded = fold(degree)
    notes: list[str] = []
    if (
        re.search(r"\biba\b", folded)
        or re.search(r"\bibwl\b", folded)
        or "international business" in folded
    ):
        notes.append(
            "International Business Administration, a business and economics degree (Wirtschaftswissenschaften)"
        )
    if re.search(r"\bbwl\b", folded) or "betriebswirtschaft" in folded:
        notes.append("Betriebswirtschaftslehre, a business degree (Wirtschaftswissenschaften)")
    if re.search(r"\bmba\b", folded) or "master of business administration" in folded:
        notes.append(
            "Master of Business Administration, a business degree (Betriebswirtschaftslehre)"
        )
    if not notes:
        return degree
    return f"{degree} — {'; '.join(notes)}"


def parse_field_list(text: str) -> list[str]:
    """Split a sidebar/textarea value on newlines or commas into trimmed fields."""
    items: list[str] = []
    for line in (text or "").replace(",", "\n").splitlines():
        cleaned = line.strip()
        if cleaned and cleaned not in items:
            items.append(cleaned)
    return items


def person_degree_fields(profile: Profile) -> list[str]:
    """Degree label plus listed fields (deduped). Either alone still works."""
    items: list[str] = []
    seen: set[str] = set()
    for raw in [profile.experience.degree, *profile.experience.degree_fields]:
        text = (raw or "").strip()
        if not text:
            continue
        key = fold(text)
        if key in seen:
            continue
        seen.add(key)
        items.append(text)
    return items


def _gloss_phrases(text: str) -> list[str]:
    plain = degree_gloss(text)
    phrases: list[str] = []
    for part in [text, plain, *re.split(r"[();,—–-]+", plain)]:
        cleaned = part.strip(" .")
        if fold(cleaned) and cleaned not in phrases:
            phrases.append(cleaned)
    return phrases


def fields_align(required: str, held: str) -> bool:
    """True when the two field names are the same field after abbreviations are spelled out."""
    if not fold(required) or not fold(held):
        return False
    required_gloss = fold(degree_gloss(required))
    held_gloss = fold(degree_gloss(held))
    if required_gloss == held_gloss:
        return True
    for phrase in _gloss_phrases(held):
        if len(fold(phrase)) < 4:
            continue
        if keyword_matches(required_gloss, phrase):
            return True
    for phrase in _gloss_phrases(required):
        if len(fold(phrase)) < 4:
            continue
        if keyword_matches(held_gloss, phrase):
            return True
    return False


def degree_field_met(item: str, profile: Profile) -> bool:
    """True when a posting field matches one of this person's degree fields by wording."""
    return any(fields_align(item, held) for held in person_degree_fields(profile))


def _is_analysis(text: str) -> bool:
    folded = fold(text)
    return any(phrase in folded for phrase in _ANALYSIS)


def _family(text: str, terms: tuple[str, ...]) -> bool:
    folded = fold(text)
    return any(term in folded for term in terms)


def degree_covers(required: str, held: str) -> bool:
    """True when the CV degree is the field the posting asks for, or a named alternative."""
    if not fold(required) or not fold(held):
        return False
    held_plain = degree_gloss(held)
    if _family(required, _BUSINESS) and _family(held_plain, _BUSINESS):
        return True
    return _family(required, _QUANT) and _family(held_plain, _QUANT)


def analysis_covered(item: str, profile: Profile) -> bool:
    """Data Analytics and Datenanalysen are the same skill as a Data Science CV."""
    if not _is_analysis(item):
        return False
    blob = " ".join(
        [
            profile.experience.focus or "",
            profile.experience.degree or "",
            " ".join(profile.experience.skills),
        ]
    )
    return _is_analysis(blob)


def location_covered(item: str, job: JobProfile, profile: Profile) -> bool:
    cities = ", ".join(city.strip() for city in job.locations if city.strip())
    if not cities or fold(item) != fold(cities):
        return False
    home = fold(profile.identity.home_city)
    if home and home in fold(cities):
        return True
    return bool(profile.identity.relocate_within_germany)


def cv_profile_text(profile: Profile) -> str:
    """The structured CV card the job profile is compared to."""
    skills = ", ".join(profile.experience.skills)
    other = ", ".join(profile.languages.other)
    return (
        f"name: {profile.identity.name}\n"
        f"home_city: {profile.identity.home_city}\n"
        f"willing_to_relocate_within_germany: {profile.identity.relocate_within_germany}\n"
        f"degree: {degree_gloss(profile.experience.degree)}\n"
        f"focus: {profile.experience.focus}\n"
        f"seniority: {profile.experience.seniority}\n"
        f"german: {profile.languages.german}\n"
        f"english: {profile.languages.english}\n"
        f"other_languages: {other}\n"
        f"skills: {skills}\n"
        f"student_roles: {profile.tracks.student_enabled}\n"
        f"fulltime_roles: {profile.tracks.fulltime_enabled}\n"
    )


def job_requirements(job: JobProfile) -> list[str]:
    """Every phrase on the job profile that the CV is judged against."""
    items = [item.strip() for item in job.skills if item and item.strip()]
    items.extend(item.strip() for item in job.languages if item and item.strip())
    if job.degree.strip():
        items.append(job.degree.strip())
    if job.employment.strip():
        items.append(job.employment.strip())
    if job.locations:
        items.append(", ".join(city.strip() for city in job.locations if city.strip()))
    return items


_EXAMPLE_LIST = re.compile(
    r"\((?P<prefix>z\.\s*B\.|e\.g\.|for example|such as)\s*(?P<body>[^)]*)\)",
    re.IGNORECASE,
)


def _example_parts(body: str) -> list[str]:
    parts = re.split(r"\s*(?:,|/|\boder\b|\bor\b)\s*", body)
    return [part.strip(" -") for part in parts if part.strip(" -")]


def _covered_skills(met: list[str], profile: Profile) -> list[str]:
    """CV tools that already appear in a met line."""
    blob = fold(" ".join(met))
    return [
        skill.strip()
        for skill in profile.experience.skills
        if skill and skill.strip() and keyword_matches(blob, skill)
    ]


def revise_missing_item(item: str, covered: list[str]) -> tuple[str, str]:
    """Drop a tool from a missing line when that tool is already met.

    Returns an action and the text to keep. "drop" removes a line that is only
    that tool. "move" sends a z. B. list to met once every example is covered.
    "keep" is the line with covered examples removed.
    """
    match = _EXAMPLE_LIST.search(item)
    if match is None:
        if any(fold(skill) == fold(item) for skill in covered):
            return "drop", item
        return "keep", item
    parts = _example_parts(match.group("body"))
    if not parts:
        return "keep", item
    kept = [
        part for part in parts if not any(keyword_matches(fold(part), skill) for skill in covered)
    ]
    if not kept:
        return "move", item
    if len(kept) == len(parts):
        return "keep", item
    parenthesis = f"({match.group('prefix')} {', '.join(kept)})"
    return "keep", item[: match.start()] + parenthesis + item[match.end() :]


def drop_covered_examples(
    met: list[str], missing: list[str], profile: Profile
) -> tuple[list[str], list[str]]:
    """A tool named under Met is not repeated inside a Missing example list."""
    covered = _covered_skills(met, profile)
    if not covered:
        return met, missing
    kept_met = list(met)
    kept_missing: list[str] = []
    for item in missing:
        action, text = revise_missing_item(item, covered)
        if action == "move" and text not in kept_met:
            kept_met.append(text)
        elif action == "keep":
            kept_missing.append(text)
    return kept_met, kept_missing


def align_verdicts(
    job: JobProfile, verdicts: list[RequirementVerdict], profile: Profile
) -> tuple[list[str], list[str]]:
    """Met and missing lists. A job skill with no verdict is missing.

    The same skill in German and English is listed once. A Data Science CV meets
    Data Analytics, an IBA degree meets Wirtschaftswissenschaften, and a home city
    on the posting's list meets the location line.
    """

    def flag_for(item: str) -> bool | None:
        folded = fold(item)
        for verdict in verdicts:
            key = fold(verdict.item)
            if not key:
                continue
            if key == folded or key in folded or folded in key:
                return verdict.met
        return None

    met: list[str] = []
    missing: list[str] = []
    seen: set[str] = set()
    for item in job_requirements(job):
        group = "analysis" if _is_analysis(item) else fold(item)
        if group in seen:
            continue
        seen.add(group)
        flag = flag_for(item)
        if (
            flag
            or analysis_covered(item, profile)
            or degree_field_met(item, profile)
            or location_covered(item, job, profile)
        ):
            met.append(item)
        else:
            missing.append(item)
    return drop_covered_examples(met, missing, profile)


def extract_job_profile(description: str) -> JobProfile | None:
    return llm.complete_json(
        EXTRACT_PROMPT.format(description=description[:12000]),
        JobProfile,
        schema_name="job_profile",
        max_tokens=1500,
    )


def compare_profiles(profile: Profile, cv_text: str, job: JobProfile) -> ProfileComparison | None:
    prompt = COMPARE_PROMPT.format(
        job_profile=job.model_dump_json(),
        cv_profile=cv_profile_text(profile),
        cv=(cv_text or "")[:12000],
    )
    return llm.complete_json(
        prompt,
        ProfileComparison,
        schema_name="profile_comparison",
        max_tokens=1500,
    )


def match_posting(
    profile: Profile,
    cv_text: str,
    description: str,
    track: Track,
    url: str = "",
) -> dict:
    """Build a job profile, compare it to the CV profile, then score the posting."""
    job_profile = extract_job_profile(description)
    if job_profile is None:
        return {"error": "Could not read a job profile from this posting."}
    comparison = compare_profiles(profile, cv_text, job_profile)
    verdicts = comparison.verdicts if comparison is not None else []
    met, missing = align_verdicts(job_profile, verdicts, profile)

    degree_line, degree_dimension = _degree_prompt_parts(profile)
    job = Job(
        source="manual",
        source_id="one",
        title=job_profile.title.strip() or _title_from(description),
        company=job_profile.company.strip() or None,
        location=", ".join(job_profile.locations) or None,
        url=url or None,
        description=description,
    )
    prompt = PROMPT.format(
        seniority=profile.experience.seniority,
        years=profile.experience.years_relevant,
        german=profile.languages.german,
        english=profile.languages.english,
        home_city=profile.identity.home_city,
        relocate="yes" if profile.identity.relocate_within_germany else "no",
        graduation=profile.experience.graduation_date.isoformat(),
        focus=profile.experience.focus,
        asked_line=_asked_line(""),
        degree_line=degree_line,
        degree_dimension=degree_dimension,
        needs_sponsorship="yes" if profile.visa.needs_sponsorship else "no",
        cv=cv_text,
        track=track.value,
        title=job.title,
        company=job.company or "unknown",
        location=job.location or "unknown",
        verguetung="none stated",
        description=description[:12000],
    )
    rubric = llm.complete_json(prompt, RubricScores, schema_name="job_fit")
    if rubric is None:
        return {
            "error": "Scoring failed.",
            "job": job_profile.model_dump(),
            "met": met,
            "missing": missing,
        }
    scored = finish_score(job, track, profile, rubric)
    explained = explain_scored(scored, profile.weights.as_dict())
    return {
        "title": job.title,
        "job": job_profile.model_dump(),
        "score": scored.score,
        "reason": rubric.reason,
        "met": met,
        "missing": missing,
        "master_keyword": scored.master_keyword,
        "visa_state": scored.visa.state if scored.visa else "",
        "visa_reason": scored.visa.reason if scored.visa else "",
        "factors": explained["factors"],
        "weighted_fit": explained["weighted_fit"],
        "master_bump": explained["master_bump"],
        "blockers": explained["blockers"],
        "blocker_cap_applied": explained["blocker_cap_applied"],
        "visa_multiplier": explained["visa_multiplier"],
        "visa_cap": explained["visa_cap"],
        "url": url,
        "error": "",
    }
