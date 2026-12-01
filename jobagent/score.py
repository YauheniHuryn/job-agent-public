"""LLM rubric scoring.

The model emits 0-10 grades plus the posting's required fields and tools.
Python replaces the skills and degree grades from those lists, then applies
the weights. Sub-scores are persisted, and `jobagent rescore` recomputes fit
from them without a new model call.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from datetime import datetime, timedelta
from typing import Any

from . import db, llm, visa
from .config import Profile
from .models import Job, RubricScores, ScoredJob, Track
from .normalize import fold, keyword_matches

log = logging.getLogger(__name__)

MASTER_BUMP = 10.0

PROMPT = """You are grading how well one candidate fits one job posting. Be strict and
concrete. Score each dimension 0-10, where 5 means "adequate but unremarkable".

CANDIDATE
Seniority: {seniority}, about {years} years of relevant experience.
German: {german}. English: {english}.
Based in {home_city}. Willing to relocate within Germany: {relocate}.
Enrolled as a student until {graduation}, so requirements to be currently enrolled, or to
supply a university internship agreement, are satisfied and are not disqualifiers.
Focus areas: {focus}.
{asked_line}{degree_line}Needs Blue Card visa sponsorship for full-time work: {needs_sponsorship}.

CV
---
{cv}
---

JOB POSTING
Track: {track}
Title: {title}
Employer: {company}
Location: {location}
Stated pay information: {verguetung}
---
{description}
---

Score these dimensions:
- skills: overlap between the candidate's concrete technical skills and what the posting requires.
  This number is kept only when required_skills is empty. When that list is present, Python
  replaces it with the share of those tools the CV covers.
- seniority: whether the required experience level matches. Score low if it demands
  substantially more experience than the candidate has, and also low if it is far below them.
- domain: how close the subject matter is to the candidate's focus areas and, when
  present, to the request in "The user asked for". Score low when the work is a different
  practice from the candidate's focus, even if the posting mentions a shared word such as
  Data Analysis.
{degree_dimension}- language: how well the candidate's German and English cover the posting's language demands.
  Both are C1, so score high unless the posting needs native or C2 German, or a language
  the candidate lacks.
- location: 10 for {home_city} or fully remote, around 6 for elsewhere in Germany that would
  need relocation, 0 for outside Germany.

Also extract, strictly from the posting text, without guessing:
- required_degree_fields: each field of study the posting requires (Studiengang, Studienrichtung),
  including every named alternative. Empty when the posting names no field. Do not add
  "oder vergleichbar" as its own item.
- required_skills: concrete tools and subjects the posting requires. One phrase each. Leave
  out soft traits such as Teamfähigkeit, Arbeitsweise, and communication. Empty when the
  posting names none.
- disqualifiers: ONLY formal blockers that an otherwise strong application cannot overcome,
  such as a required professional licence or state exam the candidate lacks (Approbation,
  Wirtschaftspruefer, teaching qualification), mandatory German citizenship, civil-servant
  status or security clearance, a required driving licence where driving is the job, or a
  required certification that takes years to obtain. Empty list if none.
  NEVER list the following, because they are already measured by the sub-scores above and
  listing them twice destroys the ranking:
    * any number of years of experience, "mehrjaehrig", "langjaehrig", "senior"
    * a required or missing technical skill, tool or framework
    * a required language level
    * anything phrased as desirable rather than required ("wuenschenswert", "von Vorteil",
      "idealerweise", "nice to have", "preferred", "a plus")
  If the candidate falls short on one of those, lower the relevant sub-score instead.
- requires_eu_citizenship_or_permit: true only if the posting explicitly requires EU
  citizenship, an existing work permit, security clearance, or civil servant status.
- mentions_visa_sponsorship: true only if it explicitly offers visa, Blue Card or relocation support.
- german_level_required: the stated level such as "C1", "native", or null if unstated.
- min_years_experience: the smallest stated number of years, or null if unstated.
- salary_eur_year: gross ANNUAL salary in EUR if a figure or range is stated (use the lower
  bound; multiply monthly figures by 12), else null. Do not infer from the pay scale.
- reason: one sentence, under 20 words, explaining the overall verdict.
"""


def _degree_prompt_parts(profile: Profile) -> tuple[str, str]:
    degree = (profile.experience.degree or "").strip()
    if not degree or not profile.weights.degree:
        return "", ""
    line = f"Field of study: {degree}.\n"
    dimension = (
        f"- degree: 10 when the posting does not require a specific field of study "
        f"(Studiengang, Studienrichtung). When it names fields, copy each one into "
        f"required_degree_fields and set degree to 0. Python replaces that 0 from the "
        f"list and from {degree}. A different discipline is not a 10.\n"
    )
    return line, dimension


def matched_master_keyword(job: Job, profile: Profile) -> str:
    """The first master keyword that appears in the posting. Empty when none do."""
    haystack = fold(f"{job.title}\n{job.description}")
    for word in profile.filters.master_keywords:
        if keyword_matches(haystack, word):
            return word.strip()
    return ""


_SOFT_SKILL = re.compile(
    r"\b(teamf(ä|ae|a)higkeit|teamwork|teamplayer|kommunikation|"
    r"kommunikationsf(ä|ae|a)higkeit|arbeitsweise|organisationsf(ä|ae|a)higkeit|"
    r"soft skills?)\b",
    re.IGNORECASE,
)


def _concrete_skills(items: list[str]) -> list[str]:
    kept: list[str] = []
    for item in items:
        text = (item or "").strip()
        if text and not _SOFT_SKILL.search(text):
            kept.append(text)
    return kept


FIELD_COSINE_CLOSE = 0.82
FIELD_COSINE_NEAR = 0.70


def _field_band(value: float) -> int:
    if value >= FIELD_COSINE_CLOSE:
        return 8
    if value >= FIELD_COSINE_NEAR:
        return 5
    return 2


def _best_field_cosine(required: list[str], held: list[str]) -> float | None:
    """Highest cosine between spelled-out posting fields and this person's fields."""
    from . import llm
    from .embed import cosine
    from .match import degree_gloss

    texts = [degree_gloss(item) for item in required] + [degree_gloss(item) for item in held]
    vectors = llm.embed(texts)
    if not vectors or len(vectors) != len(texts):
        return None
    import numpy as np

    arrays = [np.asarray(vector, dtype=float) for vector in vectors]
    req_count = len(required)
    best = 0.0
    for index in range(req_count):
        for held_index in range(len(held)):
            best = max(best, cosine(arrays[index], arrays[req_count + held_index]))
    return best


def degree_grade(fields: list[str], profile: Profile) -> int | None:
    """10 when a posting field matches this person, otherwise 8, 5, or 2 from the field cosine.

    An empty posting list leaves the model's grade. An exact wording match does not
    call the embedder. The job-versus-CV cosine is a different number and is not used.
    """
    listed = [field.strip() for field in fields if field and field.strip()]
    if not listed:
        return None
    from .match import degree_field_met, person_degree_fields

    held = person_degree_fields(profile)
    if not held:
        return 2
    if any(degree_field_met(field, profile) for field in listed):
        return 10
    value = _best_field_cosine(listed, held)
    if value is None:
        # Embed failure is not a field mismatch; keep the model's grade.
        return None
    return _field_band(value)


def skill_coverage_grade(required: list[str], profile: Profile) -> int | None:
    """Share of concrete required tools the CV covers, on a 0-10 scale.

    An empty list, or a list of only soft traits, leaves the model's grade.
    """
    items = _concrete_skills(required)
    if not items:
        return None
    from .match import analysis_covered

    blob = fold(" ".join(profile.experience.skills))
    covered = 0
    for item in items:
        folded_item = fold(item)
        if analysis_covered(item, profile) or keyword_matches(blob, item):
            covered += 1
            continue
        if any(keyword_matches(folded_item, skill) for skill in profile.experience.skills):
            covered += 1
    return int(round(10 * covered / len(items)))


def apply_extracted_grades(rubric: RubricScores, profile: Profile) -> RubricScores:
    """Replace skills and degree when the model listed facts to score from."""
    degree = degree_grade(rubric.required_degree_fields, profile)
    if degree is not None:
        rubric.degree = degree
    skills = skill_coverage_grade(rubric.required_skills, profile)
    if skills is not None:
        rubric.skills = skills
    return rubric


def _grade_word(value: int | None, high: str, mid: str, low: str) -> str:
    if value is None:
        return mid
    if value >= 8:
        return high
    if value <= 3:
        return low
    return mid


def build_score_reason(
    rubric: RubricScores,
    *,
    master_keyword: str = "",
    incomplete_extract: bool = False,
) -> str:
    """One short sentence that matches the Python grades, not the model's draft."""
    if incomplete_extract:
        return "Requirements not extracted; grades are model-only."
    blockers = rubric.hard_blockers()
    if blockers:
        return f"Formal blocker: {blockers[0][:80]}"
    parts: list[str] = []
    parts.append(
        _grade_word(
            rubric.skills, "strong skill overlap", "partial skill overlap", "weak skill overlap"
        )
    )
    if rubric.degree is not None:
        parts.append(
            _grade_word(rubric.degree, "aligned degree", "partial degree fit", "degree mismatch")
        )
    parts.append(
        _grade_word(rubric.location, "good location", "relocation needed", "poor location fit")
    )
    if master_keyword:
        parts.append(f"master keyword {master_keyword}")
    text = "; ".join(parts) + "."
    return text[:160]


def score_factor_breakdown(rubric: RubricScores, weights: dict[str, float]) -> list[dict[str, Any]]:
    """Per-dimension grade, renormalized weight, and points toward weighted fit.

    Same active-weight rules as ``RubricScores.weighted``. Points sum to the
    pre-bump fit (before master keyword, blockers, and visa).
    """
    grades: dict[str, int] = {
        "skills": rubric.skills,
        "seniority": rubric.seniority,
        "domain": rubric.domain,
        "language": rubric.language,
        "location": rubric.location,
    }
    active = {name: float(weights[name]) for name in weights if name in grades}
    if "degree" in weights and rubric.degree is not None:
        grades["degree"] = rubric.degree
        active["degree"] = float(weights["degree"])
    total = sum(active.values())
    if total <= 0:
        return []
    factors: list[dict[str, Any]] = []
    for name, weight in active.items():
        share = weight / total
        grade = grades[name]
        factors.append(
            {
                "name": name,
                "grade": grade,
                "weight": round(share, 4),
                "points": round(10.0 * share * grade, 2),
            }
        )
    return factors


def explain_scored(scored: ScoredJob, weights: dict[str, float]) -> dict[str, Any]:
    """Structured score story for explain_results / serialized cards."""
    rubric = scored.rubric
    factors = score_factor_breakdown(rubric, weights) if rubric else []
    weighted_fit = round(sum(float(f["points"]) for f in factors), 2)
    matched = scored.master_keyword or ""
    master_bump = MASTER_BUMP if matched else 0.0
    blockers = rubric.hard_blockers() if rubric else []
    visa_v = scored.visa
    return {
        "weighted_fit": weighted_fit,
        "factors": factors,
        "master_keyword": matched,
        "master_bump": master_bump,
        "blockers": blockers,
        "blocker_cap_applied": bool(blockers),
        "fit_raw": scored.fit_raw,
        "score": scored.score,
        "visa_state": visa_v.state if visa_v else "",
        "visa_reason": visa_v.reason if visa_v else "",
        "visa_multiplier": visa_v.multiplier if visa_v else 1.0,
        "visa_cap": visa_v.cap if visa_v else None,
        "reason": rubric.reason if rubric else "",
    }


def finish_score(
    job: Job,
    track: Track,
    profile: Profile,
    rubric: RubricScores,
    cosine: float | None = None,
    *,
    incomplete_extract: bool = False,
) -> ScoredJob:
    """Weights, one master-keyword bump, the blocker cap, then the visa gate."""
    apply_extracted_grades(rubric, profile)
    fit = rubric.weighted(profile.weights.as_dict())
    matched = matched_master_keyword(job, profile)
    if matched:
        fit = min(100.0, fit + MASTER_BUMP)
    if rubric.hard_blockers():
        fit = min(fit, float(profile.scoring.disqualifier_cap))
    rubric.reason = build_score_reason(
        rubric, master_keyword=matched, incomplete_extract=incomplete_extract
    )
    verdict = visa.assess(job, track, profile, rubric)
    final = visa.apply_verdict(fit, verdict)
    return ScoredJob(
        job=job,
        track=track,
        cosine=cosine,
        rubric=rubric,
        fit_raw=round(fit, 1),
        visa=verdict,
        score=final,
        scored_at=datetime.now(),
        master_keyword=matched,
    )


def _asked_line(asked: str) -> str:
    text = (asked or "").strip()
    if not text:
        return ""
    return (
        f"The user asked for: {text[:500]}. "
        "Score domain by how well the posting matches that request, not only the focus areas.\n"
    )


def _extraction_incomplete(rubric: RubricScores, description: str) -> bool:
    """True when a non-trivial posting came back with no field or tool lists."""
    if len((description or "").strip()) < 200:
        return False
    return not rubric.required_degree_fields and not rubric.required_skills


def score_job(
    job: Job,
    track: Track,
    profile: Profile,
    cv_text: str,
    cosine: float | None = None,
    asked: str = "",
) -> ScoredJob | None:
    """One rubric call plus the visa gate. Returns None when the LLM is unavailable."""
    degree_line, degree_dimension = _degree_prompt_parts(profile)
    description = job.description[: profile.scoring.description_char_limit]
    prompt = PROMPT.format(
        seniority=profile.experience.seniority,
        years=profile.experience.years_relevant,
        german=profile.languages.german,
        english=profile.languages.english,
        home_city=profile.identity.home_city,
        relocate="yes" if profile.identity.relocate_within_germany else "no",
        graduation=profile.experience.graduation_date.isoformat(),
        focus=profile.experience.focus,
        asked_line=_asked_line(asked),
        degree_line=degree_line,
        degree_dimension=degree_dimension,
        needs_sponsorship="yes" if profile.visa.needs_sponsorship else "no",
        cv=cv_text,
        track=track.value,
        title=job.title,
        company=job.company or "unknown",
        location=job.location or ("remote" if job.remote else "unknown"),
        verguetung=job.extra.get("verguetung") or "none stated",
        description=description,
    )

    rubric = llm.complete_json(prompt, RubricScores, schema_name="job_fit")
    if rubric is None:
        return None
    incomplete = _extraction_incomplete(rubric, description)
    if incomplete:
        retry = llm.complete_json(prompt, RubricScores, schema_name="job_fit")
        if retry is not None:
            rubric = retry
            incomplete = _extraction_incomplete(rubric, description)
    scored = finish_score(job, track, profile, rubric, cosine=cosine, incomplete_extract=incomplete)
    return scored


def recompute(scored: ScoredJob, profile: Profile) -> ScoredJob:
    """Re-apply weights and the visa gate to stored sub-scores. No tokens spent."""
    if scored.rubric is None:
        return scored
    updated = finish_score(scored.job, scored.track, profile, scored.rubric, cosine=scored.cosine)
    scored.fit_raw = updated.fit_raw
    scored.visa = updated.visa
    scored.score = updated.score
    scored.master_keyword = updated.master_keyword
    if updated.rubric is not None:
        scored.rubric = updated.rubric
    return scored


def rescore_all(conn: sqlite3.Connection, profile: Profile) -> int:
    scored = db.load_scored(conn)
    for item in scored:
        recompute(item, profile)
        db.save_score(conn, item, run_id=None, model="rescore")
    log.info("Recomputed %d scores from stored sub-scores", len(scored))
    return len(scored)


def regrade_recent(
    conn: sqlite3.Connection,
    profile: Profile,
    cv_text: str,
    *,
    days: int = 3,
    asked: str = "",
) -> dict[str, Any]:
    """Fresh rubric calls for scored jobs first seen within `days`. Overwrites scores."""
    since = datetime.now() - timedelta(days=days)
    items = db.load_scored_since(conn, since)
    limit = profile.scoring.max_llm_jobs_per_run
    batch = items[:limit]
    regraded = 0
    skipped_failed = 0
    model = llm.load_secrets().openai_model if llm.available() else "regrade"
    for item in batch:
        updated = score_job(
            item.job,
            item.track,
            profile,
            cv_text,
            cosine=item.cosine,
            asked=asked,
        )
        if updated is None:
            skipped_failed += 1
            continue
        db.save_score(conn, updated, run_id=None, model=model)
        regraded += 1
    conn.commit()
    log.info(
        "Regraded %d of %d recent scored jobs (%d failed)",
        regraded,
        len(batch),
        skipped_failed,
    )
    return {
        "regraded": regraded,
        "skipped_failed": skipped_failed,
        "considered": len(batch),
        "days": days,
    }
