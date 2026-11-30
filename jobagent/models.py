"""Domain models shared across the pipeline."""

from __future__ import annotations

import re
from datetime import date, datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class Track(StrEnum):
    STUDENT = "student"
    FULLTIME = "fulltime"


class OutcomeStatus(StrEnum):
    """Ordinal ladder. `unknown` exists so a forced guess never enters the data."""

    SENT = "sent"
    NO_ANSWER = "no_answer"
    AUTO_REJECT = "auto_reject"
    HUMAN_REJECT = "human_reject"
    SCREENING_CALL = "screening_call"
    INTERVIEW = "interview"
    FINAL = "final"
    OFFER = "offer"
    UNKNOWN = "unknown"

    @property
    def rank(self) -> int:
        return _OUTCOME_RANK[self]

    @property
    def is_human_response(self) -> bool:
        """The calibration label: did a human demonstrably engage with the application?"""
        return self.rank >= OutcomeStatus.HUMAN_REJECT.rank

    @property
    def is_resolved(self) -> bool:
        """Whether the application has a final answer. `sent` and `unknown` do not."""
        return self not in (OutcomeStatus.SENT, OutcomeStatus.UNKNOWN)


_OUTCOME_RANK = {
    OutcomeStatus.UNKNOWN: -1,
    OutcomeStatus.SENT: 0,
    OutcomeStatus.NO_ANSWER: 1,
    OutcomeStatus.AUTO_REJECT: 2,
    OutcomeStatus.HUMAN_REJECT: 3,
    OutcomeStatus.SCREENING_CALL: 4,
    OutcomeStatus.INTERVIEW: 5,
    OutcomeStatus.FINAL: 6,
    OutcomeStatus.OFFER: 7,
}


class Job(BaseModel):
    """A normalized posting. `source_id` is unique within a source."""

    source: str
    source_id: str
    title: str
    company: str | None = None
    location: str | None = None
    region: str | None = None
    remote: bool = False
    url: str | None = None
    description: str = ""
    published: date | None = None
    # Source-specific extras that the visa gate reads: verguetung, betriebsgroesse,
    # arbeitszeitmodelle, befristung.
    extra: dict = Field(default_factory=dict)

    @property
    def job_id(self) -> str:
        return f"{self.source}:{self.source_id}"

    def text_for_matching(self, limit: int | None = None) -> str:
        parts = [self.title, self.company or "", self.location or "", self.description]
        text = "\n".join(p for p in parts if p)
        return text[:limit] if limit else text


# Phrasing that marks a requirement as a preference, or as something one of the
# five sub-scores already grades. Matched case-insensitively against the whole
# disqualifier phrase.
_SOFT_REQUIREMENT = re.compile(
    r"""
      w[uü]nschenswert | von\s+vorteil | idealerweise | vorzugsweise | bevorzugt
    | nice[\s-]to[\s-]have | desirable | preferred | \ba\s+plus\b | \bbonus\b
    | \bideally\b | erw[uü]nscht
    # Years of experience: graded by `seniority`. Postings spell the number out
    # as often as they use a digit ("Mindestens drei Jahre Erfahrung").
    | (?:\d+|ein|zwei|drei|vier|f[uü]nf|sechs|sieben|acht|neun|zehn
       |one|two|three|four|five|six|seven|eight|nine|ten)
      \s*[-+–]?\s*(?:bis\s*\d+\s*)?(?:jahre?n?|years?|yrs?)\b
    | mehrj[aä]hrig | langj[aä]hrig | several\s+years | multiple\s+years
    # Having done or known a thing: graded by `skills`.
    | erfahrung(?:en)?\s+(?:in|im|mit|als|bei)\b | berufserfahrung
    | \bkenntnisse\b | know[-\s]?how
    | experience\s+(?:in|with|at|as|building|working)\b
    | work\s+experience | professional\s+experience
    | \bproficiency\b | \bfamiliarity\b | background\s+in\b
    # Language levels: graded by `language`.
    | \b[abc][12]\b[-\s]?niveau | deutschkenntnisse | sprachkenntnisse
    | german\s+(?:language\s+)?(?:skills|level|proficiency)
    | muttersprach | native\s+speaker
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _is_soft_requirement(phrase: str) -> bool:
    return bool(_SOFT_REQUIREMENT.search(phrase))


class RubricScores(BaseModel):
    """Exactly what the LLM returns. Sub-scores are 0-10; the weighting happens in Python."""

    skills: int = Field(ge=0, le=10)
    seniority: int = Field(ge=0, le=10)
    domain: int = Field(ge=0, le=10)
    language: int = Field(ge=0, le=10)
    location: int = Field(ge=0, le=10)
    # Optional. Stored scores from before this field existed have it as null;
    # weighted() then omits degree and renormalizes the other weights.
    degree: int | None = Field(default=None, ge=0, le=10)
    # Empty on scores graded before these lists existed. Python overwrites
    # degree and skills only when the matching list is non-empty.
    required_degree_fields: list[str] = Field(default_factory=list)
    required_skills: list[str] = Field(default_factory=list)
    disqualifiers: list[str] = Field(default_factory=list)
    requires_eu_citizenship_or_permit: bool = False
    mentions_visa_sponsorship: bool = False
    german_level_required: str | None = None
    min_years_experience: int | None = None
    salary_eur_year: float | None = None
    reason: str = ""

    def hard_blockers(self) -> list[str]:
        """Disqualifiers minus the ones the sub-scores already account for.

        The model readily lists "3+ years of experience" or "PhD desirable" as
        disqualifiers. Capping on those double-counts seniority, skills and
        language, flattens a third of every run onto the same number, and buries
        full-time roles under Werkstudent ads that simply ask for less.
        """
        return [d for d in self.disqualifiers if not _is_soft_requirement(d)]

    def weighted(self, weights: dict[str, float]) -> float:
        subs = {
            "skills": self.skills,
            "seniority": self.seniority,
            "domain": self.domain,
            "language": self.language,
            "location": self.location,
        }
        active = {name: weights[name] for name in weights if name in subs}
        if "degree" in weights and self.degree is not None:
            subs["degree"] = self.degree
            active["degree"] = weights["degree"]
        total = sum(active.values())
        if total <= 0:
            return 0.0
        return 10.0 * sum((active[name] / total) * subs[name] for name in active)


class VisaVerdict(BaseModel):
    """Kept separate from the fit score so both stay interpretable."""

    state: str  # blocked | below_threshold | unlikely | unknown | likely | not_applicable
    multiplier: float = 1.0
    cap: int | None = None
    reason: str = ""


class ScoredJob(BaseModel):
    job: Job
    track: Track
    cosine: float | None = None
    rubric: RubricScores | None = None
    fit_raw: float = 0.0
    visa: VisaVerdict | None = None
    score: float = 0.0
    scored_at: datetime | None = None
    # The one master keyword that raised this fit, when one matched.
    master_keyword: str = ""
