"""Blue Card feasibility gate.

Deliberately separate from the fit score. A posting can be a perfect match and
still be unreachable without sponsorship, and mixing those two judgements into
one number makes both unreadable. This module returns a multiplier or a cap plus
a reason string that goes straight into the digest.

Salary thresholds are set in profile.toml under para 18g AufenthG and are
re-published every December for the following year.
"""

from __future__ import annotations

import logging
import re

from .config import Profile
from .models import Job, RubricScores, Track, VisaVerdict

log = logging.getLogger(__name__)

# Public-sector pay scales. German research and university postings state these
# instead of a salary, and a part-time percentage is the usual reason a
# Wissenschaftliche-Mitarbeiter role cannot clear the Blue Card threshold.
_TVL_ANNUAL_FULLTIME = {
    9: 45_600.0,
    10: 49_400.0,
    11: 55_100.0,
    12: 60_600.0,
    13: 65_800.0,
    14: 70_700.0,
    15: 77_300.0,
}

_ENTGELTGRUPPE = re.compile(
    r"(?:entgeltgruppe|egr\.?|eg|e)\s*(\d{1,2})\s*(?:tv-?[lö]d?|tvöd|tv-l|tv-h|tvl)?",
    re.IGNORECASE,
)
_PART_TIME_PERCENT = re.compile(r"(\d{2,3})\s*(?:%|prozent|v\.?h\.?)", re.IGNORECASE)
_PART_TIME_FRACTION = re.compile(r"\b(halbe|halbtags|teilzeit)\b", re.IGNORECASE)

_SPONSOR_POSITIVE = re.compile(
    r"visa sponsorship|visasponsoring|we sponsor|sponsor(?:ship)? (?:is )?(?:available|provided)|"
    r"relocation (?:support|package|assistance)|umzugs(?:hilfe|unterstützung)|"
    r"unterstützung bei (?:visum|arbeitserlaubnis|relocation)|blue ?card|blaue karte|"
    r"international (?:applicants|candidates) (?:are )?welcome",
    re.IGNORECASE,
)
_SPONSOR_NEGATIVE = re.compile(
    r"no (?:visa )?sponsorship|cannot sponsor|unable to sponsor|"
    r"(?:must|müssen) (?:already )?(?:have|possess|besitzen) (?:a )?"
    r"(?:valid )?(?:work permit|arbeitserlaubnis|eu passport)|"
    r"eu citizenship required|eu-?bürgerschaft erforderlich|"
    r"nur mit (?:deutscher|eu-?)staatsangehörigkeit|"
    r"sicherheitsüberprüfung|security clearance|"
    r"verbeamtung|beamtenverhältnis",
    re.IGNORECASE,
)


def parse_public_sector_salary(text: str) -> tuple[float | None, str]:
    """Annual gross implied by an Entgeltgruppe mention, scaled by any part-time share."""
    if not text:
        return None, ""
    match = _ENTGELTGRUPPE.search(text)
    if not match:
        return None, ""
    group = int(match.group(1))
    base = _TVL_ANNUAL_FULLTIME.get(group)
    if base is None:
        return None, ""

    share = 1.0
    label = f"E{group}"
    percent = _PART_TIME_PERCENT.search(text)
    if percent:
        value = int(percent.group(1))
        if 10 <= value < 100:
            share = value / 100.0
            label += f" at {value}%"
    elif _PART_TIME_FRACTION.search(text):
        share = 0.5
        label += " part-time (assumed 50%)"

    return base * share, label


def _stated_salary(job: Job, rubric: RubricScores | None) -> tuple[float | None, str]:
    """Best available annual gross figure, cheapest signal first."""
    verguetung = str(job.extra.get("verguetung") or "")
    haystack = f"{verguetung}\n{job.title}\n{job.description[:4000]}"
    salary, label = parse_public_sector_salary(haystack)
    if salary:
        return salary, f"public pay scale {label}"

    low = job.extra.get("salary_min")
    if isinstance(low, (int, float)) and low > 0 and not job.extra.get("salary_is_predicted"):
        return float(low), "source salary field"

    if rubric and rubric.salary_eur_year and rubric.salary_eur_year > 0:
        return float(rubric.salary_eur_year), "salary stated in posting"

    return None, ""


def assess(
    job: Job, track: Track, profile: Profile, rubric: RubricScores | None = None
) -> VisaVerdict:
    if track is Track.STUDENT:
        return VisaVerdict(
            state="not_applicable",
            multiplier=1.0,
            reason="student role, covered by your student residence permit "
            "(counts against the 140 full-day annual allowance)",
        )

    if not profile.visa.needs_sponsorship:
        return VisaVerdict(state="not_applicable", multiplier=1.0, reason="sponsorship not needed")

    text = f"{job.title}\n{job.description}"

    if _SPONSOR_NEGATIVE.search(text) or (rubric and rubric.requires_eu_citizenship_or_permit):
        return VisaVerdict(
            state="blocked",
            multiplier=1.0,
            cap=profile.visa.blocked_cap,
            reason="posting requires an existing permit, EU citizenship or clearance",
        )

    threshold = profile.applicable_blue_card_threshold()
    salary, salary_source = _stated_salary(job, rubric)

    if salary is not None:
        if salary < threshold:
            return VisaVerdict(
                state="below_threshold",
                multiplier=1.0,
                cap=profile.visa.below_threshold_cap,
                reason=f"{salary_source} implies ~{salary:,.0f} EUR/yr, under the "
                f"{threshold:,.0f} EUR Blue Card minimum",
            )
        return VisaVerdict(
            state="likely",
            multiplier=1.0,
            reason=f"{salary_source} implies ~{salary:,.0f} EUR/yr, clears the "
            f"{threshold:,.0f} EUR minimum",
        )

    if _SPONSOR_POSITIVE.search(text) or (rubric and rubric.mentions_visa_sponsorship):
        return VisaVerdict(
            state="likely",
            multiplier=1.0,
            reason="posting mentions sponsorship or relocation support",
        )

    size = _employer_size(job)
    if size is not None and size >= profile.visa.sponsor_size_threshold:
        return VisaVerdict(
            state="unknown",
            multiplier=profile.visa.multiplier_unknown,
            reason=f"no salary stated; employer size ~{size} suggests sponsorship is plausible",
        )
    if size is not None and size < 20:
        return VisaVerdict(
            state="unlikely",
            multiplier=profile.visa.multiplier_unlikely,
            reason=f"no salary stated and employer is small (~{size} staff), "
            "sponsorship is often out of reach",
        )

    return VisaVerdict(
        state="unknown",
        multiplier=profile.visa.multiplier_unknown,
        reason="no salary or sponsorship signal in the posting; confirm before applying",
    )


def _employer_size(job: Job) -> int | None:
    raw = job.extra.get("betriebsgroesse")
    if raw is None:
        return None
    digits = re.findall(r"\d+", str(raw))
    return int(digits[0]) if digits else None


def apply_verdict(fit: float, verdict: VisaVerdict) -> float:
    score = fit * verdict.multiplier
    if verdict.cap is not None:
        score = min(score, float(verdict.cap))
    return round(max(0.0, min(100.0, score)), 1)
