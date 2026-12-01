"""The daily 0-100 number, and the calibration that eventually makes it honest.

Per-job probability comes from the fit score; the day's figure combines them as a
noisy-or, so that ten decent openings beat one excellent one. An average would
hide exactly that.

Until enough applications resolve, `base_response_rate` from profile.toml is an
assumption and the digest says so. After that, one-parameter Platt scaling maps
fit score to the observed probability of a human response. One parameter rather
than five because roughly 20-30 outcome events support one coefficient, and
nobody accumulates the 50-100 interviews that a five-feature model would need.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import date, datetime, timedelta

import numpy as np
from pydantic import BaseModel

from . import db
from .config import Profile
from .models import OutcomeStatus, ScoredJob

log = logging.getLogger(__name__)


class Calibration(BaseModel):
    fitted: bool = False
    a: float = 0.0
    b: float = 0.0
    n_resolved: int = 0
    n_positive: int = 0
    score_min: float = 0.0
    score_max: float = 0.0

    def probability(self, score: float, base_rate: float) -> float:
        if not self.fitted:
            return max(0.0, min(1.0, (score / 100.0) * base_rate))
        z = self.a * (score / 100.0) + self.b
        return float(1.0 / (1.0 + np.exp(-z)))

    def extrapolating(self, score: float) -> bool:
        """True when a score sits outside the range the calibration was fitted over."""
        return self.fitted and not (self.score_min <= score <= self.score_max)


def resolved_outcomes(conn: sqlite3.Connection, profile: Profile) -> list[tuple[float, int]]:
    """(score, label) pairs where label is 1 for a human response.

    Silence younger than `maturity_days` is censored, not negative: counting a
    four-day-old non-reply as a rejection biases every estimate downwards.
    """
    cutoff = date.today() - timedelta(days=profile.outcomes.maturity_days)
    pairs: list[tuple[float, int]] = []
    for row in db.all_applications(conn):
        if row["score"] is None:
            continue
        status = OutcomeStatus(row["status"])
        if status is OutcomeStatus.UNKNOWN:
            continue
        applied = date.fromisoformat(row["applied_at"])
        if status in (OutcomeStatus.SENT, OutcomeStatus.NO_ANSWER) and applied > cutoff:
            continue  # too young to call
        pairs.append((float(row["score"]), int(status.is_human_response)))
    return pairs


def fit_calibration(conn: sqlite3.Connection, profile: Profile) -> Calibration:
    """Newton-Raphson logistic fit on one feature, mildly regularized."""
    pairs = resolved_outcomes(conn, profile)
    n_positive = sum(label for _, label in pairs)
    calib = Calibration(
        n_resolved=len(pairs),
        n_positive=n_positive,
        score_min=min((s for s, _ in pairs), default=0.0),
        score_max=max((s for s, _ in pairs), default=0.0),
    )

    if len(pairs) < profile.outcomes.min_resolved_for_calibration:
        return calib
    if n_positive == 0 or n_positive == len(pairs):
        log.info("Calibration skipped: outcomes are all one class (%d positive)", n_positive)
        return calib

    x = np.array([s / 100.0 for s, _ in pairs], dtype=np.float64)
    y = np.array([label for _, label in pairs], dtype=np.float64)
    design = np.column_stack([x, np.ones_like(x)])
    beta = np.zeros(2)
    ridge = np.diag([1e-3, 1e-3])

    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-design @ beta))
        gradient = design.T @ (y - p) - ridge @ beta
        weights = np.clip(p * (1 - p), 1e-9, None)
        hessian = design.T @ (design * weights[:, None]) + ridge
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            log.warning("Calibration failed to converge, keeping the assumed base rate")
            return calib
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break

    calib.a, calib.b, calib.fitted = float(beta[0]), float(beta[1]), True
    log.info(
        "Calibration fitted on %d outcomes (%d positive): p = sigmoid(%.2f*score/100 %+.2f)",
        len(pairs),
        n_positive,
        calib.a,
        calib.b,
    )
    return calib


def company_factor(conn: sqlite3.Connection, company: str | None) -> float:
    """Repeated silence from one employer is evidence, and needs no statistics."""
    if not company:
        return 1.0
    total, responses = db.company_history(conn, company)
    if responses or total < 3:
        return 1.0
    return 0.4 if total >= 5 else 0.6


def daily_chance(
    conn: sqlite3.Connection,
    scored: list[ScoredJob],
    profile: Profile,
    calibration: Calibration | None = None,
) -> tuple[float, Calibration, list[float]]:
    """Noisy-or over the applications you would realistically send today.

    The window is `applications_per_day`, not the whole digest: combining every
    shown posting assumes you apply to all of them, and drives the result to ~90
    every day regardless of how good they are.

    Returns (0-100, calibration, per-job p).
    """
    calibration = calibration or fit_calibration(conn, profile)
    top = sorted(scored, key=lambda s: s.score, reverse=True)[: profile.chance.applications_per_day]

    probabilities = []
    for item in top:
        p = calibration.probability(item.score, profile.chance.base_response_rate)
        p *= company_factor(conn, item.job.company)
        probabilities.append(max(0.0, min(1.0, p)))

    none_land = float(np.prod([1.0 - p for p in probabilities])) if probabilities else 1.0
    return round(100.0 * (1.0 - none_land), 1), calibration, probabilities


def record_daily(
    conn: sqlite3.Connection, chance: float, n_jobs: int, calibrated: bool, day: date | None = None
) -> None:
    db.save_daily_chance(conn, day or date.today(), chance, n_jobs, calibrated)


def rolling_chance(conn: sqlite3.Connection, profile: Profile) -> float | None:
    values = db.recent_chances(conn, profile.chance.rolling_days)
    return round(float(np.mean(values)), 1) if values else None


def today_scored(conn: sqlite3.Connection) -> list[ScoredJob]:
    return db.scores_for_day(conn, datetime.now().date())
