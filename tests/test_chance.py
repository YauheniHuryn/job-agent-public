import sqlite3
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path

from jobagent import db
from jobagent.chance import (
    Calibration,
    company_factor,
    daily_chance,
    fit_calibration,
    resolved_outcomes,
)
from jobagent.config import load_profile, load_template_profile
from jobagent.models import Job, OutcomeStatus, RubricScores, ScoredJob, Track

PROFILE = load_template_profile()


class ChanceTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "test.db"
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(db.SCHEMA)

    def tearDown(self):
        self.conn.close()
        self._tmp.cleanup()

    def add_scored(self, job_id: str, score: float, company: str = "ACME") -> ScoredJob:
        job = Job(
            source="t",
            source_id=job_id,
            title="Data Scientist",
            company=company,
            description="x" * 300,
        )
        db.upsert_job(self.conn, job, dedupe_key=job_id, track="fulltime")
        item = ScoredJob(
            job=job,
            track=Track.FULLTIME,
            rubric=RubricScores(skills=8, seniority=7, domain=8, language=9, location=10),
            fit_raw=score,
            score=score,
            scored_at=datetime.now(),
        )
        db.save_score(self.conn, item, run_id=None, model="test")
        return item

    def apply(self, job_id: str, status: OutcomeStatus, days_ago: int):
        db.log_application(
            self.conn,
            f"t:{job_id}",
            status,
            applied_at=date.today() - timedelta(days=days_ago),
        )


class TestNoisyOr(ChanceTestCase):
    def test_single_job_probability(self):
        item = self.add_scored("1", 75.0)
        value, calib, probs = daily_chance(self.conn, [item], PROFILE)
        # p = 0.75 * 0.30 base rate
        self.assertAlmostEqual(probs[0], 0.225, places=6)
        self.assertAlmostEqual(value, 22.5, places=1)
        self.assertFalse(calib.fitted)

    def test_volume_raises_the_number_up_to_the_application_window(self):
        items = [self.add_scored(str(i), 75.0, company=f"C{i}") for i in range(5)]
        value, _, probs = daily_chance(self.conn, items, PROFILE)
        window = PROFILE.chance.applications_per_day
        # Only the number of applications you actually send counts.
        self.assertEqual(len(probs), window)
        self.assertAlmostEqual(value, 100 * (1 - 0.775**window), places=1)
        self.assertGreater(value, 22.5)

    def test_does_not_saturate_on_a_big_day(self):
        """Twenty good postings must not read as a near-certainty."""
        items = [self.add_scored(str(i), 75.0, company=f"C{i}") for i in range(20)]
        value, _, _ = daily_chance(self.conn, items, PROFILE)
        self.assertLess(value, 60.0)

    def test_ten_decent_beats_one_excellent(self):
        one = [self.add_scored("solo", 95.0)]
        many = [self.add_scored(f"m{i}", 60.0, company=f"C{i}") for i in range(10)]
        excellent, _, _ = daily_chance(self.conn, one, PROFILE)
        spread, _, _ = daily_chance(self.conn, many, PROFILE)
        self.assertGreater(spread, excellent)

    def test_empty_day_is_zero(self):
        value, _, probs = daily_chance(self.conn, [], PROFILE)
        self.assertEqual(value, 0.0)
        self.assertEqual(probs, [])

    def test_only_the_application_window_is_counted(self):
        items = [self.add_scored(str(i), 70.0, company=f"C{i}") for i in range(25)]
        _, _, probs = daily_chance(self.conn, items, PROFILE)
        self.assertEqual(len(probs), PROFILE.chance.applications_per_day)

    def test_better_jobs_beat_more_jobs(self):
        """Quality must still move the number once volume is capped."""
        good = [self.add_scored(f"g{i}", 90.0, company=f"G{i}") for i in range(3)]
        weak = [self.add_scored(f"w{i}", 45.0, company=f"W{i}") for i in range(20)]
        good_value, _, _ = daily_chance(self.conn, good, PROFILE)
        weak_value, _, _ = daily_chance(self.conn, weak, PROFILE)
        self.assertGreater(good_value, weak_value)


class TestCensoring(ChanceTestCase):
    def test_young_silence_is_excluded(self):
        self.add_scored("1", 70.0)
        self.apply("1", OutcomeStatus.NO_ANSWER, days_ago=3)
        self.assertEqual(resolved_outcomes(self.conn, PROFILE), [])

    def test_mature_silence_counts_as_negative(self):
        self.add_scored("1", 70.0)
        self.apply("1", OutcomeStatus.NO_ANSWER, days_ago=40)
        self.assertEqual(resolved_outcomes(self.conn, PROFILE), [(70.0, 0)])

    def test_unknown_never_counts(self):
        self.add_scored("1", 70.0)
        self.apply("1", OutcomeStatus.UNKNOWN, days_ago=60)
        self.assertEqual(resolved_outcomes(self.conn, PROFILE), [])

    def test_human_reject_is_a_positive_label(self):
        self.add_scored("1", 70.0)
        self.apply("1", OutcomeStatus.HUMAN_REJECT, days_ago=1)
        self.assertEqual(resolved_outcomes(self.conn, PROFILE), [(70.0, 1)])

    def test_auto_reject_is_a_negative_label(self):
        self.add_scored("1", 70.0)
        self.apply("1", OutcomeStatus.AUTO_REJECT, days_ago=1)
        self.assertEqual(resolved_outcomes(self.conn, PROFILE), [(70.0, 0)])

    def test_interview_and_offer_are_positive(self):
        for i, status in enumerate([OutcomeStatus.INTERVIEW, OutcomeStatus.OFFER]):
            self.add_scored(str(i), 80.0)
            self.apply(str(i), status, days_ago=1)
        self.assertEqual({label for _, label in resolved_outcomes(self.conn, PROFILE)}, {1})


class TestCalibration(ChanceTestCase):
    def test_not_fitted_below_minimum(self):
        for i in range(5):
            self.add_scored(str(i), 70.0)
            self.apply(str(i), OutcomeStatus.HUMAN_REJECT, days_ago=30)
        calib = fit_calibration(self.conn, PROFILE)
        self.assertFalse(calib.fitted)
        self.assertEqual(calib.n_resolved, 5)

    def test_not_fitted_when_single_class(self):
        for i in range(40):
            self.add_scored(str(i), 70.0)
            self.apply(str(i), OutcomeStatus.NO_ANSWER, days_ago=30)
        self.assertFalse(fit_calibration(self.conn, PROFILE).fitted)

    def test_fits_and_learns_positive_slope(self):
        """High scores respond, low scores do not; the slope must come out positive."""
        for i in range(20):
            self.add_scored(f"hi{i}", 85.0)
            self.apply(f"hi{i}", OutcomeStatus.INTERVIEW, days_ago=30)
        for i in range(20):
            self.add_scored(f"lo{i}", 35.0)
            self.apply(f"lo{i}", OutcomeStatus.NO_ANSWER, days_ago=30)

        calib = fit_calibration(self.conn, PROFILE)
        self.assertTrue(calib.fitted)
        self.assertEqual(calib.n_resolved, 40)
        self.assertEqual(calib.n_positive, 20)
        self.assertGreater(calib.a, 0)
        high = calib.probability(85.0, PROFILE.chance.base_response_rate)
        low = calib.probability(35.0, PROFILE.chance.base_response_rate)
        self.assertGreater(high, low)
        self.assertGreater(high, 0.5)
        self.assertLess(low, 0.5)

    def test_reports_fitted_range_for_extrapolation_warnings(self):
        for i in range(15):
            self.add_scored(f"hi{i}", 80.0)
            self.apply(f"hi{i}", OutcomeStatus.INTERVIEW, days_ago=30)
        for i in range(15):
            self.add_scored(f"lo{i}", 50.0)
            self.apply(f"lo{i}", OutcomeStatus.NO_ANSWER, days_ago=30)
        calib = fit_calibration(self.conn, PROFILE)
        self.assertEqual((calib.score_min, calib.score_max), (50.0, 80.0))
        self.assertTrue(calib.extrapolating(20.0))
        self.assertFalse(calib.extrapolating(65.0))

    def test_uncalibrated_probability_is_linear_in_score(self):
        calib = Calibration()
        self.assertAlmostEqual(calib.probability(50.0, 0.3), 0.15, places=6)
        self.assertAlmostEqual(calib.probability(100.0, 0.3), 0.30, places=6)
        self.assertAlmostEqual(calib.probability(0.0, 0.3), 0.0, places=6)


class TestCompanyFactor(ChanceTestCase):
    def test_no_history_is_neutral(self):
        self.assertEqual(company_factor(self.conn, "Nobody"), 1.0)
        self.assertEqual(company_factor(self.conn, None), 1.0)

    def test_repeated_silence_downweights(self):
        for i in range(3):
            self.add_scored(str(i), 70.0, company="Silent GmbH")
            self.apply(str(i), OutcomeStatus.NO_ANSWER, days_ago=30)
        self.assertEqual(company_factor(self.conn, "Silent GmbH"), 0.6)

    def test_heavier_downweight_after_five(self):
        for i in range(5):
            self.add_scored(str(i), 70.0, company="Silent GmbH")
            self.apply(str(i), OutcomeStatus.NO_ANSWER, days_ago=30)
        self.assertEqual(company_factor(self.conn, "Silent GmbH"), 0.4)

    def test_any_response_restores_neutrality(self):
        for i in range(5):
            self.add_scored(str(i), 70.0, company="Talkative AG")
            status = OutcomeStatus.INTERVIEW if i == 0 else OutcomeStatus.NO_ANSWER
            self.apply(str(i), status, days_ago=30)
        self.assertEqual(company_factor(self.conn, "Talkative AG"), 1.0)


if __name__ == "__main__":
    unittest.main()
