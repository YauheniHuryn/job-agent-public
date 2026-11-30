import unittest

from jobagent.config import load_profile, load_template_profile
from jobagent.models import Job, RubricScores, Track
from jobagent.visa import apply_verdict, assess, parse_public_sector_salary

PROFILE = load_template_profile()


def job(**kwargs) -> Job:
    base = {
        "source": "t",
        "source_id": "1",
        "title": "Data Scientist",
        "description": "Wir suchen eine Data Scientist fuer unser Team in Berlin. " * 10,
    }
    return Job(**{**base, **kwargs})


class TestPayScaleParsing(unittest.TestCase):
    def test_full_time_e13_clears_threshold(self):
        salary, label = parse_public_sector_salary("Entgeltgruppe 13 TV-L")
        self.assertIsNotNone(salary)
        self.assertGreater(salary, PROFILE.applicable_blue_card_threshold())
        self.assertIn("E13", label)

    def test_part_time_percentage_scales_salary_below_threshold(self):
        """The common 50% Wissenschaftliche-Mitarbeiter posting cannot fund a Blue Card."""
        salary, label = parse_public_sector_salary("Entgeltgruppe 13 TV-L, 50 %")
        self.assertLess(salary, PROFILE.applicable_blue_card_threshold())
        self.assertIn("50%", label)

    def test_teilzeit_without_percentage_assumes_half(self):
        full, _ = parse_public_sector_salary("EG 13 TV-L")
        part, label = parse_public_sector_salary("EG 13 TV-L in Teilzeit")
        self.assertAlmostEqual(part, full * 0.5, places=2)
        self.assertIn("assumed 50%", label)

    def test_low_group_is_under_threshold(self):
        salary, _ = parse_public_sector_salary("Entgeltgruppe 9 TVöD")
        self.assertLess(salary, PROFILE.applicable_blue_card_threshold())

    def test_no_pay_scale_mentioned(self):
        self.assertEqual(parse_public_sector_salary("Attraktive Vergütung"), (None, ""))


class TestAssess(unittest.TestCase):
    def test_student_track_bypasses_blue_card(self):
        verdict = assess(job(title="Werkstudent Data"), Track.STUDENT, PROFILE)
        self.assertEqual(verdict.state, "not_applicable")
        self.assertEqual(verdict.multiplier, 1.0)
        self.assertIn("140", verdict.reason)

    def test_explicit_permit_requirement_blocks(self):
        verdict = assess(
            job(description="You must already have a valid work permit for Germany. " * 5),
            Track.FULLTIME,
            PROFILE,
        )
        self.assertEqual(verdict.state, "blocked")
        self.assertEqual(verdict.cap, PROFILE.visa.blocked_cap)

    def test_civil_servant_track_blocks(self):
        verdict = assess(
            job(description="Die Stelle wird im Beamtenverhältnis besetzt. " * 5),
            Track.FULLTIME,
            PROFILE,
        )
        self.assertEqual(verdict.state, "blocked")

    def test_rubric_flag_blocks_even_without_matching_phrase(self):
        rubric = _rubric(requires_eu_citizenship_or_permit=True)
        verdict = assess(job(), Track.FULLTIME, PROFILE, rubric)
        self.assertEqual(verdict.state, "blocked")

    def test_part_time_public_posting_is_below_threshold(self):
        verdict = assess(
            job(title="Wissenschaftlicher Mitarbeiter", extra={"verguetung": "EG 13 TV-L, 50 %"}),
            Track.FULLTIME,
            PROFILE,
        )
        self.assertEqual(verdict.state, "below_threshold")
        self.assertEqual(verdict.cap, PROFILE.visa.below_threshold_cap)

    def test_full_time_public_posting_is_likely(self):
        verdict = assess(
            job(extra={"verguetung": "Entgeltgruppe 13 TV-L"}), Track.FULLTIME, PROFILE
        )
        self.assertEqual(verdict.state, "likely")

    def test_sponsorship_language_is_positive(self):
        verdict = assess(
            job(description="We offer visa sponsorship and relocation support. " * 5),
            Track.FULLTIME,
            PROFILE,
        )
        self.assertEqual(verdict.state, "likely")

    def test_small_employer_without_salary_is_unlikely(self):
        verdict = assess(job(extra={"betriebsgroesse": "5"}), Track.FULLTIME, PROFILE)
        self.assertEqual(verdict.state, "unlikely")
        self.assertEqual(verdict.multiplier, PROFILE.visa.multiplier_unlikely)

    def test_large_employer_without_salary_is_unknown(self):
        verdict = assess(job(extra={"betriebsgroesse": "5000"}), Track.FULLTIME, PROFILE)
        self.assertEqual(verdict.state, "unknown")
        self.assertEqual(verdict.multiplier, PROFILE.visa.multiplier_unknown)

    def test_silent_posting_defaults_to_unknown(self):
        verdict = assess(job(), Track.FULLTIME, PROFILE)
        self.assertEqual(verdict.state, "unknown")

    def test_low_stated_salary_from_rubric_blocks(self):
        verdict = assess(job(), Track.FULLTIME, PROFILE, _rubric(salary_eur_year=32000))
        self.assertEqual(verdict.state, "below_threshold")


class TestApplyVerdict(unittest.TestCase):
    def test_cap_wins_over_high_fit(self):
        verdict = assess(
            job(description="EU citizenship required for this role. " * 5), Track.FULLTIME, PROFILE
        )
        self.assertEqual(apply_verdict(92.0, verdict), float(PROFILE.visa.blocked_cap))

    def test_multiplier_applies(self):
        verdict = assess(job(extra={"betriebsgroesse": "5"}), Track.FULLTIME, PROFILE)
        self.assertAlmostEqual(apply_verdict(80.0, verdict), 48.0, places=1)

    def test_clamped_to_range(self):
        verdict = assess(job(title="Werkstudent", extra={}), Track.STUDENT, PROFILE)
        self.assertEqual(apply_verdict(150.0, verdict), 100.0)
        self.assertEqual(apply_verdict(-5.0, verdict), 0.0)


def _rubric(**kwargs) -> RubricScores:
    base = {"skills": 8, "seniority": 7, "domain": 8, "language": 9, "location": 10}
    return RubricScores(**{**base, **kwargs})


if __name__ == "__main__":
    unittest.main()
