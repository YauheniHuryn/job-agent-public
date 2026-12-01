import math
import unittest
from unittest import mock

from jobagent.config import load_template_profile
from jobagent.filters import apply_filters, filter_reason
from jobagent.models import Job, RubricScores, Track
from jobagent.notify.telegram import split_message

PROFILE = load_template_profile()
GOOD_BODY = "Wir suchen eine Data Scientist mit Python und SQL Erfahrung in Berlin. " * 10


def job(**kwargs) -> Job:
    base = {
        "source": "t",
        "source_id": "1",
        "title": "Data Scientist",
        "location": "Berlin",
        "description": GOOD_BODY,
    }
    return Job(**{**base, **kwargs})


class TestFilters(unittest.TestCase):
    def test_good_posting_survives(self):
        self.assertIsNone(filter_reason(job(), Track.FULLTIME, PROFILE))

    def test_senior_titles_excluded_on_fulltime(self):
        for title in ["Senior Data Scientist", "Head of AI Engineering", "Team Lead Analytics"]:
            reason = filter_reason(job(title=title), Track.FULLTIME, PROFILE)
            self.assertIsNotNone(reason, title)
            self.assertTrue(reason.startswith("title_excluded"), reason)

    def test_seniority_exclusions_do_not_apply_to_student_roles(self):
        """'Werkstudent im Bereich Management' is not a management role."""
        student = job(title="Werkstudent Data Science im Bereich Management")
        self.assertIsNone(filter_reason(student, Track.STUDENT, PROFILE))

    def test_short_description_rejected(self):
        reason = filter_reason(job(description="Kurz."), Track.FULLTIME, PROFILE)
        self.assertTrue(reason.startswith("description_too_short"), reason)

    def test_master_keyword_can_satisfy_relevance_but_not_scope(self):
        profile = PROFILE.model_copy(deep=True)
        profile.filters.require_keyword_any = ["data"]
        profile.filters.master_keywords = ["neurotech"]
        posting = job(
            title="Research Associate",
            description="Neurotech research and laboratory work. " * 20,
        )
        self.assertIsNone(filter_reason(posting, Track.FULLTIME, profile))

        outside = posting.model_copy(update={"location": "München"})
        self.assertTrue(
            filter_reason(outside, Track.FULLTIME, profile).startswith("location_out_of_scope")
        )
        profile.tracks.fulltime_enabled = False
        self.assertEqual(
            filter_reason(posting, Track.FULLTIME, profile),
            "track_disabled:fulltime",
        )

    def test_irrelevant_posting_rejected(self):
        unrelated = job(
            title="Bäcker",
            description="Wir suchen einen Bäcker für unsere Filiale in Berlin. " * 10,
        )
        self.assertEqual(filter_reason(unrelated, Track.FULLTIME, PROFILE), "no_relevant_keyword")

    def test_missing_title_rejected(self):
        self.assertEqual(filter_reason(job(title="   "), Track.FULLTIME, PROFILE), "no_title")

    def test_disabled_track_rejected(self):
        narrowed = PROFILE.model_copy(deep=True)
        narrowed.tracks.student_enabled = False
        reason = filter_reason(job(title="Werkstudent Data"), Track.STUDENT, narrowed)
        self.assertEqual(reason, "track_disabled:student")

    def test_location_scope_when_germany_wide_disabled(self):
        strict = PROFILE.model_copy(deep=True)
        strict.search.include_germany_wide = False
        strict.search.include_remote = False
        self.assertIsNone(filter_reason(job(location="Berlin"), Track.FULLTIME, strict))
        reason = filter_reason(job(location="München"), Track.FULLTIME, strict)
        self.assertTrue(reason.startswith("location_out_of_scope"), reason)
        remote = job(location="München", remote=True)
        self.assertTrue(
            filter_reason(remote, Track.FULLTIME, strict).startswith("location_out_of_scope")
        )
        strict.search.include_remote = True
        self.assertIsNone(filter_reason(remote, Track.FULLTIME, strict))

    def test_company_blocklist(self):
        blocked = PROFILE.model_copy(deep=True)
        blocked.filters.company_blocklist = ["Evil Corp"]
        reason = filter_reason(job(company="EVIL CORP GmbH"), Track.FULLTIME, blocked)
        self.assertTrue(reason.startswith("company_blocked"), reason)

    def test_apply_filters_partitions_and_reports_reasons(self):
        items = [
            (job(), Track.FULLTIME),
            (job(source_id="2", title="Senior Data Scientist"), Track.FULLTIME),
        ]
        survivors, rejected = apply_filters(items, PROFILE)
        self.assertEqual(len(survivors), 1)
        self.assertEqual(len(rejected), 1)
        self.assertIn("t:2", rejected)


class TestScoringMath(unittest.TestCase):
    def test_weighted_sum_matches_hand_calculation(self):
        rubric = RubricScores(skills=8, seniority=7, domain=8, language=5, location=9)
        weights = {
            "skills": 0.40,
            "seniority": 0.20,
            "domain": 0.20,
            "language": 0.10,
            "location": 0.10,
        }
        # 10 * (3.2 + 1.4 + 1.6 + 0.5 + 0.9) = 76.0
        self.assertAlmostEqual(rubric.weighted(weights), 76.0, places=6)

    def test_factor_breakdown_points_sum_to_weighted_fit(self):
        from jobagent.score import score_factor_breakdown

        rubric = RubricScores(skills=5, seniority=5, domain=5, language=5, location=5)
        weights = {
            "skills": 0.40,
            "seniority": 0.20,
            "domain": 0.20,
            "language": 0.10,
            "location": 0.10,
        }
        factors = score_factor_breakdown(rubric, weights)
        self.assertEqual(len(factors), 5)
        total = sum(f["points"] for f in factors)
        self.assertAlmostEqual(total, 50.0, places=2)
        self.assertAlmostEqual(total, rubric.weighted(weights), places=2)
        by_name = {f["name"]: f for f in factors}
        self.assertEqual(by_name["skills"]["grade"], 5)
        self.assertAlmostEqual(by_name["skills"]["weight"], 0.4, places=4)
        self.assertAlmostEqual(by_name["skills"]["points"], 20.0, places=2)

    def test_perfect_and_zero_bounds(self):
        weights = PROFILE.weights.as_dict()
        perfect = RubricScores(
            skills=10, seniority=10, domain=10, language=10, location=10, degree=10
        )
        zero = RubricScores(skills=0, seniority=0, domain=0, language=0, location=0, degree=0)
        self.assertAlmostEqual(perfect.weighted(weights), 100.0, places=6)
        self.assertAlmostEqual(zero.weighted(weights), 0.0, places=6)

    def test_profile_weights_sum_to_one(self):
        self.assertAlmostEqual(sum(PROFILE.weights.as_dict().values()), 1.0, places=6)

    def test_subscores_out_of_range_rejected(self):
        with self.assertRaises(Exception):
            RubricScores(skills=11, seniority=5, domain=5, language=5, location=5)


class TestHardBlockers(unittest.TestCase):
    """The disqualifier cap must not double-count what the sub-scores grade.

    Every phrase below was returned by the live model in one real run, where it
    flattened 18 of 50 postings onto the same score and buried the whole
    full-time track under Werkstudent ads.
    """

    def rubric(self, *disqualifiers: str) -> RubricScores:
        return RubricScores(
            skills=8,
            seniority=4,
            domain=8,
            language=9,
            location=10,
            disqualifiers=list(disqualifiers),
        )

    def test_years_of_experience_is_not_a_blocker(self):
        for phrase in (
            "3+ years of experience in an Analytics Engineering position or equivalent role.",
            "5+ years of experience building and maintaining production software",
            "3–6 years of relevant experience",
            "Mehrjährige Berufserfahrung in der Analyse kaufmännischer Daten",
            "langjährige Erfahrung im Vertrieb von IT-Services",
            "Data engineering depth: 4+ years of industry experience",
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(self.rubric(phrase).hard_blockers(), [])

    def test_desirable_requirements_are_not_blockers(self):
        for phrase in (
            "Promotion ist wünschenswert",
            "Erfahrung mit Kubernetes von Vorteil",
            "idealerweise Kenntnisse in SAP",
            "A PhD is nice to have",
            "Experience with dbt preferred",
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(self.rubric(phrase).hard_blockers(), [])

    def test_skill_and_tool_requirements_are_not_blockers(self):
        """`skills` grades these; the model phrases them without a soft marker."""
        for phrase in (
            "Erfahrung in der Entwicklung mit Angular",
            "Erfahrung im Vertrieb erklärungsbedürftiger SaaS-Lösungen",
            "Kenntnisse im Bereich der Projektförderung",
            "AI-Engineering-Know-how: Du hast LLM-Features gebaut",
            "experience at a Big 4 or leading mid-market firm",
            "Mindestens drei Jahre Erfahrung mit digitalen Produkten",
            "background in econometrics",
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(self.rubric(phrase).hard_blockers(), [])

    def test_spelled_out_years_are_caught(self):
        self.assertEqual(self.rubric("mindestens fünf Jahre Praxis").hard_blockers(), [])
        self.assertEqual(self.rubric("at least three years").hard_blockers(), [])

    def test_language_level_is_not_a_blocker(self):
        """The `language` sub-score already grades this."""
        self.assertEqual(self.rubric("Deutschkenntnisse auf C2-Niveau").hard_blockers(), [])

    def test_genuine_blockers_survive(self):
        for phrase in (
            "Führerschein Klasse B",
            "deutsche Staatsangehörigkeit erforderlich",
            "Approbation als Arzt",
            "active security clearance required",
            "Sie müssen verbeamtet sein",
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(self.rubric(phrase).hard_blockers(), [phrase])

    def test_mixed_list_keeps_only_the_real_blocker(self):
        rubric = self.rubric(
            "Monatliche Reisebereitschaft von 2-4 Tagen innerhalb Deutschlands",
            "Führerschein Klasse B",
            "Mehrjährige Berufserfahrung",
        )
        self.assertEqual(
            rubric.hard_blockers(),
            [
                "Monatliche Reisebereitschaft von 2-4 Tagen innerhalb Deutschlands",
                "Führerschein Klasse B",
            ],
        )

    def test_soft_disqualifiers_no_longer_cap_the_score(self):
        rubric = self.rubric("3+ years of experience")
        weights = PROFILE.weights.as_dict()
        fit = rubric.weighted(weights)
        if rubric.hard_blockers():
            fit = min(fit, float(PROFILE.scoring.disqualifier_cap))
        self.assertGreater(fit, PROFILE.scoring.disqualifier_cap)


class TestDegreeBoost(unittest.TestCase):
    def test_empty_degree_drops_the_weight(self):
        weights = {
            "skills": 0.40,
            "seniority": 0.20,
            "domain": 0.20,
            "language": 0.10,
            "location": 0.10,
        }
        rubric = RubricScores(skills=8, seniority=7, domain=8, language=5, location=9, degree=0)
        self.assertAlmostEqual(rubric.weighted(weights), 76.0, places=6)

    def test_missing_stored_degree_renormalizes_weights(self):
        """Pre-degree rows omit the unknown dimension instead of inventing a 5."""
        rubric = RubricScores(skills=10, seniority=10, domain=10, language=10, location=10)
        self.assertIsNone(rubric.degree)
        weights = {
            "skills": 0.36,
            "seniority": 0.18,
            "domain": 0.18,
            "degree": 0.08,
            "language": 0.10,
            "location": 0.10,
        }
        self.assertAlmostEqual(rubric.weighted(weights), 100.0, places=6)
        with_five = RubricScores(
            skills=10, seniority=10, domain=10, language=10, location=10, degree=5
        )
        self.assertNotAlmostEqual(rubric.weighted(weights), with_five.weighted(weights))

    def test_degree_mismatch_ranks_below_unspecified(self):
        weights = {
            "skills": 0.36,
            "seniority": 0.18,
            "domain": 0.18,
            "degree": 0.08,
            "language": 0.10,
            "location": 0.10,
        }
        aligned = RubricScores(skills=8, seniority=5, domain=8, language=10, location=10, degree=9)
        mismatch = RubricScores(skills=8, seniority=5, domain=8, language=10, location=10, degree=2)
        self.assertGreater(aligned.weighted(weights), mismatch.weighted(weights))

    def test_degree_prompt_omitted_when_unset(self):
        from jobagent.score import _degree_prompt_parts

        empty = PROFILE.model_copy(deep=True)
        empty.experience.degree = ""
        empty.weights.degree = 0.0
        line, dimension = _degree_prompt_parts(empty)
        self.assertEqual(line, "")
        self.assertEqual(dimension, "")

    def test_degree_prompt_names_the_field(self):
        from jobagent.score import _degree_prompt_parts

        filled = PROFILE.model_copy(deep=True)
        filled.experience.degree = "Betriebswirtschaftslehre"
        filled.weights.degree = 0.08
        line, dimension = _degree_prompt_parts(filled)
        self.assertIn("Betriebswirtschaftslehre", line)
        self.assertIn("Studiengang", dimension)


def _vectors_at(cosine: float, count: int) -> list[list[float]]:
    """Unit vectors whose last entry has the given cosine against each earlier one."""
    sine = math.sqrt(max(0.0, 1.0 - cosine * cosine))
    vectors = [[1.0, 0.0] for _ in range(count)]
    if count:
        vectors[-1] = [cosine, sine]
    return vectors


class TestExtractedGrades(unittest.TestCase):
    def _profile(self):
        profile = PROFILE.model_copy(deep=True)
        profile.experience.degree = "Bachelor (IBA)"
        profile.experience.focus = "data analysis"
        profile.experience.skills = ["Python", "SQL", "APIs", "pandas"]
        return profile

    def _rubric(self, **kwargs) -> RubricScores:
        base = dict(skills=8, seniority=5, domain=8, language=10, location=10, degree=10)
        base.update(kwargs)
        return RubricScores(**base)

    def test_engineering_fields_cannot_score_ten(self):
        from jobagent.score import finish_score

        rubric = self._rubric(
            required_degree_fields=[
                "Ingenieurwesen",
                "Wirtschaftsingenieurwesen",
                "Wirtschaftsinformatik",
            ],
        )
        with mock.patch("jobagent.llm.embed", return_value=_vectors_at(0.40, 4)) as embed:
            scored = finish_score(job(), Track.STUDENT, self._profile(), rubric)
        embed.assert_called_once()
        self.assertEqual(scored.rubric.degree, 2)

    def test_business_field_stays_ten(self):
        from jobagent.score import finish_score

        profile = self._profile()
        profile.experience.degree_fields = [
            "International Business Administration",
            "Wirtschaftswissenschaften",
        ]
        rubric = self._rubric(degree=0, required_degree_fields=["Wirtschaftswissenschaften"])
        with mock.patch("jobagent.llm.embed") as embed:
            scored = finish_score(job(), Track.STUDENT, profile, rubric)
        embed.assert_not_called()
        self.assertEqual(scored.rubric.degree, 10)

    def test_bwl_posting_matches_an_iba_degree(self):
        from jobagent.score import finish_score

        rubric = self._rubric(required_degree_fields=["BWL"])
        with mock.patch("jobagent.llm.embed") as embed:
            scored = finish_score(job(), Track.STUDENT, self._profile(), rubric)
        embed.assert_not_called()
        self.assertEqual(scored.rubric.degree, 10)

    def test_the_same_engineering_field_scores_ten(self):
        from jobagent.score import finish_score

        profile = self._profile()
        profile.experience.degree = "Maschinenbau"
        profile.experience.degree_fields = ["Maschinenbau"]
        rubric = self._rubric(required_degree_fields=["Maschinenbau"])
        with mock.patch("jobagent.llm.embed") as embed:
            scored = finish_score(job(), Track.STUDENT, profile, rubric)
        embed.assert_not_called()
        self.assertEqual(scored.rubric.degree, 10)

    def test_a_close_field_cosine_scores_eight(self):
        from jobagent.score import finish_score

        profile = self._profile()
        profile.experience.degree = "Maschinenbau"
        profile.experience.degree_fields = ["Maschinenbau"]
        rubric = self._rubric(required_degree_fields=["Ingenieurwesen"])
        with mock.patch("jobagent.llm.embed", return_value=_vectors_at(0.88, 2)):
            scored = finish_score(job(), Track.STUDENT, profile, rubric)
        self.assertEqual(scored.rubric.degree, 8)

    def test_a_distant_field_cosine_scores_two(self):
        from jobagent.score import finish_score

        rubric = self._rubric(required_degree_fields=["Ingenieurwesen"])
        with mock.patch("jobagent.llm.embed", return_value=_vectors_at(0.40, 2)):
            scored = finish_score(job(), Track.STUDENT, self._profile(), rubric)
        self.assertEqual(scored.rubric.degree, 2)

    def test_an_empty_person_list_uses_the_degree_label(self):
        from jobagent.score import finish_score

        profile = self._profile()
        profile.experience.degree_fields = []
        rubric = self._rubric(required_degree_fields=["Wirtschaftswissenschaften"])
        with mock.patch("jobagent.llm.embed") as embed:
            scored = finish_score(job(), Track.STUDENT, profile, rubric)
        embed.assert_not_called()
        self.assertEqual(scored.rubric.degree, 10)

    def test_two_of_six_tools_cannot_stay_at_eight(self):
        from jobagent.score import finish_score

        rubric = RubricScores(
            skills=8,
            seniority=5,
            domain=8,
            language=10,
            location=10,
            degree=10,
            required_skills=[
                "Python",
                "APIs",
                "Plant Simulation",
                "Physics AI",
                "Microservices",
                "PLM",
            ],
        )
        scored = finish_score(job(), Track.STUDENT, self._profile(), rubric)
        self.assertEqual(scored.rubric.skills, 3)

    def test_empty_lists_leave_the_model_grades(self):
        from jobagent.score import finish_score

        rubric = RubricScores(skills=8, seniority=5, domain=8, language=10, location=10, degree=7)
        scored = finish_score(job(), Track.STUDENT, self._profile(), rubric)
        self.assertEqual(scored.rubric.degree, 7)
        self.assertEqual(scored.rubric.skills, 8)

    def test_reason_matches_python_degree_not_the_model_draft(self):
        from jobagent.score import finish_score

        profile = self._profile()
        profile.experience.degree_fields = ["Wirtschaftswissenschaften"]
        rubric = self._rubric(
            degree=2,
            reason="Candidate meets most requirements but lacks specific degree alignment.",
            required_degree_fields=["Betriebswirtschaftslehre"],
        )
        with mock.patch("jobagent.llm.embed") as embed:
            scored = finish_score(job(), Track.STUDENT, profile, rubric)
        embed.assert_not_called()
        self.assertEqual(scored.rubric.degree, 10)
        self.assertIn("aligned degree", scored.rubric.reason)
        self.assertNotIn("lacks", scored.rubric.reason.lower())

    def test_embed_failure_keeps_the_model_degree(self):
        from jobagent.score import finish_score

        rubric = self._rubric(degree=7, required_degree_fields=["Ingenieurwesen"])
        with mock.patch("jobagent.llm.embed", return_value=None):
            scored = finish_score(job(), Track.STUDENT, self._profile(), rubric)
        self.assertEqual(scored.rubric.degree, 7)

    def test_empty_extract_retries_once(self):
        from jobagent.score import score_job

        empty = self._rubric(degree=6, required_degree_fields=[], required_skills=[])
        filled = self._rubric(
            degree=0,
            required_degree_fields=["Wirtschaftswissenschaften"],
            required_skills=["Python", "SQL"],
        )
        calls = {"n": 0}

        def fake_complete(prompt, schema, schema_name=""):
            calls["n"] += 1
            return empty if calls["n"] == 1 else filled

        with mock.patch("jobagent.score.llm.complete_json", side_effect=fake_complete):
            with mock.patch("jobagent.llm.embed"):
                scored = score_job(
                    job(description=GOOD_BODY),
                    Track.STUDENT,
                    self._profile(),
                    "cv text with Python SQL",
                )
        self.assertEqual(calls["n"], 2)
        self.assertIsNotNone(scored)
        self.assertEqual(scored.rubric.degree, 10)
        self.assertNotIn("Requirements not extracted", scored.rubric.reason)

    def test_empty_extract_twice_marks_incomplete(self):
        from jobagent.score import score_job

        empty = self._rubric(degree=6, required_degree_fields=[], required_skills=[])
        with mock.patch("jobagent.score.llm.complete_json", return_value=empty):
            scored = score_job(
                job(description=GOOD_BODY),
                Track.STUDENT,
                self._profile(),
                "cv text",
            )
        self.assertIsNotNone(scored)
        self.assertIn("Requirements not extracted", scored.rubric.reason)


class TestTelegramSplit(unittest.TestCase):
    def test_short_message_untouched(self):
        self.assertEqual(split_message("hello"), ["hello"])

    def test_splits_on_blank_lines_within_limit(self):
        blocks = [f"block {i} {'x' * 200}" for i in range(40)]
        chunks = split_message("\n\n".join(blocks), limit=1000)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 1000)
        # No block may be lost or cut in half.
        rejoined = "\n\n".join(chunks)
        for block in blocks:
            self.assertIn(block, rejoined)

    def test_oversized_single_block_is_hard_split(self):
        chunks = split_message("y" * 2500, limit=1000)
        self.assertEqual(len(chunks), 3)
        self.assertEqual("".join(chunks), "y" * 2500)

    def test_long_block_splits_on_newlines(self):
        line = "<b>job</b> " + "x" * 80
        chunks = split_message("\n".join([line] * 30), limit=500)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 500)
            for part in chunk.split("\n"):
                self.assertTrue(part.startswith("<b>job</b>"))


if __name__ == "__main__":
    unittest.main()
