"""Sidebar weights, the master-keyword bump, and one-posting page text."""

import unittest
from unittest import mock

from jobagent.config import load_template_profile, weights_from_points
from jobagent.match import page_text, resolve_posting, usable_page_text
from jobagent.models import Job, RubricScores, Track
from jobagent.score import finish_score

PROFILE = load_template_profile()


def _rubric(**kwargs) -> RubricScores:
    base = {
        "skills": 8,
        "seniority": 7,
        "domain": 8,
        "language": 9,
        "location": 10,
        "degree": 8,
        "reason": "Strong overlap.",
    }
    return RubricScores(**{**base, **kwargs})


def _job(text: str) -> Job:
    return Job(
        source="manual",
        source_id="1",
        title="Researcher",
        description=text,
        url="https://example.org/job",
    )


class TestWeights(unittest.TestCase):
    def test_points_must_total_100(self):
        with self.assertRaises(ValueError):
            weights_from_points(
                {
                    "skills": 40,
                    "seniority": 20,
                    "domain": 20,
                    "language": 10,
                    "location": 5,
                    "degree": 0,
                }
            )

    def test_points_become_fractions_that_sum_to_one(self):
        weights = weights_from_points(
            {
                "skills": 36,
                "seniority": 18,
                "domain": 18,
                "language": 10,
                "location": 10,
                "degree": 8,
            }
        )
        self.assertAlmostEqual(sum(weights.as_dict().values()), 1.0)
        self.assertAlmostEqual(weights.degree, 0.08)


class TestDegreeFields(unittest.TestCase):
    def test_parse_field_list_accepts_commas_and_newlines(self):
        from jobagent.match import parse_field_list

        self.assertEqual(
            parse_field_list("IBWL, BWL\nWirtschaftswissenschaften"),
            ["IBWL", "BWL", "Wirtschaftswissenschaften"],
        )

    def test_person_degree_fields_unions_label_and_list(self):
        from jobagent.match import person_degree_fields

        profile = PROFILE.model_copy(deep=True)
        profile.experience.degree = "Bachelor (IBA)"
        profile.experience.degree_fields = [
            "IBWL",
            "BWL",
            "Wirtschaftswissenschaften",
            "Betriebswirtschaftslehre",
        ]
        held = person_degree_fields(profile)
        self.assertIn("Bachelor (IBA)", held)
        self.assertIn("IBWL", held)
        self.assertIn("BWL", held)

    def test_iba_label_still_counts_when_fields_are_set(self):
        from jobagent.match import degree_field_met

        profile = PROFILE.model_copy(deep=True)
        profile.experience.degree = "Bachelor (IBA)"
        profile.experience.degree_fields = ["IBWL", "BWL"]
        self.assertTrue(degree_field_met("Wirtschaftswissenschaften", profile))
        self.assertTrue(degree_field_met("Betriebswirtschaftslehre", profile))

    def test_ibwl_gloss_matches_business_fields(self):
        from jobagent.match import fields_align

        self.assertTrue(fields_align("Wirtschaftswissenschaften", "IBWL"))


class TestMasterKeyword(unittest.TestCase):
    def _profile(self, words: list[str]):
        profile = PROFILE.model_copy(deep=True)
        profile.filters.master_keywords = words
        return profile

    def test_one_keyword_adds_ten_once(self):
        profile = self._profile(["gentrification", "immobilien"])
        rubric = _rubric()
        job = _job("A study of gentrification and immobilien markets in Leipzig. " * 5)
        scored = finish_score(job, Track.FULLTIME, profile, rubric)
        base = rubric.weighted(profile.weights.as_dict())
        self.assertAlmostEqual(scored.fit_raw, min(100.0, base + 10), places=1)
        self.assertEqual(scored.master_keyword, "gentrification")

    def test_no_keyword_leaves_the_fit_unchanged(self):
        profile = self._profile([])
        rubric = _rubric()
        job = _job("A study of gentrification in Leipzig. " * 5)
        scored = finish_score(job, Track.FULLTIME, profile, rubric)
        base = rubric.weighted(profile.weights.as_dict())
        self.assertAlmostEqual(scored.fit_raw, base, places=1)
        self.assertEqual(scored.master_keyword, "")

    def test_formal_blocker_stays_at_the_cap(self):
        profile = self._profile(["gentrification"])
        rubric = _rubric(disqualifiers=["Approbation als Arzt erforderlich"])
        job = _job("Gentrification research. Approbation als Arzt erforderlich. " * 5)
        scored = finish_score(job, Track.FULLTIME, profile, rubric)
        self.assertEqual(scored.fit_raw, float(profile.scoring.disqualifier_cap))
        self.assertEqual(scored.master_keyword, "gentrification")


class TestPageText(unittest.TestCase):
    def test_visible_posting_text_drops_script_and_nav(self):
        body = "Python SQL statistics and research methods. " * 20
        html = (
            "<html><script>var secret=1</script><nav>Home</nav>"
            f"<article><h1>Data Analyst</h1><p>{body}</p></article></html>"
        )
        text = page_text(html)
        self.assertIn("Data Analyst", text)
        self.assertIn("Python", text)
        self.assertNotIn("secret", text)
        self.assertNotIn("Home", text)
        self.assertTrue(usable_page_text(html))

    def test_short_page_is_not_a_description(self):
        self.assertEqual(usable_page_text("<html><body><p>Login</p></body></html>"), "")

    def test_empty_page_falls_back_to_pasted_text(self):
        pasted = "Werkstudent data analysis with Python and SQL. " * 8
        with mock.patch("jobagent.match.fetch_posting_text", return_value=""):
            text, note = resolve_posting("https://example.org/job", pasted)
        self.assertEqual(text, pasted.strip())
        self.assertIn("did not include", note)


class TestMatchPosting(unittest.TestCase):
    def test_job_skills_are_met_or_missing_against_the_cv_profile(self):
        from jobagent.match import JobProfile, ProfileComparison, RequirementVerdict, match_posting
        from jobagent.models import RubricScores

        job = JobProfile(
            title="Data Analyst",
            company="Deloitte",
            locations=["Berlin", "Leipzig"],
            employment="full-time",
            degree="Wirtschaftswissenschaften",
            languages=["Deutsch sehr gut", "Englisch sehr gut"],
            skills=["Python", "SQL", "Kubernetes"],
        )
        comparison = ProfileComparison(
            verdicts=[
                RequirementVerdict(item="Python", met=True),
                RequirementVerdict(item="SQL", met=True),
                RequirementVerdict(item="Deutsch sehr gut", met=True),
                RequirementVerdict(item="Wirtschaftswissenschaften", met=True),
                RequirementVerdict(item="full-time", met=True),
                RequirementVerdict(item="Berlin, Leipzig", met=True),
            ]
        )
        rubric = RubricScores(
            skills=7,
            seniority=7,
            domain=8,
            language=9,
            location=8,
            reason="Python and SQL match; Kubernetes does not.",
        )

        def fake(prompt, schema, schema_name="", max_tokens=700):
            if schema_name == "job_profile":
                return job
            if schema_name == "profile_comparison":
                return comparison
            return rubric

        with mock.patch("jobagent.match.llm.complete_json", side_effect=fake):
            result = match_posting(
                PROFILE,
                "Python SQL pandas",
                "Consultant Data. Requirements: Python, SQL, Kubernetes.",
                Track.FULLTIME,
            )
        self.assertEqual(result["error"], "")
        self.assertEqual(result["job"]["title"], "Data Analyst")
        self.assertIn("Python", result["met"])
        self.assertIn("SQL", result["met"])
        self.assertIn("Kubernetes", result["missing"])
        self.assertGreater(result["score"], 0)
        factors = result["factors"]
        self.assertGreater(len(factors), 0)
        by_name = {factor["name"]: factor for factor in factors}
        self.assertEqual(by_name["skills"]["grade"], 7)
        for factor in factors:
            self.assertAlmostEqual(
                factor["points"],
                10.0 * factor["weight"] * factor["grade"],
                places=2,
            )
        self.assertAlmostEqual(
            result["weighted_fit"],
            round(sum(factor["points"] for factor in factors), 2),
        )
        self.assertIn("visa_multiplier", result)
        self.assertIn("blocker_cap_applied", result)

    def test_same_skill_and_the_business_degree_are_met_once(self):
        from jobagent.match import JobProfile, RequirementVerdict, align_verdicts

        profile = PROFILE.model_copy(deep=True)
        profile.experience.degree = "Bachelor (IBA)"
        profile.experience.focus = "Data Science"
        profile.identity.home_city = "Berlin"
        profile.identity.relocate_within_germany = True
        job = JobProfile(
            title="Consultant Data Analytics",
            locations=["Düsseldorf", "Berlin", "Leipzig"],
            degree="(Wirtschafts-)Informatik, Wirtschaftswissenschaften, Mathematik oder vergleichbar",
            skills=["Data Analytics", "Datenanalysen", "Kubernetes"],
        )
        met, missing = align_verdicts(
            job,
            [RequirementVerdict(item=item, met=False) for item in job.skills],
            profile,
        )
        self.assertIn("Data Analytics", met)
        self.assertNotIn("Datenanalysen", met)
        self.assertNotIn("Datenanalysen", missing)
        self.assertIn(job.degree, met)
        self.assertTrue(any("Berlin" in item for item in met))
        self.assertEqual(missing, ["Kubernetes"])

    def test_a_tool_already_met_is_removed_from_missing_examples(self):
        from jobagent.match import JobProfile, RequirementVerdict, align_verdicts

        profile = PROFILE.model_copy(deep=True)
        profile.experience.skills = ["SQL", "Python"]
        aggregation = "Datenaggregationen (z. B. SQL, Spark)"
        databases = "Datenbanken (z. B. SQL-, NoSQL-, Vektor- oder Graphdatenbanken)"
        job = JobProfile(skills=[aggregation, databases, "SQL"])
        met, missing = align_verdicts(
            job,
            [
                RequirementVerdict(item=aggregation, met=True),
                RequirementVerdict(item=databases, met=False),
                RequirementVerdict(item="SQL", met=False),
            ],
            profile,
        )
        self.assertIn(aggregation, met)
        self.assertNotIn("SQL", missing)
        self.assertEqual(len(missing), 1)
        self.assertNotRegex(missing[0], r"(?<![A-Za-z])SQL")
        self.assertIn("NoSQL", missing[0])
        self.assertIn("Vektor", missing[0])
        self.assertIn("Graphdatenbanken", missing[0])

    def test_an_example_list_moves_to_met_when_every_example_is_covered(self):
        from jobagent.match import JobProfile, RequirementVerdict, align_verdicts

        profile = PROFILE.model_copy(deep=True)
        profile.experience.skills = ["SQL"]
        databases = "Datenbanken (z. B. SQL)"
        job = JobProfile(skills=["SQL", databases])
        met, missing = align_verdicts(
            job,
            [
                RequirementVerdict(item="SQL", met=True),
                RequirementVerdict(item=databases, met=False),
            ],
            profile,
        )
        self.assertIn("SQL", met)
        self.assertIn(databases, met)
        self.assertEqual(missing, [])
