"""Profiler overlay and LangGraph wiring, with the LLM and network mocked."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from jobagent.brief import SearchBrief, apply_brief, geography_from_notes
from jobagent.config import load_template_profile
from jobagent.graph import build_graph, run_interactive
from jobagent.models import Job, ScoredJob, Track

PROFILE = load_template_profile()


class TestApplyBrief(unittest.TestCase):
    def test_sets_degree_queries_and_city(self):
        brief = SearchBrief(
            degree="Betriebswirtschaftslehre",
            fulltime_queries=["Business Analyst"],
            home_city="Hamburg",
            student_enabled=False,
            fulltime_enabled=True,
        )
        out = apply_brief(PROFILE, brief)
        self.assertEqual(out.experience.degree, "Betriebswirtschaftslehre")
        self.assertEqual(out.search.fulltime_queries, ["Business Analyst"])
        self.assertEqual(out.search.locations, ["Hamburg"])
        self.assertFalse(out.tracks.student_enabled)
        self.assertEqual(out.weights.model_dump(), PROFILE.weights.model_dump())

    def test_degree_fields_are_kept_until_a_brief_names_new_ones(self):
        base = PROFILE.model_copy(deep=True)
        base.experience.degree_fields = ["Maschinenbau"]
        kept = apply_brief(base, SearchBrief(degree="Maschinenbau"))
        self.assertEqual(kept.experience.degree_fields, ["Maschinenbau"])
        replaced = apply_brief(
            base,
            SearchBrief(degree="Maschinenbau", degree_fields=["Ingenieurwesen", "Maschinenbau"]),
        )
        self.assertEqual(replaced.experience.degree_fields, ["Ingenieurwesen", "Maschinenbau"])

    def test_saved_weights_stay_when_the_brief_names_a_degree(self):
        from jobagent.config import weights_from_points

        base = PROFILE.model_copy(deep=True)
        base.weights = weights_from_points(
            {
                "skills": 50,
                "seniority": 10,
                "domain": 10,
                "language": 10,
                "location": 10,
                "degree": 10,
            }
        )
        out = apply_brief(base, SearchBrief(degree="Betriebswirtschaftslehre"))
        self.assertEqual(out.experience.degree, "Betriebswirtschaftslehre")
        self.assertEqual(out.weights.model_dump(), base.weights.model_dump())

    def test_empty_brief_leaves_profile_intact(self):
        out = apply_brief(PROFILE, SearchBrief())
        self.assertEqual(out.search.fulltime_queries, PROFILE.search.fulltime_queries)
        self.assertEqual(out.identity.home_city, PROFILE.identity.home_city)

    def test_germany_wide_false_sticks(self):
        brief = SearchBrief(
            locations=["Berlin"],
            include_germany_wide=False,
            include_remote=True,
        )
        out = apply_brief(PROFILE, brief)
        self.assertFalse(out.search.include_germany_wide)
        self.assertTrue(out.search.include_remote)
        self.assertEqual(out.search.locations, ["Berlin"])
        untouched = apply_brief(PROFILE, SearchBrief(locations=["Hamburg"]))
        self.assertEqual(
            untouched.search.include_germany_wide,
            PROFILE.search.include_germany_wide,
        )

    def test_named_city_turns_wide_and_remote_off(self):
        base = PROFILE.model_copy(deep=True)
        base.search.include_germany_wide = True
        base.search.include_remote = True
        out = apply_brief(base, SearchBrief(locations=["Leipzig"]))
        self.assertEqual(out.search.locations, ["Leipzig"])
        self.assertFalse(out.search.include_germany_wide)
        self.assertFalse(out.search.include_remote)

    def test_explicit_wide_and_remote_stay_on(self):
        out = apply_brief(
            PROFILE,
            SearchBrief(
                locations=["Leipzig"],
                include_germany_wide=True,
                include_remote=True,
            ),
        )
        self.assertTrue(out.search.include_germany_wide)
        self.assertTrue(out.search.include_remote)

    def test_notes_parser_city_remote_and_germany_wide(self):
        city = geography_from_notes("show me jobs in leipzig")
        self.assertEqual(city.locations, ["Leipzig"])
        self.assertFalse(city.include_germany_wide)
        self.assertFalse(city.include_remote)
        remote = geography_from_notes(
            "show me jobs in Leipzig. Remote from other cities can be included too"
        )
        self.assertEqual(remote.locations, ["Leipzig"])
        self.assertFalse(remote.include_germany_wide)
        self.assertTrue(remote.include_remote)
        wide = geography_from_notes("Germany-wide is fine")
        self.assertFalse(wide.locations)
        self.assertTrue(wide.include_germany_wide)
        self.assertIsNone(wide.include_remote)
        whole = geography_from_notes("can be whole germany, not necessary berlin")
        self.assertFalse(whole.locations)
        self.assertTrue(whole.include_germany_wide)
        self.assertIsNone(whole.include_remote)

    def test_several_cities_in_one_request_stay_city_only(self):
        both = geography_from_notes("find me jobs in Berlin and Hamburg")
        self.assertEqual(both.locations, ["Berlin", "Hamburg"])
        self.assertFalse(both.include_germany_wide)
        self.assertFalse(both.include_remote)
        either = geography_from_notes("jobs in Berlin or Hamburg")
        self.assertEqual(either.locations, ["Berlin", "Hamburg"])
        three = geography_from_notes("in Berlin, Hamburg, and Munich")
        self.assertEqual(three.locations, ["Berlin", "Hamburg", "Munich"])
        repeated = geography_from_notes("in Berlin and in Hamburg")
        self.assertEqual(repeated.locations, ["Berlin", "Hamburg"])


class TestUserRequest(unittest.TestCase):
    def test_about_clause_keeps_topics_and_overrides_one_track(self):
        from jobagent.brief import bind_user_request

        text = (
            "find me student jobs which contain something about: gentrification, "
            "real estate research. can be whole germany, not necessary berlin"
        )
        brief = bind_user_request(
            SearchBrief(
                locations=["Leipzig"],
                focus="data analysis",
                fulltime_queries=["Data Analyst"],
                student_enabled=True,
                fulltime_enabled=True,
            ),
            text,
        )
        self.assertEqual(brief.request, text)
        self.assertIn("gentrification", brief.topics)
        self.assertIn("real estate research", brief.topics)
        listed = bind_user_request(
            SearchBrief(),
            "find somw jobs wirt words: gentrification, gentrifizierung, "
            "real estate research, immobilien forschung. can be whole germany, "
            "not necessary berlin.",
        )
        self.assertEqual(
            listed.topics,
            ["gentrification", "gentrifizierung", "real estate research", "immobilien forschung"],
        )
        self.assertTrue(listed.include_germany_wide)
        self.assertEqual(listed.locations, [])
        self.assertIsNone(listed.student_enabled)
        self.assertEqual(brief.locations, [])
        self.assertTrue(brief.include_germany_wide)
        self.assertTrue(brief.student_enabled)
        self.assertFalse(brief.fulltime_enabled)
        self.assertEqual(brief.fulltime_queries, [])

        overlay = apply_brief(PROFILE, brief)
        self.assertTrue(overlay.search.include_germany_wide)
        self.assertFalse(overlay.tracks.fulltime_enabled)
        self.assertTrue(overlay.tracks.student_enabled)
        self.assertIn("gentrification", overlay.search.student_queries)
        self.assertNotIn("gentrification", overlay.search.fulltime_queries)
        self.assertIn("gentrification", overlay.filters.require_keyword_any)
        self.assertIn("real estate research", overlay.filters.require_keyword_any)
        self.assertNotIn("python", [item.lower() for item in overlay.filters.require_keyword_any])

    def test_plain_city_search_does_not_invent_topics(self):
        from jobagent.brief import bind_user_request

        brief = bind_user_request(
            SearchBrief(topics=["Data Analyst"], locations=["Leipzig"]),
            "show me jobs in Leipzig",
        )
        self.assertEqual(brief.topics, [])
        self.assertEqual(brief.locations, ["Leipzig"])
        self.assertIsNone(brief.student_enabled)
        self.assertIsNone(brief.fulltime_enabled)
        overlay = apply_brief(PROFILE, brief)
        self.assertEqual(overlay.filters.require_keyword_any, PROFILE.filters.require_keyword_any)

    def test_silent_message_keeps_sidebar_tracks(self):
        from jobagent.brief import bind_user_request, tracks_from_text

        self.assertEqual(tracks_from_text("find me jobs"), (None, None))
        self.assertEqual(tracks_from_text("student and full-time jobs"), (True, True))
        brief = bind_user_request(SearchBrief(student_enabled=False), "find me jobs")
        self.assertIsNone(brief.student_enabled)
        self.assertIsNone(brief.fulltime_enabled)


class TestGraph(unittest.TestCase):
    def test_mocked_flow_returns_ordered_results(self):
        brief = SearchBrief(degree="BWL", extra_notes="berlin")
        scored = ScoredJob(
            job=Job(
                source="t",
                source_id="1",
                title="Data Analyst",
                company="Acme",
                location="Berlin",
                url="https://example.org/a",
            ),
            track=Track.FULLTIME,
            score=72.0,
        )

        def fake_run(*args, **kwargs):
            raise AssertionError("pipeline.run should not be used; nodes call ingest/score_stage")

        with mock.patch("jobagent.graph.extract_brief", return_value=brief):
            with mock.patch("jobagent.graph.pipeline.ingest", return_value=[]):
                with mock.patch("jobagent.graph.pipeline.filter_stage", return_value=[]):
                    with mock.patch(
                        "jobagent.graph.pipeline.score_stage",
                        return_value=[scored],
                    ) as score_stage:
                        with tempfile.TemporaryDirectory() as tmp:
                            state = run_interactive(
                                "CV text about BWL and Python",
                                ["Berlin, data analyst"],
                                profile=PROFILE,
                                db_path=Path(tmp) / "i.db",
                                dry_run=True,
                            )
        self.assertEqual(state["brief"]["degree"], "BWL")
        self.assertEqual(state["brief"]["request"], "Berlin, data analyst")
        self.assertEqual(len(state["results"]), 1)
        self.assertEqual(state["results"][0]["title"], "Data Analyst")
        self.assertIn("Data Analyst", state["digest_markdown"])
        self.assertEqual(score_stage.call_args.kwargs.get("asked"), "Berlin, data analyst")
        # The judge reloads only rows whose filter_reason is null; this empty DB
        # proves it does not pass the retriever's rejected rows through directly.
        self.assertEqual(score_stage.call_args.args[2], [])

    def test_build_graph_node_order(self):
        compiled = build_graph(profile=PROFILE)
        names = set(compiled.get_graph().nodes)
        for expected in ("profiler", "retriever", "judge", "present"):
            self.assertIn(expected, names)
