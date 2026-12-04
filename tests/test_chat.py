"""ProfileCard, chat tools, and a scripted ReAct routing check."""

import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

from jobagent import db
from jobagent.brief import SearchBrief
from jobagent.chat import (
    DEFAULT_RESULT_LIMIT,
    RECENT_MATCHES_NOTE,
    STORED_MATCHES_NOTE,
    ChatSession,
    ChatTurn,
    ProfileCard,
    apply_profile_edits,
    apply_scope,
    audit_filter_reasons,
    build_agent,
    build_profile_card,
    build_search_requirements,
    display_limit_from_text,
    ensure_profile_card,
    ensure_scope,
    format_query_cost,
    list_scored_jobs,
    make_tools,
    matching_explanation,
    merge_ranked_results,
    parse_turn,
    run_named_tool,
    run_search,
    run_turn,
    summarize_results,
    tool_help,
)
from jobagent.config import load_profile, load_template_profile, save_profile
from jobagent.models import Job, RubricScores, ScoredJob, Track, VisaVerdict
from jobagent.normalize import dedupe_key
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import Runnable

PROFILE = load_template_profile()


class ScriptedChatModel(FakeMessagesListChatModel):
    """FakeMessagesListChatModel does not implement bind_tools; ReAct needs it."""

    def bind_tools(self, tools, **kwargs) -> Runnable:  # noqa: ANN001
        return self


FAKE_STATE = {
    "fetched": 12,
    "scored": 2,
    "cost_usd": 0.012,
    "errors": [],
    "brief": {"degree": "BWL"},
    "overlay": PROFILE.model_dump(mode="json"),
    "digest_markdown": "# Matching jobs\n\n1. [74] Data Analyst",
    "results": [
        {
            "title": "Data Analyst",
            "company": "Acme",
            "location": "Berlin",
            "score": 74.0,
            "fit_raw": 74.0,
            "weighted_fit": 74.0,
            "url": "https://example.org/job",
            "reason": "BWL and analytics overlap",
            "track": "fulltime",
            "visa_state": "unknown",
            "visa_reason": "confirm sponsorship",
            "visa_multiplier": 0.9,
            "skills": 8,
            "seniority": 7,
            "domain": 8,
            "language": 5,
            "location_score": 9,
            "factors": [
                {"name": "skills", "grade": 8, "weight": 0.4, "points": 32.0},
                {"name": "seniority", "grade": 7, "weight": 0.2, "points": 14.0},
                {"name": "domain", "grade": 8, "weight": 0.2, "points": 16.0},
                {"name": "language", "grade": 5, "weight": 0.1, "points": 5.0},
                {"name": "location", "grade": 9, "weight": 0.1, "points": 9.0},
            ],
            "master_keyword": "",
            "master_bump": 0.0,
        }
    ],
}


def _session(**kwargs) -> ChatSession:
    profile = PROFILE.model_copy(deep=True)
    profile.experience.skills = []
    defaults = dict(
        cv_text="Python SQL Tableau Betriebswirtschaftslehre Berlin",
        profile=profile,
        skill_extractor=lambda cv: ["Python", "SQL", "Tableau"],
        brief_extractor=lambda cv, msgs: SearchBrief(),
    )
    defaults.update(kwargs)
    return ChatSession(**defaults)


def _seed_scored(path: Path, location: str, source_id: str, track: Track, score: float) -> None:
    job = Job(
        source="t",
        source_id=source_id,
        title=f"{location} Analyst",
        company="Acme",
        location=location,
        url=f"https://example.org/{source_id}",
        description="Python SQL analytics in Germany. " * 20,
    )
    rubric = RubricScores(
        skills=8,
        seniority=7,
        domain=7,
        language=8,
        location=8,
        reason="skills overlap",
    )
    item = ScoredJob(
        job=job,
        track=track,
        cosine=0.8,
        rubric=rubric,
        fit_raw=score,
        visa=VisaVerdict(state="unknown", reason="confirm sponsorship"),
        score=score,
        scored_at=datetime.now(),
    )
    with db.connect(path) as conn:
        db.upsert_job(conn, job, dedupe_key(job), track.value)
        db.save_score(conn, item, run_id=None, model="test")


class TestProfileCard(unittest.TestCase):
    def test_show_profile_uses_toml_name_and_extracted_skills(self):
        session = _session()
        card = build_profile_card(session)
        self.assertIsInstance(card, ProfileCard)
        self.assertEqual(card.name, PROFILE.identity.name)
        self.assertEqual(card.home_city, PROFILE.identity.home_city)
        self.assertEqual(card.skills, ["Python", "SQL", "Tableau"])
        self.assertIn("german", card.languages)
        self.assertTrue(card.queries)
        dumped = json.loads(card.model_dump_json())
        self.assertEqual(dumped["skills"], ["Python", "SQL", "Tableau"])

    def test_prefers_saved_toml_skills(self):
        profile = PROFILE.model_copy(deep=True)
        profile.experience.skills = ["R", "Excel"]
        session = _session(profile=profile)
        card = build_profile_card(session)
        self.assertEqual(card.skills, ["R", "Excel"])

    def test_overlay_degree_from_brief(self):
        session = _session(
            brief_extractor=lambda cv, msgs: SearchBrief(
                degree="Betriebswirtschaftslehre",
                name="Alex Example",
            )
        )
        card = build_profile_card(session)
        self.assertEqual(card.name, "Alex Example")
        self.assertEqual(card.degree, "Betriebswirtschaftslehre")

    def test_skills_cached_on_session(self):
        calls = []

        def extractor(cv: str) -> list[str]:
            calls.append(cv)
            return ["Python"]

        session = _session(skill_extractor=extractor)
        build_profile_card(session)
        build_profile_card(session)
        self.assertEqual(len(calls), 1)


class TestEditProfile(unittest.TestCase):
    def test_add_and_remove_skills_writes_toml(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.toml"
            session = _session(profile_path=path)
            apply_profile_edits(
                session,
                add_skills=["Java"],
                persist=True,
            )
            card = apply_profile_edits(
                session,
                remove_skills=["java"],
                add_skills=["Tableau"],
                persist=True,
            )
            self.assertIn("Tableau", card.skills)
            self.assertNotIn("Java", card.skills)
            self.assertNotIn("Java", session.scope.skill_adds)
            save_profile(session.profile, path)
            reloaded = load_profile(path)
            self.assertEqual(reloaded.experience.skills, [])
            self.assertEqual(reloaded.identity.name, PROFILE.identity.name)

    def test_add_remove_queries_and_city(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.toml"
            session = _session(profile_path=path, fulltime_enabled=True, student_enabled=True)
            before = session.profile.model_copy(deep=True)
            card = apply_profile_edits(
                session,
                add_queries=["Product Analyst"],
                remove_queries=["Data Scientist"],
                home_city="Hamburg",
                persist=True,
            )
            self.assertIn("Product Analyst", card.queries)
            self.assertNotIn("Data Scientist", card.queries)
            self.assertEqual(card.search_cities, ["Hamburg"])
            self.assertEqual(card.home_city, PROFILE.identity.home_city)
            save_profile(session.profile, path)
            reloaded = load_profile(path)
            self.assertEqual(reloaded.identity.home_city, before.identity.home_city)
            self.assertEqual(reloaded.search.fulltime_queries, before.search.fulltime_queries)

    def test_save_profile_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.toml"
            original = PROFILE.model_copy(deep=True)
            original.experience.skills = ["Python", "SQL"]
            original.search.boards.personio = ["acme"]
            save_profile(original, path)
            loaded = load_profile(path)
            self.assertEqual(loaded.identity.name, original.identity.name)
            self.assertEqual(loaded.experience.skills, ["Python", "SQL"])
            self.assertEqual(loaded.weights.skills, original.weights.skills)
            self.assertEqual(loaded.search.boards.personio, ["acme"])
            self.assertEqual(loaded.search.boards.greenhouse, [])


class TestExplainAndSearch(unittest.TestCase):
    def test_explain_empty(self):
        summary = summarize_results([])
        self.assertEqual(summary.count, 0)
        self.assertIn("No search", summary.note)

    def test_explain_top_titles_and_visa(self):
        summary = summarize_results(FAKE_STATE["results"])
        self.assertEqual(summary.count, 1)
        self.assertEqual(summary.top_titles, ["Data Analyst"])
        self.assertEqual(summary.scores, [74.0])
        self.assertTrue(any("unknown" in flag for flag in summary.visa_flags))
        self.assertEqual(len(summary.jobs), 1)
        job = summary.jobs[0]
        self.assertEqual(job.title, "Data Analyst")
        self.assertEqual(len(job.factors), 5)
        self.assertAlmostEqual(sum(f.points for f in job.factors), 76.0, places=1)
        self.assertEqual(job.factors[0].name, "skills")
        self.assertEqual(job.factors[0].grade, 8)

    def test_explain_recomputes_factors_from_grades_when_missing(self):
        row = {
            "title": "Analyst",
            "score": 50.0,
            "skills": 5,
            "seniority": 5,
            "domain": 5,
            "language": 5,
            "location_score": 5,
        }
        weights = {
            "skills": 0.40,
            "seniority": 0.20,
            "domain": 0.20,
            "language": 0.10,
            "location": 0.10,
        }
        summary = summarize_results([row], weights=weights)
        self.assertEqual(len(summary.jobs[0].factors), 5)
        self.assertAlmostEqual(summary.jobs[0].weighted_fit or 0, 50.0, places=1)

    def test_search_jobs_stores_results_and_locked_profile(self):
        session = _session()
        with mock.patch("jobagent.graph.run_interactive", return_value=FAKE_STATE) as mocked:
            state = run_search(session, "Berlin Werkstudent data jobs")
        self.assertEqual(state["scored"], 2)
        self.assertEqual(len(session.last_results), 1)
        self.assertEqual(session.last_results[0]["title"], "Data Analyst")
        cv_text, messages = mocked.call_args.args[:2]
        self.assertIn("User-locked skills: Python, SQL, Tableau", cv_text)
        self.assertTrue(any("User-locked profile" in m for m in messages))

    def test_tool_names(self):
        names = [t.name for t in make_tools(_session())]
        self.assertEqual(
            names,
            [
                "show_profile",
                "show_search_requirements",
                "edit_profile",
                "set_scope",
                "search_jobs",
                "list_scored",
                "explain_results",
                "audit_filters",
                "how_matching",
            ],
        )

    def test_build_search_requirements_includes_weights_and_degree(self):
        session = _session()
        session.profile.experience.degree = "Bachelor (IBA)"
        session.profile.experience.degree_fields = ["IBWL", "BWL"]
        scope = ensure_scope(session)
        scope.master_keywords = ["gentrification"]
        scope.locations = ["Berlin"]
        card = build_search_requirements(session)
        self.assertEqual(card.degree, "Bachelor (IBA)")
        self.assertEqual(card.degree_fields, ["IBWL", "BWL"])
        self.assertEqual(card.master_keywords, ["gentrification"])
        self.assertEqual(card.locations, ["Berlin"])
        self.assertIn("skills", card.weights)
        self.assertIn("PROFILE_TOML", card.note)

    def test_show_search_requirements_tool_payload(self):
        session = _session()
        scope = ensure_scope(session)
        scope.master_keywords = ["causal"]
        model = ScriptedChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "show_search_requirements",
                            "args": {},
                            "id": "call_req",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Here are your search requirements."),
            ]
        )
        turn = run_turn(session, "what are my search requirements?", model=model)
        self.assertEqual(turn.tool_name, "show_search_requirements")
        self.assertIsNotNone(turn.payload)
        self.assertEqual(turn.payload["master_keywords"], ["causal"])
        self.assertIn("weights", turn.payload)


class TestAgentRouting(unittest.TestCase):
    def test_show_my_profile_calls_show_profile_tool(self):
        session = _session()
        model = ScriptedChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "show_profile",
                            "args": {},
                            "id": "call_profile",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Here is your structured profile."),
            ]
        )
        turn = run_turn(session, "what is my profile?", model=model)
        self.assertEqual(turn.tool_name, "show_profile")
        self.assertIsNotNone(turn.payload)
        self.assertEqual(turn.payload["name"], PROFILE.identity.name)
        self.assertEqual(turn.payload["skills"], ["Python", "SQL", "Tableau"])
        self.assertIn("profile", turn.text.lower())
        self.assertGreaterEqual(turn.prompt_tokens, 0)
        self.assertIn("This query:", format_query_cost(turn))
        tool_names = [m.name for m in session.messages if isinstance(m, ToolMessage)]
        self.assertIn("show_profile", tool_names)

    def test_remove_skill_calls_edit_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.toml"
            session = _session(profile_path=path)
            model = ScriptedChatModel(
                responses=[
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "edit_profile",
                                "args": {"remove_skills": ["Java"]},
                                "id": "call_edit",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(content="Removed Java from your skills."),
                ]
            )
            turn = run_turn(session, "remove Java from my skills", model=model)
        self.assertEqual(turn.tool_name, "edit_profile")
        self.assertIsNotNone(turn.payload)
        self.assertNotIn("Java", turn.payload["skills"])
        self.assertIn("Python", turn.payload["skills"])

    def test_parse_turn_picks_last_tool(self):
        session = _session()
        session.profile_card = ProfileCard(
            name="Ada",
            home_city="Berlin",
            skills=["Python"],
        )
        messages = [
            HumanMessage(content="who am I?"),
            AIMessage(
                content="",
                tool_calls=[{"name": "show_profile", "args": {}, "id": "1", "type": "tool_call"}],
            ),
            ToolMessage(content="{}", name="show_profile", tool_call_id="1"),
            AIMessage(content="Done."),
        ]
        turn = parse_turn(session, messages)
        self.assertEqual(turn.tool_name, "show_profile")
        self.assertEqual(turn.text, "Done.")
        self.assertEqual(turn.payload["name"], "Ada")

    def test_build_agent_has_react_tools(self):
        compiled = build_agent(
            _session(),
            model=ScriptedChatModel(responses=[AIMessage(content="ok")]),
        )
        names = set(compiled.get_graph().nodes)
        self.assertTrue({"agent", "tools"} <= names or "tools" in names)

    def test_only_berlin_calls_set_scope_not_search_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.toml"
            session = _session(profile_path=path)
            model = ScriptedChatModel(
                responses=[
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "set_scope",
                                "args": {
                                    "locations": ["Berlin"],
                                    "include_germany_wide": False,
                                },
                                "id": "call_scope",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "list_scored",
                                "args": {"city": "Berlin"},
                                "id": "call_list",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(content="Showing scored Berlin jobs only."),
                ]
            )
            turn = run_turn(session, "only Berlin", model=model)
        names = [message.name for message in session.messages if isinstance(message, ToolMessage)]
        self.assertIn("set_scope", names)
        self.assertIn("list_scored", names)
        self.assertNotIn("search_jobs", names)
        self.assertEqual(turn.tool_name, "list_scored")
        self.assertFalse(session.scope.include_germany_wide)
        self.assertEqual(session.scope.locations, ["Berlin"])
        self.assertEqual(session.profile.identity.home_city, PROFILE.identity.home_city)


class TestGroundedTools(unittest.TestCase):
    def test_set_scope_persists_germany_wide_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.toml"
            session = _session(profile_path=path)
            before = session.profile.model_copy(deep=True)
            save_profile(before, path)
            scope = apply_scope(
                session,
                locations=["Berlin"],
                include_germany_wide=False,
            )
            self.assertFalse(scope["include_germany_wide"])
            self.assertEqual(scope["locations"], ["Berlin"])
            loaded = load_profile(path)
            self.assertEqual(loaded.search.locations, before.search.locations)
            self.assertEqual(loaded.search.include_germany_wide, before.search.include_germany_wide)
            self.assertEqual(session.scope.locations, ["Berlin"])

    def test_list_scored_city_filter_ignores_germany_wide(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "jobs.db"
            _seed_scored(db_path, "Berlin", "b1", Track.FULLTIME, 80.0)
            _seed_scored(db_path, "München", "m1", Track.FULLTIME, 90.0)
            session = _session(db_path=db_path)
            session.profile.search.include_germany_wide = True
            rows = list_scored_jobs(session, city="Berlin")
        titles = [row["title"] for row in rows]
        self.assertTrue(any("Berlin" in title for title in titles))
        self.assertFalse(any("München" in title or "Munchen" in title for title in titles))
        self.assertEqual(rows[0]["location"], "Berlin")

    def test_stored_scores_follow_weights_and_master_keywords(self):
        from jobagent.config import weights_from_points

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "jobs.db"
            job = Job(
                source="t",
                source_id="ibwl",
                title="Berlin Analyst",
                company="Acme",
                location="Berlin",
                url="https://example.org/ibwl",
                description="Python SQL IBWL analytics in Berlin. " * 20,
            )
            rubric = RubricScores(
                skills=8, seniority=2, domain=2, language=2, location=2, reason="fit"
            )
            item = ScoredJob(
                job=job,
                track=Track.FULLTIME,
                rubric=rubric,
                fit_raw=10.0,
                visa=VisaVerdict(state="not_applicable", reason=""),
                score=10.0,
                scored_at=datetime.now(),
            )
            with db.connect(db_path) as conn:
                db.upsert_job(conn, job, dedupe_key(job), Track.FULLTIME.value)
                db.save_score(conn, item, run_id=None, model="test")
            session = _session(db_path=db_path)
            session.profile.filters.master_keywords = ["IBWL"]
            session.profile.weights = weights_from_points(
                {
                    "skills": 100,
                    "seniority": 0,
                    "domain": 0,
                    "language": 0,
                    "location": 0,
                    "degree": 0,
                }
            )
            rows = list_scored_jobs(session)
            with db.connect(db_path) as conn:
                stored = db.load_scored(conn)[0]
        self.assertEqual(rows[0]["master_keyword"], "IBWL")
        self.assertNotEqual(rows[0]["score"], 10.0)
        self.assertEqual(stored.score, 10.0)
        self.assertGreater(rows[0]["score"], stored.score)

    def test_how_matching_mentions_embeddings(self):
        payload = matching_explanation(_session())
        blob = payload["text"].lower()
        self.assertIn("embedding", blob)
        self.assertIn("cosine", blob)
        self.assertIn("already-scored", blob)
        self.assertIn("embedding", payload["embed_model"])

    def test_audit_filters_counts_reasons(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "jobs.db"
            job = Job(
                source="t",
                source_id="x",
                title="Baker",
                location="München",
                description="B",
            )
            with db.connect(db_path) as conn:
                db.upsert_job(conn, job, dedupe_key(job), Track.FULLTIME.value)
                db.set_filter_reason(conn, job.job_id, "location_out_of_scope:München")
            session = _session(db_path=db_path)
            payload = audit_filter_reasons(session)
        self.assertEqual(payload["total_jobs"], 1)
        self.assertEqual(payload["scored"], 0)
        self.assertEqual(payload["reasons"][0]["reason"], "location_out_of_scope:München")
        self.assertEqual(payload["reasons"][0]["count"], 1)
        self.assertIn("include_germany_wide", payload["scope"])

    def test_run_search_falls_back_to_stored_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "jobs.db"
            _seed_scored(db_path, "Berlin", "b1", Track.FULLTIME, 74.0)
            _seed_scored(db_path, "München", "m1", Track.FULLTIME, 91.0)
            session = _session(db_path=db_path)
            apply_scope(
                session,
                locations=["Berlin"],
                include_germany_wide=False,
                include_remote=False,
                persist=False,
            )
            overlay = session.overlay.model_dump(mode="json")
            empty = {
                "fetched": 303,
                "scored": 0,
                "cost_usd": 0.0,
                "errors": [],
                "brief": {},
                "overlay": overlay,
                "results": [],
            }
            with mock.patch("jobagent.graph.run_interactive", return_value=empty):
                state = run_search(session, "only Berlin")
        self.assertEqual(state["note"], STORED_MATCHES_NOTE)
        self.assertEqual(len(session.last_results), 1)
        self.assertEqual(session.last_results[0]["location"], "Berlin")
        self.assertEqual(state["scored"], 0)
        self.assertEqual(state["limit"], DEFAULT_RESULT_LIMIT)

    def test_display_limit_from_text(self):
        self.assertEqual(display_limit_from_text(""), DEFAULT_RESULT_LIMIT)
        self.assertEqual(display_limit_from_text("jobs in Berlin"), DEFAULT_RESULT_LIMIT)
        self.assertEqual(display_limit_from_text("show me 35 best suitable jobs in Berlin"), 35)
        self.assertEqual(display_limit_from_text("top 10 openings"), 10)
        self.assertEqual(display_limit_from_text("find 3 jobs"), 3)

    def test_merge_ranked_results_prefers_primary_and_limits(self):
        primary = [{"job_id": "a", "score": 70.0}, {"job_id": "b", "score": 90.0}]
        secondary = [{"job_id": "a", "score": 50.0}, {"job_id": "c", "score": 80.0}]
        merged = merge_ranked_results(primary, secondary, limit=2)
        self.assertEqual([row["job_id"] for row in merged], ["b", "c"])
        self.assertEqual(merged[1]["score"], 80.0)

    def test_list_scored_skips_jobs_older_than_three_days(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "jobs.db"
            _seed_scored(db_path, "Berlin", "new", Track.FULLTIME, 70.0)
            _seed_scored(db_path, "Berlin", "old", Track.FULLTIME, 95.0)
            old_seen = (datetime.now() - timedelta(days=10)).isoformat(timespec="seconds")
            with db.connect(db_path) as conn:
                conn.execute(
                    "UPDATE jobs SET first_seen = ?, last_seen = ? WHERE source_id = ?",
                    (old_seen, old_seen, "old"),
                )
            session = _session(db_path=db_path)
            rows = list_scored_jobs(session, city="Berlin")
        self.assertEqual([row["job_id"] for row in rows], ["t:new"])

    def test_run_search_merges_fresh_with_recent_stored(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "jobs.db"
            _seed_scored(db_path, "Berlin", "stored", Track.FULLTIME, 60.0)
            session = _session(db_path=db_path)
            apply_scope(
                session,
                locations=["Berlin"],
                include_germany_wide=False,
                include_remote=False,
                persist=False,
            )
            fresh = [
                {
                    "job_id": "t:fresh",
                    "title": "Fresh Analyst",
                    "location": "Berlin",
                    "score": 88.0,
                    "track": "fulltime",
                }
            ]
            overlay = session.overlay.model_dump(mode="json")
            payload = {
                "fetched": 10,
                "scored": 1,
                "cost_usd": 0.01,
                "errors": [],
                "brief": {},
                "overlay": overlay,
                "results": fresh,
            }
            with mock.patch("jobagent.graph.run_interactive", return_value=payload):
                state = run_search(session, "show me 35 best suitable jobs in Berlin")
        ids = [row["job_id"] for row in state["results"]]
        self.assertEqual(state["note"], RECENT_MATCHES_NOTE)
        self.assertEqual(state["limit"], 35)
        self.assertIn("t:fresh", ids)
        self.assertIn("t:stored", ids)
        self.assertIn("status_line", state)
        self.assertIn("limit 35", state["status_line"])
        self.assertIn("showing 2", state["status_line"])

    def test_leipzig_notes_drop_remote_berlin(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "jobs.db"
            _seed_scored(db_path, "Leipzig", "l1", Track.STUDENT, 70.0)
            berlin = Job(
                source="t",
                source_id="b-remote",
                title="Berlin Analyst",
                company="PwC",
                location="Berlin, 10117",
                remote=True,
                url="https://example.org/b",
                description="Python SQL analytics. " * 20,
            )
            rubric = RubricScores(
                skills=8, seniority=7, domain=7, language=8, location=8, reason="fit"
            )
            item = ScoredJob(
                job=berlin,
                track=Track.STUDENT,
                rubric=rubric,
                fit_raw=84.0,
                visa=VisaVerdict(state="unknown", reason="confirm"),
                score=84.0,
                scored_at=datetime.now(),
            )
            with db.connect(db_path) as conn:
                db.upsert_job(conn, berlin, dedupe_key(berlin), Track.STUDENT.value)
                db.save_score(conn, item, run_id=None, model="test")
            session = _session(db_path=db_path)
            session.profile.search.include_germany_wide = True
            session.profile.search.include_remote = True
            overlay = session.profile.model_dump(mode="json")
            empty = {
                "fetched": 295,
                "scored": 0,
                "cost_usd": 0.0,
                "errors": [],
                "brief": {},
                "overlay": overlay,
                "results": [],
            }
            with mock.patch("jobagent.graph.run_interactive", return_value=empty):
                state = run_search(session, "show me jobs in Leipzig")
        self.assertFalse(session.overlay.search.include_germany_wide)
        self.assertFalse(session.overlay.search.include_remote)
        self.assertEqual(session.overlay.search.locations, ["Leipzig"])
        self.assertEqual([row["location"] for row in state["results"]], ["Leipzig"])

    def test_search_reads_the_human_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = _session(db_path=Path(tmp) / "jobs.db")
            asked = "student jobs about gentrification. whole germany"
            session.messages.append(HumanMessage(content=asked))
            captured: dict[str, list[str]] = {}

            def fake(cv, messages, **kwargs):
                captured["messages"] = messages
                return {
                    "results": [],
                    "brief": {
                        "request": asked,
                        "topics": ["gentrification"],
                        "student_enabled": True,
                        "fulltime_enabled": False,
                        "include_germany_wide": True,
                    },
                    "fetched": 0,
                    "scored": 0,
                    "errors": [],
                }

            with mock.patch("jobagent.graph.run_interactive", side_effect=fake):
                run_search(session, "student jobs")
        joined = "\n".join(captured["messages"])
        self.assertIn("User message:", joined)
        self.assertIn("gentrification", joined)
        self.assertNotIn("Include student roles", joined)
        self.assertTrue(session.scope.include_germany_wide)
        self.assertNotIn("gentrification", session.scope.student_queries)
        self.assertNotIn("gentrification", session.scope.fulltime_queries)
        self.assertNotIn("gentrification", session.profile.search.student_queries)
        self.assertEqual(session.brief.topics, ["gentrification"])


class TestProfileCardFallback(unittest.TestCase):
    def test_prose_profile_answer_still_gets_the_card(self):
        session = ChatSession(
            profile=PROFILE, overlay=PROFILE.model_copy(deep=True), cv_text="Python SQL"
        )
        turn = ChatTurn(text="Here is your profile.")
        out = ensure_profile_card(session, "show me my profile", turn)
        self.assertEqual(out.tool_name, "show_profile")
        self.assertEqual(out.payload["name"], PROFILE.identity.name)

    def test_search_turn_is_not_replaced(self):
        session = ChatSession(
            profile=PROFILE, overlay=PROFILE.model_copy(deep=True), cv_text="Python SQL"
        )
        turn = ChatTurn(text="No jobs.", tool_name="search_jobs", payload={"results": []})
        out = ensure_profile_card(session, "show me my profile and jobs", turn)
        self.assertEqual(out.tool_name, "search_jobs")


class TestToolHelp(unittest.TestCase):
    def test_catalog_matches_make_tools_order(self):
        names = [tool.name for tool in make_tools(ChatSession())]
        self.assertEqual([row[0] for row in tool_help()], names)
        for _name, purpose, example in tool_help():
            self.assertTrue(purpose.strip())
            self.assertTrue(example.strip())

    def test_named_tool_runs_without_a_model(self):
        session = ChatSession(
            profile=PROFILE,
            cv_text="Python SQL",
            skill_extractor=lambda _text: ["Python"],
            brief_extractor=lambda _text, _notes: SearchBrief(name="Alex"),
        )
        turn = run_named_tool(session, "how_matching")
        self.assertEqual(turn.tool_name, "how_matching")
        self.assertIn("real pipeline", turn.payload["text"])
        self.assertEqual(turn.text, "")
