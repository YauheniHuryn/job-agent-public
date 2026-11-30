"""End-to-end pipeline test with stubbed network and LLM.

Proves that ingest, dedupe, filtering, scoring, the visa gate, the chance
calculation and digest rendering fit together, and that a second run is
idempotent rather than double-counting.
"""

import contextlib
import io
import json
import logging
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from jobagent import chance as chance_mod
from jobagent import db, digest, filters, score
from jobagent.config import load_profile, load_template_profile
from jobagent.models import Job, RubricScores, Track
from jobagent.normalize import classify_track, dedupe_key, detect_remote
from jobagent.pipeline import RunResult, filter_stage, ingest

PROFILE = load_template_profile()

GOOD_DESCRIPTION = (
    "Wir suchen eine Data Scientist mit Erfahrung in Python, SQL und maschinellem "
    "Lernen. Sie arbeiten an Prognosemodellen und Analysen fuer unser Team in Berlin. "
    "Wir bieten visa sponsorship und relocation support. " * 4
)


class FakeSource:
    def __init__(self, name: str, jobs: list[Job], fail: bool = False) -> None:
        self.name = name
        self.jobs = jobs
        self.fail = fail

    def available(self) -> bool:
        return True

    def fetch(self, profile):
        if self.fail:
            raise RuntimeError("API exploded")
        return list(self.jobs)


def make_job(source="fake", source_id="1", **kwargs) -> Job:
    base = {
        "title": "Data Scientist (m/w/d)",
        "company": "Beispiel Analytics GmbH",
        "location": "Berlin",
        "url": "https://example.org/stelle/1",
        "description": GOOD_DESCRIPTION,
    }
    return Job(source=source, source_id=source_id, **{**base, **kwargs})


class PipelineTestCase(unittest.TestCase):
    def setUp(self):
        # One test deliberately raises inside a source; keep its traceback out of
        # the test report.
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "test.db"
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(db.SCHEMA)

    def tearDown(self):
        self.conn.close()
        self._tmp.cleanup()

    def run_ingest(self, sources) -> tuple[RunResult, list]:
        result = RunResult()
        with mock.patch("jobagent.pipeline.build_sources", return_value=sources):
            fresh = ingest(self.conn, PROFILE, result)
        return result, fresh


class TestIngest(PipelineTestCase):
    def test_new_jobs_are_stored_once(self):
        source = FakeSource("fake", [make_job(), make_job(source_id="2", title="Data Analyst")])
        result, fresh = self.run_ingest([source])
        self.assertEqual((result.fetched, result.new), (2, 2))
        self.assertEqual(len(fresh), 2)

        # Second identical run adds nothing.
        result2, fresh2 = self.run_ingest([source])
        self.assertEqual(result2.new, 0)
        self.assertEqual(fresh2, [])
        self.assertEqual(self.conn.execute("SELECT COUNT(*) n FROM jobs").fetchone()["n"], 2)

    def test_cross_source_duplicate_is_dropped(self):
        """Same employer, title and city from two boards is one opening."""
        a = FakeSource("a", [make_job(source="a", source_id="1")])
        b = FakeSource("b", [make_job(source="b", source_id="9", title="Data Scientist")])
        result, _ = self.run_ingest([a, b])
        self.assertEqual(result.fetched, 2)
        self.assertEqual(result.new, 1)

    def test_one_failing_source_does_not_abort_the_run(self):
        good = FakeSource("good", [make_job()])
        bad = FakeSource("bad", [], fail=True)
        result, fresh = self.run_ingest([bad, good])
        self.assertEqual(result.new, 1)
        self.assertEqual(len(result.errors), 1)
        self.assertIn("API exploded", result.errors[0])

    def test_remote_and_track_recorded_at_ingest(self):
        jobs = [
            make_job(source_id="1", location="Remote - Germany"),
            make_job(source_id="2", title="Werkstudent Data Science", company="Uni"),
        ]
        self.run_ingest([FakeSource("fake", jobs)])
        rows = {r["source_id"]: r for r in self.conn.execute("SELECT * FROM jobs").fetchall()}
        self.assertEqual(rows["1"]["remote"], 1)
        self.assertEqual(rows["2"]["track"], "student")


class TestFilterStage(PipelineTestCase):
    def test_rejections_are_recorded_not_deleted(self):
        jobs = [
            make_job(source_id="1"),
            make_job(source_id="2", title="Senior Data Scientist"),
            make_job(source_id="3", title="Bäcker", description="Backen in Berlin. " * 30),
        ]
        result, fresh = self.run_ingest([FakeSource("fake", jobs)])
        survivors = filter_stage(self.conn, PROFILE, fresh, result)

        self.assertEqual(len(survivors), 1)
        self.assertEqual(result.filtered, 2)
        # Every posting is still present and auditable.
        self.assertEqual(self.conn.execute("SELECT COUNT(*) n FROM jobs").fetchone()["n"], 3)
        reasons = {
            r["source_id"]: r["filter_reason"]
            for r in self.conn.execute("SELECT source_id, filter_reason FROM jobs")
        }
        self.assertIsNone(reasons["1"])
        self.assertTrue(reasons["2"].startswith("title_excluded"))
        self.assertEqual(reasons["3"], "no_relevant_keyword")

    def test_unscored_jobs_excludes_filtered_rows(self):
        jobs = [make_job(source_id="1"), make_job(source_id="2", title="Head of Data")]
        result, fresh = self.run_ingest([FakeSource("fake", jobs)])
        filter_stage(self.conn, PROFILE, fresh, result)
        pending = db.unscored_jobs(self.conn)
        self.assertEqual([job.source_id for job, _ in pending], ["1"])


class TestScoringAndDigest(PipelineTestCase):
    def fake_rubric(self, **kwargs) -> RubricScores:
        base = {
            "skills": 8,
            "seniority": 7,
            "domain": 8,
            "language": 9,
            "location": 10,
            "degree": 8,
            "reason": "Strong Python and statistics overlap, entry level, Berlin based.",
        }
        return RubricScores(**{**base, **kwargs})

    def test_score_job_combines_rubric_and_visa_gate(self):
        job = make_job()
        rubric = self.fake_rubric()
        with mock.patch("jobagent.score.llm.complete_json", return_value=rubric):
            scored = score.score_job(job, Track.FULLTIME, PROFILE, "cv text")
        self.assertIsNotNone(scored)
        expected = rubric.weighted(PROFILE.weights.as_dict())
        self.assertAlmostEqual(scored.fit_raw, expected, places=1)
        # Sponsorship language in the body means no penalty.
        self.assertEqual(scored.visa.state, "likely")
        self.assertAlmostEqual(scored.score, expected, places=1)

    def test_user_request_is_in_the_rubric_prompt(self):
        captured: dict[str, str] = {}

        def fake(prompt, schema, schema_name=""):
            captured["prompt"] = prompt
            return self.fake_rubric()

        with mock.patch("jobagent.score.llm.complete_json", side_effect=fake):
            score.score_job(
                make_job(),
                Track.FULLTIME,
                PROFILE,
                "cv text",
                asked="student jobs about gentrification",
            )
        self.assertIn("The user asked for: student jobs about gentrification", captured["prompt"])
        self.assertIn("not only the focus areas", captured["prompt"])

    def _score_with_disqualifiers(self, *phrases: str):
        rubric = self.fake_rubric(disqualifiers=list(phrases))
        with mock.patch("jobagent.score.llm.complete_json", return_value=rubric):
            return score.score_job(make_job(), Track.FULLTIME, PROFILE, "cv text")

    def test_hard_blocker_caps_the_score(self):
        scored = self._score_with_disqualifiers("Approbation als Arzt erforderlich")
        self.assertEqual(scored.score, float(PROFILE.scoring.disqualifier_cap))

    def test_experience_demand_does_not_cap_the_score(self):
        """Seniority already grades this; capping too would double-count it."""
        scored = self._score_with_disqualifiers("requires 8 years of experience")
        expected = self.fake_rubric().weighted(PROFILE.weights.as_dict())
        self.assertAlmostEqual(scored.score, expected, places=1)

    def test_part_time_public_role_capped_by_visa_gate(self):
        job = make_job(
            title="Wissenschaftlicher Mitarbeiter (m/w/d)",
            description="Mitarbeit in Forschungsprojekten zu Panelökonometrie mit Python. " * 8,
            extra={"verguetung": "Entgeltgruppe 13 TV-L, 65 %"},
        )
        with mock.patch("jobagent.score.llm.complete_json", return_value=self.fake_rubric()):
            scored = score.score_job(job, Track.FULLTIME, PROFILE, "cv text")
        self.assertEqual(scored.visa.state, "below_threshold")
        self.assertEqual(scored.score, float(PROFILE.visa.below_threshold_cap))
        self.assertGreater(scored.fit_raw, scored.score)

    def test_rescore_reapplies_new_weights_without_llm(self):
        job = make_job()
        db.upsert_job(self.conn, job, dedupe_key(job), "fulltime")
        with mock.patch("jobagent.score.llm.complete_json", return_value=self.fake_rubric()):
            scored = score.score_job(job, Track.FULLTIME, PROFILE, "cv text")
        db.save_score(self.conn, scored, run_id=None, model="test")

        reweighted = PROFILE.model_copy(deep=True)
        reweighted.weights.skills = 1.0
        reweighted.weights.seniority = 0.0
        reweighted.weights.domain = 0.0
        reweighted.weights.language = 0.0
        reweighted.weights.location = 0.0
        reweighted.weights.degree = 0.0

        with mock.patch("jobagent.score.llm.complete_json") as llm_call:
            count = score.rescore_all(self.conn, reweighted)
            llm_call.assert_not_called()

        self.assertEqual(count, 1)
        refreshed = db.load_scored(self.conn)[0]
        self.assertAlmostEqual(refreshed.fit_raw, 80.0, places=1)  # skills only: 10 * 8 * 1.0

    def test_digest_renders_scores_visa_and_calibration_warning(self):
        job = make_job()
        db.upsert_job(self.conn, job, dedupe_key(job), "fulltime")
        with mock.patch("jobagent.score.llm.complete_json", return_value=self.fake_rubric()):
            scored = score.score_job(job, Track.FULLTIME, PROFILE, "cv text")
        db.save_score(self.conn, scored, run_id=None, model="test")

        value, calibration, _ = chance_mod.daily_chance(self.conn, [scored], PROFILE)
        text = digest.render_telegram([scored], value, calibration, PROFILE, rolling=None)

        self.assertIn("Data Scientist", text)
        self.assertIn("Beispiel Analytics GmbH", text)
        self.assertIn("Chance today", text)
        self.assertIn("Uncalibrated", text)
        self.assertIn(str(PROFILE.outcomes.min_resolved_for_calibration), text)
        self.assertIn("<a href=", text)

    def test_digest_hides_low_scores_but_still_counts_them(self):
        weak = make_job(source_id="weak")
        rubric = self.fake_rubric(skills=1, seniority=1, domain=1, language=1, location=1)
        with mock.patch("jobagent.score.llm.complete_json", return_value=rubric):
            scored = score.score_job(weak, Track.FULLTIME, PROFILE, "cv text")
        text = digest.render_telegram(
            [scored], 3.0, chance_mod.Calibration(), PROFILE, rolling=None
        )
        self.assertIn("No postings scored at or above", text)
        self.assertIn("1 postings in the digest pool", text)

    def test_student_role_is_labelled_and_not_visa_gated(self):
        job = make_job(title="Werkstudent Data Science (m/w/d)")
        with mock.patch("jobagent.score.llm.complete_json", return_value=self.fake_rubric()):
            scored = score.score_job(job, Track.STUDENT, PROFILE, "cv text")
        text = digest.render_telegram(
            [scored], 20.0, chance_mod.Calibration(), PROFILE, rolling=None
        )
        self.assertIn("student role", text)
        self.assertEqual(scored.visa.state, "not_applicable")

    def test_subscores_persist_as_json_for_later_retuning(self):
        job = make_job()
        db.upsert_job(self.conn, job, dedupe_key(job), "fulltime")
        with mock.patch("jobagent.score.llm.complete_json", return_value=self.fake_rubric()):
            scored = score.score_job(job, Track.FULLTIME, PROFILE, "cv text")
        db.save_score(self.conn, scored, run_id=None, model="test")
        raw = self.conn.execute("SELECT subscores FROM scores").fetchone()["subscores"]
        stored = json.loads(raw)
        self.assertEqual(stored["skills"], 8)
        self.assertEqual(stored["location"], 10)
        self.assertIn("reason", stored)


class TestTrackSelection(PipelineTestCase):
    def scored_pair(self):
        """One full-time and one student posting, both scored."""
        rubric = RubricScores(
            skills=8, seniority=8, domain=8, language=9, location=10, reason="good fit"
        )
        out = []
        for source_id, title, track in [
            ("ft", "Data Scientist (m/w/d)", Track.FULLTIME),
            ("ws", "Werkstudent Data Science (m/w/d)", Track.STUDENT),
        ]:
            job = make_job(source_id=source_id, title=title)
            db.upsert_job(self.conn, job, dedupe_key(job), track.value)
            with mock.patch("jobagent.score.llm.complete_json", return_value=rubric):
                item = score.score_job(job, track, PROFILE, "cv")
            db.save_score(self.conn, item, run_id=None, model="test")
            out.append(item)
        return out

    def test_cli_exposes_student_and_fulltime_flags(self):
        from jobagent.cli import build_parser

        parser = build_parser()
        for command in ["run", "score", "list", "audit"]:
            self.assertEqual(parser.parse_args([command, "--student"]).track, "student")
            self.assertEqual(parser.parse_args([command, "--fulltime"]).track, "fulltime")
            self.assertIsNone(parser.parse_args([command]).track)

    def test_flags_are_mutually_exclusive(self):
        from jobagent.cli import build_parser

        # argparse prints its usage error to stderr; keep it out of the test report.
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            build_parser().parse_args(["list", "--student", "--fulltime"])

    def test_digest_groups_into_sections_when_both_tracks_present(self):
        items = self.scored_pair()
        text = digest.render_telegram(
            items, 40.0, chance_mod.Calibration(), PROFILE, rolling=None
        )
        self.assertIn("<b>Full-time</b>", text)
        self.assertIn("<b>Student roles</b>", text)
        # Numbering runs continuously across the sections so `log-outcome 2`
        # refers to exactly one posting.
        self.assertEqual(text.count("<b>1."), 1)
        self.assertEqual(text.count("<b>2."), 1)

    def test_single_track_digest_has_no_headings(self):
        fulltime = [item for item in self.scored_pair() if item.track is Track.FULLTIME]
        text = digest.render_telegram(
            fulltime, 25.0, chance_mod.Calibration(), PROFILE, rolling=None
        )
        self.assertNotIn("Full-time</b>", text)
        self.assertNotIn("Student roles", text)

    def test_markdown_digest_also_groups(self):
        text = digest.render_markdown(
            self.scored_pair(), 40.0, chance_mod.Calibration(), PROFILE
        )
        self.assertIn("## Full-time", text)
        self.assertIn("## Student roles", text)

    def test_run_with_track_scores_only_that_track(self):
        jobs = [
            make_job(source_id="1", title="Data Scientist (m/w/d)"),
            make_job(source_id="2", title="Werkstudent Data Science (m/w/d)"),
        ]
        rubric = RubricScores(skills=8, seniority=8, domain=8, language=9, location=10)
        with (
            mock.patch("jobagent.pipeline.build_sources", return_value=[FakeSource("f", jobs)]),
            mock.patch("jobagent.pipeline.db.connect") as connect,
            mock.patch("jobagent.score.llm.complete_json", return_value=rubric),
            mock.patch("jobagent.pipeline.embed.select_jobs", side_effect=_rank_passthrough),
            mock.patch("jobagent.pipeline.cv_mod.cv_variants", return_value={"de": "cv"}),
            mock.patch("jobagent.pipeline.llm.available", return_value=True),
        ):
            connect.return_value.__enter__ = lambda _self: self.conn
            connect.return_value.__exit__ = lambda *a: None
            from jobagent.pipeline import run

            result = run(profile=PROFILE, send=False, track=Track.STUDENT)

        self.assertEqual(result.scored, 1)
        stored = db.load_scored(self.conn)
        self.assertEqual([item.track for item in stored], [Track.STUDENT])


def _rank_passthrough(conn, jobs, variants, profile, **kwargs):
    return [(job, 0.5) for job in jobs[: kwargs.get("limit", len(jobs))]]


class TestExitCodes(PipelineTestCase):
    """The timer retries on a non-zero exit, so the code must mean something."""

    def run_cmd(self, result):
        from jobagent.cli import build_parser, cmd_run

        args = build_parser().parse_args(["run", "--no-send"])
        with (
            mock.patch("jobagent.pipeline.run", return_value=result),
            mock.patch("jobagent.cli.db.connect") as connect,
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            connect.return_value.__enter__ = lambda _self: self.conn
            connect.return_value.__exit__ = lambda *a: None
            code = cmd_run(args)
        return code, out.getvalue()

    def test_total_source_failure_exits_non_zero(self):
        result = RunResult(errors=["bundesagentur: no dns", "arbeitnow: no dns"])
        code, output = self.run_cmd(result)
        self.assertEqual(code, 1)
        self.assertIn("Every source was unreachable", output)

    def test_partial_failure_still_succeeds(self):
        """One dead API must not trigger a retry when the digest was still built."""
        result = RunResult(fetched=12, new=3, scored=3, errors=["adzuna: 500"])
        code, _ = self.run_cmd(result)
        self.assertEqual(code, 0)

    def test_quiet_day_with_no_errors_succeeds(self):
        code, _ = self.run_cmd(RunResult())
        self.assertEqual(code, 0)


class TestRunBookkeeping(PipelineTestCase):
    def test_run_rows_record_counts(self):
        run_id = db.start_run(self.conn)
        db.finish_run(self.conn, run_id, n_fetched=10, n_new=4, n_scored=3, chance=41.2)
        row = self.conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        self.assertEqual(row["status"], "ok")
        self.assertEqual((row["n_fetched"], row["n_new"], row["n_scored"]), (10, 4, 3))
        self.assertAlmostEqual(row["chance"], 41.2, places=1)
        self.assertIsNotNone(row["finished_at"])


if __name__ == "__main__":
    unittest.main()
