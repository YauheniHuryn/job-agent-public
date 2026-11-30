"""Digest numbering and the log-outcome shortcut it enables.

The numbers in the morning message are the only handle you have on your phone,
so they must map back to exactly the postings that were displayed, in order.
"""

import contextlib
import io
import sqlite3
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

from jobagent import chance as chance_mod, db, digest, score
from jobagent.config import load_profile, load_template_profile
from jobagent.models import Job, RubricScores, ScoredJob, Track, VisaVerdict
from jobagent.notify.telegram import split_message
from jobagent.normalize import dedupe_key

PROFILE = load_template_profile()
BODY = "Python, SQL und maschinelles Lernen fuer unser Team in Berlin. " * 10


class DigestIndexTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.conn = sqlite3.connect(Path(self._tmp.name) / "d.db")
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(db.SCHEMA)

    def tearDown(self):
        self.conn.close()
        self._tmp.cleanup()

    def make_scored(self, source_id, title, track, score_hint):
        job = Job(
            source="demo",
            source_id=source_id,
            title=title,
            company="ACME",
            location="Berlin",
            url=f"https://example.org/{source_id}",
            description=BODY,
        )
        db.upsert_job(self.conn, job, dedupe_key(job), track.value)
        rubric = RubricScores(
            skills=score_hint,
            seniority=score_hint,
            domain=score_hint,
            language=score_hint,
            location=score_hint,
        )
        with mock.patch("jobagent.score.llm.complete_json", return_value=rubric):
            item = score.score_job(job, track, PROFILE, "cv")
        db.save_score(self.conn, item, run_id=None, model="test")
        return item


class TestNumbering(DigestIndexTestCase):
    def test_numbering_is_continuous_across_track_sections(self):
        items = [
            self.make_scored("ft1", "Data Scientist", Track.FULLTIME, 9),
            self.make_scored("ws1", "Werkstudent Data Science", Track.STUDENT, 8),
            self.make_scored("ws2", "Praktikum Data Analytics", Track.STUDENT, 7),
        ]
        text = digest.render_telegram(items, 40.0, chance_mod.Calibration(), PROFILE)
        # Full-time first at #1, then the student section continues at #2 and #3
        # rather than restarting, so a number is never ambiguous.
        self.assertIn("<b>1.", text)
        self.assertIn("<b>2.", text)
        self.assertIn("<b>3.", text)
        self.assertEqual(text.count("<b>1."), 1)

    def test_ordered_job_ids_match_displayed_order(self):
        items = [
            self.make_scored("ws1", "Werkstudent Data Science", Track.STUDENT, 8),
            self.make_scored("ft1", "Data Scientist", Track.FULLTIME, 9),
        ]
        ids = digest.ordered_job_ids(items, PROFILE)
        # Full-time section renders first regardless of input order.
        self.assertEqual(ids, ["demo:ft1", "demo:ws1"])

    def test_low_scores_are_excluded_from_the_index(self):
        good = self.make_scored("good", "Data Scientist", Track.FULLTIME, 9)
        self.make_scored("weak", "Data Scientist", Track.FULLTIME, 1)
        ids = digest.ordered_job_ids([good, *[]], PROFILE)
        self.assertEqual(ids, ["demo:good"])

    def test_index_respects_top_n(self):
        items = [
            self.make_scored(f"j{i}", "Data Scientist", Track.FULLTIME, 9)
            for i in range(PROFILE.digest.top_n + 5)
        ]
        self.assertEqual(len(digest.ordered_job_ids(items, PROFILE)), PROFILE.digest.top_n)

    def test_twenty_five_jobs_stay_intact_under_the_telegram_limit(self):
        """A 25-entry digest used to be cut mid-tag, and Telegram dropped the list."""
        items = []
        for i in range(25):
            job = Job(
                source="demo",
                source_id=str(i),
                title=f"Data Scientist role number {i} with a long title",
                company="ACME GmbH",
                location="Berlin",
                url="https://example.org/jobs/" + str(i) + "/" + "a" * 80,
                description=BODY,
            )
            items.append(
                ScoredJob(
                    job=job,
                    track=Track.FULLTIME if i % 2 == 0 else Track.STUDENT,
                    score=70 + (i % 5),
                    rubric=RubricScores(
                        skills=8,
                        seniority=7,
                        domain=8,
                        language=9,
                        location=10,
                        reason="Strong overlap on Python, SQL and applied statistics for this posting.",
                    ),
                    visa=VisaVerdict(state="likely", reason="sponsorship plausible"),
                )
            )
        text = digest.render_telegram(items, 54.0, chance_mod.Calibration(), PROFILE)
        self.assertGreater(len(text), 4096)
        chunks = split_message(text)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 4096)
            self.assertEqual(chunk.count("<b>"), chunk.count("</b>"))
            self.assertEqual(chunk.count("<i>"), chunk.count("</i>"))
            self.assertEqual(chunk.count("<a "), chunk.count("</a>"))
        joined = "\n".join(chunks)
        for i in range(25):
            self.assertIn(f"role number {i}", joined)

    def test_digest_tells_you_how_to_log(self):
        items = [self.make_scored("ft1", "Data Scientist", Track.FULLTIME, 9)]
        text = digest.render_telegram(items, 40.0, chance_mod.Calibration(), PROFILE)
        self.assertIn("log-outcome 1 --status sent", text)


class TestResolution(DigestIndexTestCase):
    def seed_index(self, day=None):
        items = [
            self.make_scored("ft1", "Data Scientist", Track.FULLTIME, 9),
            self.make_scored("ws1", "Werkstudent Data Science", Track.STUDENT, 8),
        ]
        day = day or date.today()
        db.save_digest_index(self.conn, day, digest.ordered_job_ids(items, PROFILE))
        return items

    def test_number_resolves_to_the_right_job(self):
        self.seed_index()
        self.assertEqual(db.resolve_digest_ref(self.conn, "1"), ("demo:ft1", None))
        self.assertEqual(db.resolve_digest_ref(self.conn, "2"), ("demo:ws1", None))

    def test_full_job_id_passes_through_untouched(self):
        self.seed_index()
        self.assertEqual(
            db.resolve_digest_ref(self.conn, "arbeitnow:some-slug"), ("arbeitnow:some-slug", None)
        )

    def test_out_of_range_number_explains_itself(self):
        self.seed_index()
        job_id, error = db.resolve_digest_ref(self.conn, "9")
        self.assertIsNone(job_id)
        self.assertIn("2 entries", error)

    def test_no_digest_yet_is_explained(self):
        job_id, error = db.resolve_digest_ref(self.conn, "1")
        self.assertIsNone(job_id)
        self.assertIn("No digest", error)

    def test_defaults_to_the_most_recent_digest(self):
        """Yesterday's numbers must not shadow today's."""
        yesterday = date.today() - timedelta(days=1)
        db.save_digest_index(self.conn, yesterday, ["demo:old"])
        self.seed_index()
        self.assertEqual(db.resolve_digest_ref(self.conn, "1"), ("demo:ft1", None))

    def test_explicit_day_reaches_back(self):
        yesterday = date.today() - timedelta(days=1)
        db.save_digest_index(self.conn, yesterday, ["demo:old"])
        self.seed_index()
        self.assertEqual(
            db.resolve_digest_ref(self.conn, "1", day=yesterday), ("demo:old", None)
        )

    def test_rerunning_the_day_replaces_rather_than_appends(self):
        self.seed_index()
        db.save_digest_index(self.conn, date.today(), ["demo:ws1"])
        count = self.conn.execute(
            "SELECT COUNT(*) n FROM digest_index WHERE day = ?", (date.today().isoformat(),)
        ).fetchone()["n"]
        self.assertEqual(count, 1)
        self.assertEqual(db.resolve_digest_ref(self.conn, "1"), ("demo:ws1", None))


class TestLogOutcomeCli(DigestIndexTestCase):
    def setUp(self):
        super().setUp()
        # The CLI prints confirmations; keep them out of the test report.
        stdout = contextlib.redirect_stdout(io.StringIO())
        stdout.__enter__()
        self.addCleanup(stdout.__exit__, None, None, None)

    def test_cli_accepts_a_digest_number(self):
        from jobagent.cli import build_parser, cmd_log_outcome

        items = [self.make_scored("ft1", "Data Scientist", Track.FULLTIME, 9)]
        db.save_digest_index(
            self.conn, date.today(), digest.ordered_job_ids(items, PROFILE)
        )

        args = build_parser().parse_args(["log-outcome", "1", "--status", "sent"])
        with mock.patch("jobagent.cli.db.connect") as connect:
            connect.return_value.__enter__ = lambda _self: self.conn
            connect.return_value.__exit__ = lambda *a: None
            self.assertEqual(cmd_log_outcome(args), 0)

        row = self.conn.execute("SELECT job_id, status FROM applications").fetchone()
        self.assertEqual((row["job_id"], row["status"]), ("demo:ft1", "sent"))

    def test_cli_rejects_unknown_status(self):
        from jobagent.cli import build_parser, cmd_log_outcome

        args = build_parser().parse_args(["log-outcome", "1", "--status", "banana"])
        self.assertEqual(cmd_log_outcome(args), 2)

    def test_cli_reports_an_out_of_range_number(self):
        from jobagent.cli import build_parser, cmd_log_outcome

        args = build_parser().parse_args(["log-outcome", "7", "--status", "sent"])
        with mock.patch("jobagent.cli.db.connect") as connect:
            connect.return_value.__enter__ = lambda _self: self.conn
            connect.return_value.__exit__ = lambda *a: None
            self.assertEqual(cmd_log_outcome(args), 2)


if __name__ == "__main__":
    unittest.main()
