"""SQLite WAL, migrations, sticky filters, and source transport health."""

import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from jobagent import db
from jobagent.config import load_profile, load_template_profile
from jobagent.models import Job, RubricScores, ScoredJob, Track, VisaVerdict
from jobagent.normalize import dedupe_key
from jobagent.pipeline import RunResult, filter_stage, ingest
from jobagent.sources.base import HttpClient, SourceUnavailable

PROFILE = load_template_profile()
GOOD_BODY = "Wir suchen eine Data Scientist mit Python und SQL Erfahrung in Berlin. " * 10


def make_job(source_id: str = "1", **kwargs) -> Job:
    base = {
        "source": "t",
        "source_id": source_id,
        "title": "Data Scientist",
        "location": "Berlin",
        "description": GOOD_BODY,
        "url": f"https://example.org/{source_id}",
    }
    return Job(**{**base, **kwargs})


class FakeSource:
    def __init__(
        self,
        name: str,
        jobs: list[Job] | None = None,
        fail: Exception | None = None,
        transport_error: str | None = None,
    ):
        self.name = name
        self.jobs = jobs or []
        self.fail = fail
        self.transport_error = transport_error
        self.client = HttpClient(retries=1, max_consecutive_failures=99)

    def available(self) -> bool:
        return True

    def fetch(self, profile):
        if self.fail is not None:
            raise self.fail
        if self.transport_error:
            self.client.last_transport_error = self.transport_error
            return []
        return list(self.jobs)


class TestDbMigrations(unittest.TestCase):
    def test_connect_enables_wal_and_migrates_master_keyword(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.db"
            raw = sqlite3.connect(path)
            raw.executescript(
                """
                CREATE TABLE jobs (
                    job_id TEXT PRIMARY KEY, source TEXT, source_id TEXT, dedupe_key TEXT,
                    title TEXT, company TEXT, location TEXT, region TEXT, remote INTEGER,
                    url TEXT, description TEXT, published TEXT, extra TEXT, track TEXT,
                    first_seen TEXT, last_seen TEXT, filter_reason TEXT
                );
                CREATE TABLE scores (
                    job_id TEXT PRIMARY KEY, run_id INTEGER, track TEXT, cosine REAL,
                    subscores TEXT, fit_raw REAL, visa_state TEXT, visa_reason TEXT,
                    score REAL, model TEXT, scored_at TEXT
                );
                """
            )
            raw.commit()
            raw.close()
            with db.connect(path) as conn:
                mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
                self.assertEqual(mode.lower(), "wal")
                columns = {row[1] for row in conn.execute("PRAGMA table_info(scores)")}
                self.assertIn("master_keyword", columns)
                self.assertEqual(db._schema_version(conn), db.SCHEMA_VERSION)

    def test_save_and_load_master_keyword(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "jobs.db"
            job = make_job()
            item = ScoredJob(
                job=job,
                track=Track.FULLTIME,
                rubric=RubricScores(skills=8, seniority=7, domain=8, language=9, location=10),
                fit_raw=80.0,
                visa=VisaVerdict(state="not_applicable", reason=""),
                score=80.0,
                master_keyword="IBWL",
            )
            with db.connect(path) as conn:
                db.upsert_job(conn, job, dedupe_key(job), Track.FULLTIME.value)
                db.save_score(conn, item, run_id=None, model="test")
                loaded = db.load_scored(conn)[0]
                self.assertEqual(loaded.master_keyword, "IBWL")
                self.assertEqual(db.load_scored(conn, []), [])

    def test_empty_job_id_list_does_not_load_all_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "jobs.db"
            job = make_job()
            item = ScoredJob(
                job=job,
                track=Track.FULLTIME,
                rubric=RubricScores(skills=8, seniority=7, domain=8, language=9, location=10),
                fit_raw=80.0,
                visa=VisaVerdict(state="not_applicable", reason=""),
                score=80.0,
            )
            with db.connect(path) as conn:
                db.upsert_job(conn, job, dedupe_key(job), Track.FULLTIME.value)
                db.save_score(conn, item, run_id=None, model="test")
                self.assertEqual(len(db.load_scored(conn)), 1)
                self.assertEqual(db.load_scored(conn, []), [])


class TestStickyFilters(unittest.TestCase):
    def test_filter_stage_revives_previous_rejects(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "jobs.db"
            with db.connect(path) as conn:
                job = make_job(source_id="x", location="München")
                db.upsert_job(conn, job, dedupe_key(job), Track.FULLTIME.value)
                db.set_filter_reason(conn, job.job_id, "location_out_of_scope:München")
                profile = PROFILE.model_copy(deep=True)
                profile.search.include_germany_wide = True
                result = RunResult()
                survivors = filter_stage(conn, profile, [], result)
                self.assertEqual(len(survivors), 1)
                row = conn.execute(
                    "SELECT filter_reason FROM jobs WHERE job_id = ?", (job.job_id,)
                ).fetchone()
                self.assertIsNone(row["filter_reason"])


class TestSourceHealth(unittest.TestCase):
    def test_transport_failure_is_not_an_empty_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "jobs.db"
            source = FakeSource(
                "dead",
                transport_error="request failed after 3 attempts: https://x",
            )
            result = RunResult()
            with db.connect(path) as conn:
                with mock.patch("jobagent.pipeline.build_sources", return_value=[source]):
                    ingest(conn, PROFILE, result)
            self.assertEqual(result.fetched, 0)
            self.assertTrue(any("dead:" in err for err in result.errors))
            self.assertTrue(any("every enabled source failed" in err for err in result.errors))

    def test_source_unavailable_is_runtime_error(self):
        self.assertTrue(issubclass(SourceUnavailable, RuntimeError))


if __name__ == "__main__":
    unittest.main()
