"""Regrade recent scored jobs with a fresh rubric call."""

import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

from jobagent import db
from jobagent.config import load_template_profile
from jobagent.models import Job, RubricScores, ScoredJob, Track, VisaVerdict
from jobagent.normalize import dedupe_key
from jobagent.score import regrade_recent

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


def _store(conn, job: Job, *, first_seen: str, score: float = 50.0) -> None:
    db.upsert_job(conn, job, dedupe_key(job), Track.FULLTIME.value)
    conn.execute(
        "UPDATE jobs SET first_seen = ?, last_seen = ? WHERE job_id = ?",
        (first_seen, first_seen, job.job_id),
    )
    item = ScoredJob(
        job=job,
        track=Track.FULLTIME,
        rubric=RubricScores(skills=5, seniority=5, domain=5, language=5, location=10, reason="old"),
        fit_raw=score,
        visa=VisaVerdict(state="not_applicable", reason=""),
        score=score,
    )
    db.save_score(conn, item, run_id=None, model="old")


class TestRegradeRecent(unittest.TestCase):
    def test_only_recent_jobs_are_regraded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "jobs.db"
            recent = make_job(source_id="recent")
            old = make_job(source_id="old")
            now = datetime.now()
            with db.connect(path) as conn:
                _store(
                    conn, recent, first_seen=(now - timedelta(days=1)).isoformat(timespec="seconds")
                )
                _store(
                    conn, old, first_seen=(now - timedelta(days=10)).isoformat(timespec="seconds")
                )

                fresh = ScoredJob(
                    job=recent,
                    track=Track.FULLTIME,
                    rubric=RubricScores(
                        skills=9,
                        seniority=7,
                        domain=8,
                        language=9,
                        location=10,
                        required_skills=["Python"],
                        reason="model draft",
                    ),
                    fit_raw=88.0,
                    visa=VisaVerdict(state="not_applicable", reason=""),
                    score=88.0,
                )

                def fake_score(job, track, profile, cv_text, cosine=None, asked=""):
                    self.assertEqual(job.job_id, recent.job_id)
                    return fresh

                with mock.patch("jobagent.score.score_job", side_effect=fake_score) as scored:
                    result = regrade_recent(conn, PROFILE, "cv text", days=3)

            self.assertEqual(result["regraded"], 1)
            self.assertEqual(result["considered"], 1)
            self.assertEqual(result["skipped_failed"], 0)
            scored.assert_called_once()

            with db.connect(path) as conn:
                by_id = {item.job.job_id: item for item in db.load_scored(conn)}
            self.assertEqual(by_id[recent.job_id].score, 88.0)
            self.assertEqual(by_id[recent.job_id].rubric.skills, 9)
            self.assertEqual(by_id[old.job_id].score, 50.0)
            self.assertEqual(by_id[old.job_id].rubric.reason, "old")

    def test_load_scored_since_orders_newest_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "jobs.db"
            older = make_job(source_id="a")
            newer = make_job(source_id="b")
            now = datetime.now()
            with db.connect(path) as conn:
                _store(
                    conn,
                    older,
                    first_seen=(now - timedelta(days=2)).isoformat(timespec="seconds"),
                )
                _store(
                    conn,
                    newer,
                    first_seen=(now - timedelta(hours=1)).isoformat(timespec="seconds"),
                )
                items = db.load_scored_since(conn, now - timedelta(days=3))
            self.assertEqual([item.job.source_id for item in items], ["b", "a"])


if __name__ == "__main__":
    unittest.main()
