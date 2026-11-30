"""Digest pool merges recent scored jobs; chance stays today-only."""

import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

from jobagent import chance as chance_mod, db, digest
from jobagent.config import load_profile, load_template_profile
from jobagent.models import Job, RubricScores, ScoredJob, Track, VisaVerdict
from jobagent.normalize import dedupe_key
from jobagent.pipeline import RunResult, run

PROFILE = load_template_profile()
BODY = "Python SQL analytics for our Berlin team. " * 15


def _scored(source_id: str, score: float, track: Track = Track.FULLTIME) -> ScoredJob:
    job = Job(
        source="t",
        source_id=source_id,
        title=f"{source_id} Analyst",
        company="Acme",
        location="Berlin",
        url=f"https://example.org/{source_id}",
        description=BODY,
    )
    return ScoredJob(
        job=job,
        track=track,
        rubric=RubricScores(
            skills=8, seniority=7, domain=7, language=8, location=10, reason="fit"
        ),
        fit_raw=score,
        visa=VisaVerdict(state="not_applicable", reason=""),
        score=score,
        scored_at=datetime.now(),
    )


class TestDigestMerge(unittest.TestCase):
    def test_merge_prefers_today_and_keeps_recent(self):
        today = [_scored("today", 70.0), _scored("both", 80.0)]
        recent = [_scored("oldish", 60.0), _scored("both", 50.0)]
        merged = digest.merge_digest_pool(today, recent)
        by_id = {item.job.source_id: item for item in merged}
        self.assertEqual(set(by_id), {"today", "both", "oldish"})
        self.assertEqual(by_id["both"].score, 80.0)

    def test_stats_lines_include_counts_and_top_rejects(self):
        stats = digest.DigestStats(
            fetched=100,
            new=40,
            kept=5,
            filtered=35,
            scored_today=3,
            showing=0,
            top_filters=[("title_excluded:Senior", 20), ("location_out_of_scope:London", 10)],
        )
        text = digest.render_telegram(
            [_scored("a", 70.0)],
            40.0,
            chance_mod.Calibration(),
            PROFILE,
            stats=stats,
        )
        self.assertIn("Fetched 100", text)
        self.assertIn("scored today 3", text)
        self.assertIn("includes last 3 days", text)
        self.assertIn("Top rejects today", text)
        self.assertIn("title_excluded:Senior", text)
        self.assertEqual(stats.showing, 1)

    def test_pipeline_display_includes_recent_not_ancient(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "jobs.db"
            profile = PROFILE.model_copy(deep=True)
            profile.search.include_germany_wide = True
            now = datetime.now()
            recent = _scored("recent", 66.0)
            ancient = _scored("ancient", 90.0)
            with db.connect(path) as conn:
                for item, first_seen in (
                    (recent, now - timedelta(days=2)),
                    (ancient, now - timedelta(days=10)),
                ):
                    db.upsert_job(conn, item.job, dedupe_key(item.job), item.track.value)
                    stamp = first_seen.isoformat(timespec="seconds")
                    conn.execute(
                        "UPDATE jobs SET first_seen = ?, last_seen = ? WHERE job_id = ?",
                        (stamp, stamp, item.job.job_id),
                    )
                    item.scored_at = first_seen
                    db.save_score(conn, item, run_id=None, model="test")
                    conn.execute(
                        "UPDATE scores SET scored_at = ? WHERE job_id = ?",
                        (stamp, item.job.job_id),
                    )

            class EmptySource:
                name = "empty"
                client = None

                def available(self):
                    return True

                def fetch(self, _profile):
                    return []

            with mock.patch("jobagent.pipeline.build_sources", return_value=[EmptySource()]):
                with mock.patch("jobagent.pipeline.llm.available", return_value=False):
                    with mock.patch("jobagent.pipeline.telegram.send", return_value=False):
                        result = run(
                            profile=profile,
                            dry_run=False,
                            send=False,
                            db_path=path,
                        )
            ids = {item.job.source_id for item in result.scored_jobs}
            self.assertIn("recent", ids)
            self.assertNotIn("ancient", ids)
            self.assertIn("Fetched 0", result.digest_text)
            self.assertIn("includes last 3 days", result.digest_text)


if __name__ == "__main__":
    unittest.main()
