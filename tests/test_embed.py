"""Multi-channel shortlist selection with embeddings kept deterministic."""

import sqlite3
import unittest
from unittest import mock

import numpy as np
from jobagent import embed
from jobagent.config import load_template_profile
from jobagent.models import Job

PROFILE = load_template_profile()


def _job(group: str, index: int, master: bool = False) -> Job:
    word = " priority-topic" if master else ""
    return Job(
        source="test",
        source_id=f"{group}-{index}",
        title=f"{group} role {index}{word}",
        description=(f"{group} description {index}{word}. " * 20),
    )


class TestMultiChannelSelection(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        self.profile = PROFILE.model_copy(deep=True)
        self.profile.filters.master_keywords = ["priority-topic"]

    def tearDown(self):
        self.conn.close()

    def _vectors(self, jobs: list[Job], cv: str = "cv", asked: str = "target intent"):
        intent = embed.retrieval_intent(self.profile, asked)
        values: dict[str, np.ndarray] = {
            embed._key(cv): np.array([1.0, 0.0]),
            embed._key(intent): np.array([0.0, 1.0]),
        }
        for job in jobs:
            if job.source_id.startswith("master"):
                vector = np.array([0.2, 0.3])
            elif job.source_id.startswith("intent"):
                vector = np.array([0.1, 0.99 - int(job.source_id.split("-")[1]) / 100])
            else:
                vector = np.array([0.99 - int(job.source_id.split("-")[1]) / 100, 0.1])
            values[embed._key(job.text_for_matching(embed.JOB_TEXT_LIMIT))] = vector
        return values

    def test_reserves_master_and_intent_then_fills_by_cv(self):
        jobs = (
            [_job("master", index, master=True) for index in range(6)]
            + [_job("intent", index) for index in range(6)]
            + [_job("cv", index) for index in range(20)]
        )
        vectors = self._vectors(jobs)
        with (
            mock.patch("jobagent.embed.embed_texts", return_value=vectors),
            mock.patch("jobagent.embed.NEAR_DUPLICATE_COSINE", 1.1),
        ):
            selected = embed.select_jobs(
                self.conn,
                jobs,
                {"de": "cv"},
                self.profile,
                asked="target intent",
                pool_n=40,
                limit=25,
            )

        ids = [job.source_id for job, _ in selected]
        self.assertEqual(len(ids), 25)
        self.assertEqual(ids[:5], [f"master-{index}" for index in range(5)])
        self.assertEqual(ids[5:10], [f"intent-{index}" for index in range(5)])
        self.assertEqual(ids[10:], [f"cv-{index}" for index in range(15)])
        # The stored similarity remains the CV cosine, even for an intent reservation.
        self.assertAlmostEqual(
            selected[5][1], embed.cosine(np.array([0.1, 0.99]), np.array([1, 0]))
        )

    def test_unused_master_slots_are_backfilled(self):
        jobs = [_job("intent", index) for index in range(5)] + [
            _job("cv", index) for index in range(20)
        ]
        vectors = self._vectors(jobs)
        with (
            mock.patch("jobagent.embed.embed_texts", return_value=vectors),
            mock.patch("jobagent.embed.NEAR_DUPLICATE_COSINE", 1.1),
        ):
            selected = embed.select_jobs(
                self.conn, jobs, {"de": "cv"}, self.profile, asked="target intent", limit=12
            )
        self.assertEqual(len(selected), 12)
        self.assertEqual(
            [job.source_id for job, _ in selected[:5]],
            [f"intent-{index}" for index in range(5)],
        )

    def test_near_duplicates_are_removed_across_channels(self):
        master = _job("master", 0, master=True)
        duplicate = _job("intent", 0)
        fallback = _job("cv", 0)
        jobs = [master, duplicate, fallback]
        vectors = self._vectors(jobs)
        shared = np.array([0.2, 0.98])
        vectors[embed._key(master.text_for_matching(embed.JOB_TEXT_LIMIT))] = shared
        vectors[embed._key(duplicate.text_for_matching(embed.JOB_TEXT_LIMIT))] = shared
        with mock.patch("jobagent.embed.embed_texts", return_value=vectors):
            selected = embed.select_jobs(
                self.conn, jobs, {"de": "cv"}, self.profile, asked="target intent", limit=3
            )
        ids = [job.source_id for job, _ in selected]
        self.assertIn("master-0", ids)
        self.assertNotIn("intent-0", ids)
        self.assertIn("cv-0", ids)


if __name__ == "__main__":
    unittest.main()
