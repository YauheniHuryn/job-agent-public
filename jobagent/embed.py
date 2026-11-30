"""Embedding prefilter: cheap ranking that decides which jobs deserve an LLM call.

Similarity is taken as the max over the German and English CV variants, so an
English posting is compared against English text rather than across languages.
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3

import numpy as np

from . import db, llm
from .config import Profile, load_secrets
from .models import Job
from .normalize import fold, keyword_matches

log = logging.getLogger(__name__)

BATCH = 64
JOB_TEXT_LIMIT = 8000
NEAR_DUPLICATE_COSINE = 0.97


def _key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm else vec


def embed_texts(conn: sqlite3.Connection, texts: list[str]) -> dict[str, np.ndarray]:
    """Embed with a persistent cache. Returns {text_key: unit vector}."""
    model = load_secrets().openai_embed_model
    out: dict[str, np.ndarray] = {}
    missing: list[str] = []
    for text in texts:
        key = _key(text)
        if key in out:
            continue
        cached = db.get_embedding(conn, key, model)
        if cached is not None:
            out[key] = cached
        else:
            missing.append(text)

    for start in range(0, len(missing), BATCH):
        chunk = missing[start : start + BATCH]
        vectors = llm.embed(chunk)
        if vectors is None:
            log.warning("Embeddings unavailable, prefilter will fall back to keyword order")
            break
        for text, raw in zip(chunk, vectors, strict=True):
            vec = _normalize(np.asarray(raw, dtype=np.float32))
            key = _key(text)
            db.put_embedding(conn, key, model, vec)
            out[key] = vec
    return out


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Dot product of the two vectors after each is scaled to length 1."""
    left = np.asarray(a, dtype=float)
    right = np.asarray(b, dtype=float)
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return float(np.dot(left, right) / (left_norm * right_norm))


def rank_jobs(
    conn: sqlite3.Connection,
    jobs: list[Job],
    cv_variants: dict[str, str],
    top_n: int,
) -> list[tuple[Job, float]]:
    """Rank by max cosine against any CV variant. Falls back to input order."""
    if not jobs:
        return []

    job_texts = {job.job_id: job.text_for_matching(JOB_TEXT_LIMIT) for job in jobs}
    vectors = embed_texts(conn, list(cv_variants.values()) + list(job_texts.values()))
    cv_vectors = [vectors[_key(t)] for t in cv_variants.values() if _key(t) in vectors]

    if not cv_vectors:
        log.warning("No CV embedding available, skipping semantic prefilter")
        return [(job, 0.0) for job in jobs[:top_n]]

    scored: list[tuple[Job, float]] = []
    for job in jobs:
        vec = vectors.get(_key(job_texts[job.job_id]))
        if vec is None:
            scored.append((job, 0.0))
            continue
        scored.append((job, max(cosine(vec, cv_vec) for cv_vec in cv_vectors)))

    scored.sort(key=lambda pair: pair[1], reverse=True)
    return _drop_near_duplicates(scored, vectors, job_texts)[:top_n]


def retrieval_intent(profile: Profile, asked: str = "") -> str:
    """Preferences used for retrieval, kept separate from CV qualifications."""
    queries: list[str] = []
    if profile.tracks.fulltime_enabled:
        queries.extend(profile.search.fulltime_queries)
    if profile.tracks.student_enabled:
        queries.extend(profile.search.student_queries)
    fields = profile.experience.degree_fields or (
        [profile.experience.degree] if profile.experience.degree else []
    )
    parts = [
        ("Current request", [asked.strip()] if asked.strip() else []),
        ("Master keywords", profile.filters.master_keywords),
        ("Degree fields", fields),
        ("Focus", [profile.experience.focus] if profile.experience.focus else []),
        ("Target roles", queries),
    ]
    lines = [
        f"{label}: {', '.join(value.strip() for value in values if value and value.strip())}"
        for label, values in parts
        if any(value and value.strip() for value in values)
    ]
    return "\n".join(lines)


def _master_hit(job: Job, profile: Profile) -> bool:
    haystack = fold(f"{job.title}\n{job.description}")
    return any(keyword_matches(haystack, word) for word in profile.filters.master_keywords)


def select_jobs(
    conn: sqlite3.Connection,
    jobs: list[Job],
    cv_variants: dict[str, str],
    profile: Profile,
    *,
    asked: str = "",
    pool_n: int = 40,
    limit: int = 25,
) -> list[tuple[Job, float]]:
    """Reserve master and intent slots, then fill the grading budget by CV similarity."""
    if not jobs or limit <= 0:
        return []

    job_texts = {job.job_id: job.text_for_matching(JOB_TEXT_LIMIT) for job in jobs}
    intent = retrieval_intent(profile, asked)
    inputs = list(cv_variants.values())
    if intent:
        inputs.append(intent)
    inputs.extend(job_texts.values())
    vectors = embed_texts(conn, inputs)
    cv_vectors = [vectors[_key(text)] for text in cv_variants.values() if _key(text) in vectors]
    intent_vec = vectors.get(_key(intent)) if intent else None

    cv_scores: dict[str, float] = {}
    intent_scores: dict[str, float] = {}
    for job in jobs:
        vec = vectors.get(_key(job_texts[job.job_id]))
        cv_scores[job.job_id] = (
            max(cosine(vec, cv_vec) for cv_vec in cv_vectors)
            if vec is not None and cv_vectors
            else 0.0
        )
        intent_scores[job.job_id] = (
            cosine(vec, intent_vec) if vec is not None and intent_vec is not None else 0.0
        )

    cv_pool = sorted(jobs, key=lambda job: cv_scores[job.job_id], reverse=True)[:pool_n]
    intent_pool = sorted(
        jobs, key=lambda job: intent_scores[job.job_id], reverse=True
    )[:pool_n]
    master_pool = sorted(
        (job for job in jobs if _master_hit(job, profile)),
        key=lambda job: max(cv_scores[job.job_id], intent_scores[job.job_id]),
        reverse=True,
    )[:pool_n]

    selected: list[tuple[Job, float]] = []
    selected_ids: set[str] = set()
    selected_vectors: list[np.ndarray] = []

    def add_from(pool: list[Job], quota: int) -> None:
        added = 0
        for job in pool:
            if len(selected) >= limit or added >= quota or job.job_id in selected_ids:
                continue
            vec = vectors.get(_key(job_texts[job.job_id]))
            if vec is not None and any(
                cosine(vec, other) >= NEAR_DUPLICATE_COSINE for other in selected_vectors
            ):
                continue
            selected.append((job, cv_scores[job.job_id]))
            selected_ids.add(job.job_id)
            if vec is not None:
                selected_vectors.append(vec)
            added += 1

    master_quota = min(5, limit)
    intent_quota = min(5, max(0, limit - master_quota))
    add_from(master_pool, master_quota)
    add_from(intent_pool, intent_quota)
    add_from(cv_pool, limit)
    return selected


def _drop_near_duplicates(
    scored: list[tuple[Job, float]],
    vectors: dict[str, np.ndarray],
    job_texts: dict[str, str],
) -> list[tuple[Job, float]]:
    """Catch the same role reposted with a different id or by a second source."""
    kept: list[tuple[Job, float]] = []
    kept_vectors: list[np.ndarray] = []
    for job, score in scored:
        vec = vectors.get(_key(job_texts[job.job_id]))
        if vec is not None and any(
            cosine(vec, other) >= NEAR_DUPLICATE_COSINE for other in kept_vectors
        ):
            log.debug("Dropping near-duplicate: %s at %s", job.title, job.company)
            continue
        kept.append((job, score))
        if vec is not None:
            kept_vectors.append(vec)
    return kept
