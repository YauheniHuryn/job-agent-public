"""Run orchestration: ingest, filter, shortlist, score, then deliver.

Every stage is idempotent, so re-running after a failure costs only what was not
already done. Source failures are isolated: one dead API must not lose the run.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from . import chance as chance_mod
from . import cv as cv_mod
from . import db, digest, embed, filters, llm, score
from .config import Profile, load_profile
from .models import Job, ScoredJob, Track
from .normalize import classify_track, dedupe_key, detect_remote
from .notify import telegram
from .sources import build_sources

log = logging.getLogger(__name__)


@dataclass
class RunResult:
    fetched: int = 0
    new: int = 0
    kept: int = 0
    filtered: int = 0
    shortlisted: int = 0
    scored: int = 0
    chance: float = 0.0
    rolling: float | None = None
    digest_text: str = ""
    delivered: bool = False
    cost_usd: float = 0.0
    errors: list[str] = field(default_factory=list)
    scored_jobs: list[ScoredJob] = field(default_factory=list)


def ingest(conn: sqlite3.Connection, profile: Profile, result: RunResult) -> list[tuple[Job, Track]]:
    """Fetch from every available source and persist anything unseen."""

    def detail_cache(refnr: str) -> str | None:
        row = conn.execute(
            "SELECT description FROM jobs WHERE job_id = ?", (f"bundesagentur:{refnr}",)
        ).fetchone()
        return row["description"] if row and row["description"] else None

    seen_keys = db.recent_dedupe_keys(conn)
    fresh: list[tuple[Job, Track]] = []
    sources_tried = 0
    sources_soft_failed = 0

    for source in build_sources(detail_cache=detail_cache):
        if not source.available():
            continue
        sources_tried += 1
        client = getattr(source, "client", None)
        if client is not None:
            client.last_transport_error = None
        try:
            jobs = source.fetch(profile)
        except Exception as exc:  # noqa: BLE001 - isolate per source
            log.exception("Source %s failed", source.name)
            result.errors.append(f"{source.name}: {exc}")
            sources_soft_failed += 1
            continue

        transport = getattr(client, "last_transport_error", None) if client else None
        if not jobs and transport:
            result.errors.append(f"{source.name}: {transport}")
            sources_soft_failed += 1
            continue

        result.fetched += len(jobs)
        for job in jobs:
            job.remote = detect_remote(job)
            track = classify_track(job)
            key = dedupe_key(job)
            if key in seen_keys and seen_keys[key] != job.job_id:
                log.debug("Duplicate of %s: %s", seen_keys[key], job.title)
                continue
            if db.upsert_job(conn, job, key, track.value):
                result.new += 1
                fresh.append((job, track))
                seen_keys[key] = job.job_id
    if sources_tried and sources_soft_failed == sources_tried and result.fetched == 0:
        result.errors.append("every enabled source failed to fetch")
    conn.commit()
    log.info("Ingest: %d fetched, %d new", result.fetched, result.new)
    return fresh


def filter_stage(
    conn: sqlite3.Connection, profile: Profile, candidates: list[tuple[Job, Track]], result: RunResult
) -> list[tuple[Job, Track]]:
    """Re-evaluate every unscored row so city or keyword edits can revive rejects."""
    db.clear_filter_reasons(conn)
    pool: dict[str, tuple[Job, Track]] = {}
    for job, track in candidates:
        pool[job.job_id] = (job, track if isinstance(track, Track) else Track(track))
    for job, track in db.unscored_jobs(conn, include_filtered=True):
        pool.setdefault(job.job_id, (job, Track(track)))
    survivors, rejected = filters.apply_filters(list(pool.values()), profile)
    for job_id, reason in rejected.items():
        db.set_filter_reason(conn, job_id, reason)
    # Survivors keep a null filter_reason after the clear above.
    conn.commit()
    result.filtered = len(rejected)
    result.kept = len(survivors)
    return survivors


def score_stage(
    conn: sqlite3.Connection,
    profile: Profile,
    candidates: list[tuple[Job, Track]],
    result: RunResult,
    run_id: int | None,
    dry_run: bool = False,
    asked: str = "",
) -> list[ScoredJob]:
    if not candidates:
        return []

    variants = cv_mod.cv_variants(conn) if llm.available() else {"de": cv_mod.cv_text(conn)}
    jobs = [job for job, _ in candidates]
    tracks = {job.job_id: track for job, track in candidates}

    shortlist = embed.select_jobs(
        conn,
        jobs,
        variants,
        profile,
        asked=asked,
        pool_n=profile.scoring.embed_shortlist,
        limit=profile.scoring.max_llm_jobs_per_run,
    )
    conn.commit()
    result.shortlisted = len(shortlist)

    if dry_run:
        log.info("Dry run: skipping %d rubric calls", len(shortlist))
        return [
            ScoredJob(job=job, track=tracks[job.job_id], cosine=cos, score=round(cos * 100, 1))
            for job, cos in shortlist[: profile.digest.top_n]
        ]

    cv_for_prompt = variants.get("de", "")
    scored: list[ScoredJob] = []
    for job, cos in shortlist:
        item = score.score_job(
            job, tracks[job.job_id], profile, cv_for_prompt, cosine=cos, asked=asked
        )
        if item is None:
            result.errors.append(f"scoring failed: {job.job_id}")
            continue
        db.save_score(conn, item, run_id, model=llm.load_secrets().openai_model)
        scored.append(item)
    conn.commit()
    result.scored = len(scored)
    log.info("Scored %d postings", len(scored))
    return scored


def run(
    profile: Profile | None = None,
    dry_run: bool = False,
    send: bool = True,
    skip_ingest: bool = False,
    track: Track | None = None,
    db_path: Path | None = None,
) -> RunResult:
    """When `track` is set, only that track is scored and only it reaches the digest."""
    profile = profile or load_profile()
    result = RunResult()

    with db.connect(db_path) as conn:
        run_id = db.start_run(conn)
        try:
            if skip_ingest:
                candidates = db.unscored_jobs(conn)
                candidates = [(job, Track(track)) for job, track in candidates]
            else:
                ingest(conn, profile, result)
                pending = db.unscored_jobs(conn)
                candidates = [(job, Track(track)) for job, track in pending]

            candidates = filter_stage(conn, profile, candidates, result)
            if track:
                candidates = [pair for pair in candidates if pair[1] is track]
                log.info("Restricted to the %s track: %d candidates", track.value, len(candidates))
            scored = score_stage(conn, profile, candidates, result, run_id, dry_run)

            # Chance uses today's scores only; the message may also list recent stored ones.
            today = scored if dry_run else chance_mod.today_scored(conn)
            if track:
                today = [item for item in today if item.track is track]
            recent = db.load_scored_since(conn, digest.recent_since())
            if track:
                recent = [item for item in recent if item.track is track]
            display = digest.merge_digest_pool(today, recent)
            value, calibration, _ = chance_mod.daily_chance(conn, today, profile)
            result.chance = value
            if not dry_run:
                chance_mod.record_daily(conn, value, len(today), calibration.fitted)
            result.rolling = chance_mod.rolling_chance(conn, profile)

            result.scored_jobs = display
            day_start = datetime.combine(date.today(), datetime.min.time())
            stats = digest.DigestStats(
                fetched=result.fetched,
                new=result.new,
                kept=result.kept,
                filtered=result.filtered,
                scored_today=len(today),
                recent_days=digest.RECENT_DIGEST_DAYS,
                top_filters=db.top_filter_reasons(conn, since=day_start, limit=3),
            )
            result.digest_text = digest.render_telegram(
                display, value, calibration, profile, result.rolling, stats=stats
            )
            if not dry_run:
                # Store the displayed order so `log-outcome <n>` resolves to a job.
                db.save_digest_index(
                    conn, date.today(), digest.ordered_job_ids(display, profile)
                )
            if send and not dry_run:
                result.delivered = telegram.send(result.digest_text)

            result.cost_usd = llm.USAGE.cost_usd
            db.finish_run(
                conn,
                run_id,
                status="ok" if not result.errors else "partial",
                n_fetched=result.fetched,
                n_new=result.new,
                n_scored=result.scored,
                chance=result.chance,
                cost_estimate=result.cost_usd,
                notes="; ".join(result.errors)[:2000] or None,
            )
        except Exception as exc:  # noqa: BLE001
            db.finish_run(conn, run_id, status="failed", notes=str(exc)[:2000])
            raise
    return result
