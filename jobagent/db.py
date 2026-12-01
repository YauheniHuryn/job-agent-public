"""SQLite persistence. Every write is idempotent so a run can be repeated safely."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from .config import DB_PATH
from .models import Job, OutcomeStatus, RubricScores, ScoredJob, Track, VisaVerdict

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id          TEXT PRIMARY KEY,
    source          TEXT NOT NULL,
    source_id       TEXT NOT NULL,
    dedupe_key      TEXT NOT NULL,
    title           TEXT NOT NULL,
    company         TEXT,
    location        TEXT,
    region          TEXT,
    remote          INTEGER NOT NULL DEFAULT 0,
    url             TEXT,
    description     TEXT NOT NULL DEFAULT '',
    published       TEXT,
    extra           TEXT NOT NULL DEFAULT '{}',
    track           TEXT,
    first_seen      TEXT NOT NULL,
    last_seen       TEXT NOT NULL,
    filter_reason   TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_dedupe ON jobs(dedupe_key);
CREATE INDEX IF NOT EXISTS idx_jobs_first_seen ON jobs(first_seen);

CREATE TABLE IF NOT EXISTS embeddings (
    key        TEXT PRIMARY KEY,
    model      TEXT NOT NULL,
    dim        INTEGER NOT NULL,
    vector     BLOB NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scores (
    job_id         TEXT PRIMARY KEY REFERENCES jobs(job_id),
    run_id         INTEGER,
    track          TEXT,
    cosine         REAL,
    subscores      TEXT NOT NULL,
    fit_raw        REAL NOT NULL,
    visa_state     TEXT,
    visa_reason    TEXT,
    score          REAL NOT NULL,
    model          TEXT,
    scored_at      TEXT NOT NULL,
    master_keyword TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS applications (
    id                         INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id                     TEXT NOT NULL REFERENCES jobs(job_id),
    applied_at                 TEXT NOT NULL,
    status                     TEXT NOT NULL,
    status_changed_at          TEXT,
    days_since_posted_at_apply INTEGER,
    had_referral               INTEGER NOT NULL DEFAULT 0,
    note                       TEXT,
    UNIQUE(job_id)
);

CREATE TABLE IF NOT EXISTS runs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at    TEXT NOT NULL,
    finished_at   TEXT,
    status        TEXT NOT NULL,
    n_fetched     INTEGER DEFAULT 0,
    n_new         INTEGER DEFAULT 0,
    n_scored      INTEGER DEFAULT 0,
    chance        REAL,
    cost_estimate REAL,
    notes         TEXT
);

CREATE TABLE IF NOT EXISTS daily_chance (
    day        TEXT PRIMARY KEY,
    chance     REAL NOT NULL,
    n_jobs     INTEGER NOT NULL,
    calibrated INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS digest_index (
    day      TEXT NOT NULL,
    position INTEGER NOT NULL,
    job_id   TEXT NOT NULL REFERENCES jobs(job_id),
    PRIMARY KEY (day, position)
);

CREATE TABLE IF NOT EXISTS kv (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


SCHEMA_VERSION = 1


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _schema_version(conn: sqlite3.Connection) -> int:
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_version'"
    ).fetchone()
    if row is None:
        return 0
    current = conn.execute("SELECT version FROM schema_version LIMIT 1").fetchone()
    return int(current[0]) if current else 0


def _set_schema_version(conn: sqlite3.Connection, version: int) -> None:
    conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
    conn.execute("DELETE FROM schema_version")
    conn.execute("INSERT INTO schema_version (version) VALUES (?)", (version,))


def migrate(conn: sqlite3.Connection) -> None:
    """Apply ordered schema upgrades to existing databases."""
    version = _schema_version(conn)
    if version < 1:
        columns = _table_columns(conn, "scores")
        if "master_keyword" not in columns:
            conn.execute("ALTER TABLE scores ADD COLUMN master_keyword TEXT NOT NULL DEFAULT ''")
        _set_schema_version(conn, 1)
        version = 1
    if version < SCHEMA_VERSION:
        _set_schema_version(conn, SCHEMA_VERSION)


@contextmanager
def connect(path: Path | None = None) -> Iterator[sqlite3.Connection]:
    path = path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    with suppress(sqlite3.Error):
        conn.execute("PRAGMA journal_mode = WAL")
    try:
        conn.executescript(SCHEMA)
        migrate(conn)
        yield conn
        conn.commit()
    finally:
        conn.close()


# --- jobs ---------------------------------------------------------------------


def upsert_job(conn: sqlite3.Connection, job: Job, dedupe_key: str, track: str) -> bool:
    """Insert or refresh a posting. Returns True when it was seen for the first time."""
    now = _now()
    cur = conn.execute("SELECT 1 FROM jobs WHERE job_id = ?", (job.job_id,))
    exists = cur.fetchone() is not None
    if exists:
        conn.execute(
            "UPDATE jobs SET last_seen = ?, description = CASE WHEN length(?) > length(description) "
            "THEN ? ELSE description END WHERE job_id = ?",
            (now, job.description, job.description, job.job_id),
        )
        return False
    conn.execute(
        """INSERT INTO jobs (job_id, source, source_id, dedupe_key, title, company, location,
                             region, remote, url, description, published, extra, track,
                             first_seen, last_seen)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            job.job_id,
            job.source,
            job.source_id,
            dedupe_key,
            job.title,
            job.company,
            job.location,
            job.region,
            int(job.remote),
            job.url,
            job.description,
            job.published.isoformat() if job.published else None,
            json.dumps(job.extra, ensure_ascii=False),
            track,
            now,
            now,
        ),
    )
    return True


def set_filter_reason(conn: sqlite3.Connection, job_id: str, reason: str | None) -> None:
    conn.execute("UPDATE jobs SET filter_reason = ? WHERE job_id = ?", (reason, job_id))


def clear_filter_reasons(conn: sqlite3.Connection) -> int:
    """Forget prior rejects so a new scope can revive false negatives."""
    cur = conn.execute("UPDATE jobs SET filter_reason = NULL WHERE filter_reason IS NOT NULL")
    return int(cur.rowcount or 0)


def row_to_job(row: sqlite3.Row) -> Job:
    return Job(
        source=row["source"],
        source_id=row["source_id"],
        title=row["title"],
        company=row["company"],
        location=row["location"],
        region=row["region"],
        remote=bool(row["remote"]),
        url=row["url"],
        description=row["description"],
        published=date.fromisoformat(row["published"]) if row["published"] else None,
        extra=json.loads(row["extra"]),
    )


def unscored_jobs(
    conn: sqlite3.Connection, include_filtered: bool = False
) -> list[tuple[Job, str]]:
    """Postings that passed the filters and have no score row yet."""
    clause = "" if include_filtered else "AND j.filter_reason IS NULL"
    rows = conn.execute(
        f"""SELECT j.* FROM jobs j
            LEFT JOIN scores s ON s.job_id = j.job_id
            WHERE s.job_id IS NULL {clause}
            ORDER BY j.first_seen DESC"""
    ).fetchall()
    return [(row_to_job(r), r["track"] or Track.FULLTIME.value) for r in rows]


def jobs_needing_filter(conn: sqlite3.Connection) -> list[tuple[Job, str]]:
    rows = conn.execute("SELECT * FROM jobs WHERE filter_reason IS NULL").fetchall()
    return [(row_to_job(r), r["track"] or Track.FULLTIME.value) for r in rows]


def recent_dedupe_keys(conn: sqlite3.Connection, days: int = 14) -> dict[str, str]:
    cutoff = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")
    rows = conn.execute(
        "SELECT dedupe_key, job_id FROM jobs WHERE first_seen >= ?", (cutoff,)
    ).fetchall()
    return {r["dedupe_key"]: r["job_id"] for r in rows}


# --- embeddings ---------------------------------------------------------------


def get_embedding(conn: sqlite3.Connection, key: str, model: str) -> np.ndarray | None:
    row = conn.execute(
        "SELECT vector, dim FROM embeddings WHERE key = ? AND model = ?", (key, model)
    ).fetchone()
    if row is None:
        return None
    return np.frombuffer(row["vector"], dtype=np.float32)


def put_embedding(conn: sqlite3.Connection, key: str, model: str, vector: np.ndarray) -> None:
    vec = np.asarray(vector, dtype=np.float32)
    conn.execute(
        "INSERT OR REPLACE INTO embeddings (key, model, dim, vector, created_at) VALUES (?,?,?,?,?)",
        (key, model, len(vec), vec.tobytes(), _now()),
    )


# --- scores -------------------------------------------------------------------


def save_score(conn: sqlite3.Connection, scored: ScoredJob, run_id: int | None, model: str) -> None:
    conn.execute(
        """INSERT OR REPLACE INTO scores (job_id, run_id, track, cosine, subscores, fit_raw,
                                          visa_state, visa_reason, score, model, scored_at,
                                          master_keyword)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            scored.job.job_id,
            run_id,
            scored.track.value,
            scored.cosine,
            scored.rubric.model_dump_json() if scored.rubric else "{}",
            scored.fit_raw,
            scored.visa.state if scored.visa else None,
            scored.visa.reason if scored.visa else None,
            scored.score,
            model,
            _now(),
            scored.master_keyword or "",
        ),
    )


def load_scored(conn: sqlite3.Connection, job_ids: list[str] | None = None) -> list[ScoredJob]:
    query = """SELECT s.*, j.* FROM scores s JOIN jobs j ON j.job_id = s.job_id"""
    params: tuple = ()
    # Distinguish "all rows" (None) from "no matching ids" ([]). An empty list
    # used to fall through and return every score.
    if job_ids is not None:
        if not job_ids:
            return []
        marks = ",".join("?" for _ in job_ids)
        query += f" WHERE s.job_id IN ({marks})"
        params = tuple(job_ids)
    out: list[ScoredJob] = []
    keys: set[str] = set()
    for row in conn.execute(query, params).fetchall():
        if not keys:
            keys = set(row.keys())
        subs = json.loads(row["subscores"]) or None
        out.append(
            ScoredJob(
                job=row_to_job(row),
                track=Track(row["track"] or "fulltime"),
                cosine=row["cosine"],
                rubric=RubricScores.model_validate(subs) if subs else None,
                fit_raw=row["fit_raw"],
                visa=VisaVerdict(
                    state=row["visa_state"] or "unknown", reason=row["visa_reason"] or ""
                ),
                score=row["score"],
                scored_at=datetime.fromisoformat(row["scored_at"]),
                master_keyword=(row["master_keyword"] if "master_keyword" in keys else "") or "",
            )
        )
    return out


def scores_for_day(conn: sqlite3.Connection, day: date) -> list[ScoredJob]:
    rows = conn.execute(
        "SELECT job_id FROM scores WHERE date(scored_at) = ?", (day.isoformat(),)
    ).fetchall()
    return load_scored(conn, [r["job_id"] for r in rows])


def load_scored_since(conn: sqlite3.Connection, since: datetime) -> list[ScoredJob]:
    """Scored jobs whose posting was first seen at or after `since`, newest first."""
    cutoff = since.isoformat(timespec="seconds")
    rows = conn.execute(
        """SELECT s.job_id FROM scores s
           JOIN jobs j ON j.job_id = s.job_id
           WHERE j.first_seen >= ?
           ORDER BY j.first_seen DESC""",
        (cutoff,),
    ).fetchall()
    ids = [row["job_id"] for row in rows]
    if not ids:
        return []
    by_id = {item.job.job_id: item for item in load_scored(conn, ids)}
    return [by_id[job_id] for job_id in ids if job_id in by_id]


def top_filter_reasons(
    conn: sqlite3.Connection,
    *,
    since: datetime | None = None,
    limit: int = 3,
) -> list[tuple[str, int]]:
    """Most common filter_reason values, optionally limited to jobs first seen since `since`."""
    if since is None:
        rows = conn.execute(
            """SELECT filter_reason, COUNT(*) n FROM jobs
               WHERE filter_reason IS NOT NULL
               GROUP BY filter_reason ORDER BY n DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    else:
        rows = conn.execute(
            """SELECT filter_reason, COUNT(*) n FROM jobs
               WHERE filter_reason IS NOT NULL AND first_seen >= ?
               GROUP BY filter_reason ORDER BY n DESC LIMIT ?""",
            (since.isoformat(timespec="seconds"), limit),
        ).fetchall()
    return [(str(row["filter_reason"]), int(row["n"])) for row in rows]


# --- applications -------------------------------------------------------------


def log_application(
    conn: sqlite3.Connection,
    job_id: str,
    status: OutcomeStatus,
    applied_at: date | None = None,
    days_since_posted: int | None = None,
    had_referral: bool = False,
    note: str | None = None,
) -> None:
    now = _now()
    existing = conn.execute("SELECT id FROM applications WHERE job_id = ?", (job_id,)).fetchone()
    if existing:
        conn.execute(
            "UPDATE applications SET status = ?, status_changed_at = ?, note = COALESCE(?, note) "
            "WHERE job_id = ?",
            (status.value, now, note, job_id),
        )
        return
    conn.execute(
        """INSERT INTO applications (job_id, applied_at, status, status_changed_at,
                                     days_since_posted_at_apply, had_referral, note)
           VALUES (?,?,?,?,?,?,?)""",
        (
            job_id,
            (applied_at or date.today()).isoformat(),
            status.value,
            now,
            days_since_posted,
            int(had_referral),
            note,
        ),
    )


def all_applications(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT a.*, s.score, s.fit_raw, s.subscores, j.source, j.company, j.title, j.published
           FROM applications a
           LEFT JOIN scores s ON s.job_id = a.job_id
           LEFT JOIN jobs j ON j.job_id = a.job_id
           ORDER BY a.applied_at"""
    ).fetchall()


def company_history(conn: sqlite3.Connection, company: str) -> tuple[int, int]:
    """(applications, human responses) for one employer, for the repeat-employer downweight."""
    rows = conn.execute(
        """SELECT a.status FROM applications a JOIN jobs j ON j.job_id = a.job_id
           WHERE lower(j.company) = lower(?)""",
        (company,),
    ).fetchall()
    total = len(rows)
    responses = sum(1 for r in rows if OutcomeStatus(r["status"]).is_human_response)
    return total, responses


# --- runs and chance ----------------------------------------------------------


def start_run(conn: sqlite3.Connection) -> int:
    cur = conn.execute("INSERT INTO runs (started_at, status) VALUES (?, 'running')", (_now(),))
    conn.commit()
    return int(cur.lastrowid or 0)


def finish_run(conn: sqlite3.Connection, run_id: int, **fields) -> None:
    fields.setdefault("status", "ok")
    fields["finished_at"] = _now()
    sets = ", ".join(f"{k} = ?" for k in fields)
    conn.execute(f"UPDATE runs SET {sets} WHERE id = ?", (*fields.values(), run_id))


def save_daily_chance(
    conn: sqlite3.Connection, day: date, chance: float, n_jobs: int, calibrated: bool
) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO daily_chance (day, chance, n_jobs, calibrated, created_at) "
        "VALUES (?,?,?,?,?)",
        (day.isoformat(), chance, n_jobs, int(calibrated), _now()),
    )


def recent_chances(conn: sqlite3.Connection, days: int) -> list[float]:
    cutoff = (date.today() - timedelta(days=days)).isoformat()
    rows = conn.execute(
        "SELECT chance FROM daily_chance WHERE day >= ? ORDER BY day", (cutoff,)
    ).fetchall()
    return [r["chance"] for r in rows]


# --- digest index -------------------------------------------------------------
# Maps the numbers shown in the morning digest to job_ids, so that logging an
# application is `log-outcome 3` rather than a copy-pasted id.


def save_digest_index(conn: sqlite3.Connection, day: date, job_ids: list[str]) -> None:
    conn.execute("DELETE FROM digest_index WHERE day = ?", (day.isoformat(),))
    conn.executemany(
        "INSERT INTO digest_index (day, position, job_id) VALUES (?,?,?)",
        [(day.isoformat(), position, job_id) for position, job_id in enumerate(job_ids, 1)],
    )


def resolve_digest_ref(
    conn: sqlite3.Connection, ref: str, day: date | None = None
) -> tuple[str | None, str | None]:
    """Resolve a digest number to a job_id. Returns (job_id, error message)."""
    if not ref.isdigit():
        return ref, None  # already a job_id

    if day is not None:
        row = conn.execute(
            "SELECT job_id FROM digest_index WHERE day = ? AND position = ?",
            (day.isoformat(), int(ref)),
        ).fetchone()
        if row:
            return row["job_id"], None
        return None, f"No entry #{ref} in the digest for {day.isoformat()}."

    latest = conn.execute("SELECT MAX(day) d FROM digest_index").fetchone()["d"]
    if not latest:
        return None, "No digest has been generated yet, so there are no numbers to resolve."
    row = conn.execute(
        "SELECT job_id FROM digest_index WHERE day = ? AND position = ?", (latest, int(ref))
    ).fetchone()
    if row:
        return row["job_id"], None
    count = conn.execute("SELECT COUNT(*) n FROM digest_index WHERE day = ?", (latest,)).fetchone()[
        "n"
    ]
    return None, f"The digest for {latest} has {count} entries, so #{ref} does not exist."


def kv_get(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else None


def kv_set(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute("INSERT OR REPLACE INTO kv (key, value) VALUES (?,?)", (key, value))
