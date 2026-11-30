"""CV extraction and caching.

The CV is German but a large share of Berlin data roles are posted in English,
and cross-language cosine similarity is systematically weaker than same-language
similarity. Left alone that quietly distorts the embedding prefilter, so we keep
an LLM-written English rendering of the CV and match against whichever variant
scores higher.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import sqlite3
import subprocess
from pathlib import Path

from .config import CV_EN_PATH, CV_TEXT_PATH, ROOT
from . import db
from .normalize import collapse_whitespace

log = logging.getLogger(__name__)

_EN_PROMPT = """You are given a CV written in German. Rewrite it in English as a dense
skills-and-experience profile suitable for semantic matching against job postings.

Rules:
- Keep every technical skill, tool, method and domain term. Translate job titles and
  fields of study into their standard English equivalents.
- Keep employers, institutions and dates.
- No commentary, no headings, no markdown. Plain prose and comma-separated skill lists.
- Do not invent anything that is not in the source.

CV:
---
{cv}
---"""


def find_cv_pdf() -> Path | None:
    candidates = sorted(
        [*ROOT.glob("*.pdf"), *(ROOT / "profile").glob("*.pdf")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def extract_pdf_text(pdf: Path) -> str:
    """pdftotext if present, else pypdf. Neither is a hard dependency."""
    if shutil.which("pdftotext"):
        result = subprocess.run(
            ["pdftotext", "-layout", str(pdf), "-"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return collapse_whitespace(result.stdout)
        log.warning("pdftotext failed on %s: %s", pdf.name, result.stderr.strip()[:200])
    try:
        import pypdf  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(
            f"Cannot read {pdf.name}: install poppler-utils (for pdftotext) or `pip install pypdf`"
        ) from exc
    reader = pypdf.PdfReader(str(pdf))
    return collapse_whitespace("\n".join(page.extract_text() or "" for page in reader.pages))


def cv_text(conn: sqlite3.Connection, refresh: bool = False) -> str:
    """German CV text, re-extracted whenever the PDF's hash changes.

    `JOBAGENT_CV_TEXT` wins when set so the chat UI can score a selected person
    without picking up a leftover PDF in the repo root.
    """
    env_cv = (os.getenv("JOBAGENT_CV_TEXT") or "").strip()
    if env_cv:
        return collapse_whitespace(env_cv)
    pdf = find_cv_pdf()
    if pdf is None:
        if CV_TEXT_PATH.exists():
            return CV_TEXT_PATH.read_text(encoding="utf-8")
        raise RuntimeError(
            f"No CV PDF found in {ROOT} or {ROOT / 'profile'}, "
            "and neither profile/cv_de.txt nor JOBAGENT_CV_TEXT is set"
        )

    digest = _file_hash(pdf)
    stale = db.kv_get(conn, "cv_pdf_hash") != digest
    if refresh or stale or not CV_TEXT_PATH.exists():
        text = extract_pdf_text(pdf)
        CV_TEXT_PATH.write_text(text, encoding="utf-8")
        db.kv_set(conn, "cv_pdf_hash", digest)
        # The English rendering and the CV embeddings both describe the old file now.
        CV_EN_PATH.unlink(missing_ok=True)
        db.kv_set(conn, "cv_en_stale", "1")
        log.info("Extracted CV text from %s (%d chars)", pdf.name, len(text))
        return text
    return CV_TEXT_PATH.read_text(encoding="utf-8")


def cv_text_english(conn: sqlite3.Connection, refresh: bool = False) -> str | None:
    """Cached English rendering. Returns None when no LLM is configured."""
    if CV_EN_PATH.exists() and not refresh and db.kv_get(conn, "cv_en_stale") != "1":
        return CV_EN_PATH.read_text(encoding="utf-8")

    from .llm import complete_text  # local import keeps `cv` usable without a key

    german = cv_text(conn)
    text = complete_text(_EN_PROMPT.format(cv=german), max_tokens=1200)
    if not text:
        return None
    CV_EN_PATH.write_text(text, encoding="utf-8")
    db.kv_set(conn, "cv_en_stale", "0")
    log.info("Generated English CV rendering (%d chars)", len(text))
    return text


def cv_variants(conn: sqlite3.Connection) -> dict[str, str]:
    """Both language variants, keyed by name, for embedding and prompting."""
    variants = {"de": cv_text(conn)}
    english = cv_text_english(conn)
    if english:
        variants["en"] = english
    return variants
