"""Text cleanup, track classification and dedupe keys."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from html.parser import HTMLParser

from .models import Job, Track

_BLOCK_TAGS = {
    "p",
    "br",
    "div",
    "li",
    "tr",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "ul",
    "ol",
    "table",
}


class _Stripper(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")


def strip_html(text: str) -> str:
    if not text:
        return ""
    if "<" not in text:
        return collapse_whitespace(text)
    parser = _Stripper()
    parser.feed(text)
    parser.close()
    return collapse_whitespace("".join(parser.parts))


def collapse_whitespace(text: str) -> str:
    text = text.replace("\xa0", " ").replace("\u200b", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return "\n".join(line.strip() for line in text.split("\n")).strip()


def fold(text: str) -> str:
    """Lowercase, strip accents and punctuation. For matching and dedupe only."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.replace("ß", "ss")
    return re.sub(r"[^a-z0-9 ]+", " ", text).strip()


def keyword_matches(haystack: str, keyword: str) -> bool:
    """Whole-word match against already-folded text.

    Substring matching is unsafe for the short keywords in this domain: `ml`
    appears inside "html", `bi` inside "Ausbildung", `ki` inside "banking".
    """
    needle = fold(keyword)
    if not needle:
        return False
    return re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", haystack) is not None


def any_keyword_matches(haystack: str, keywords: list[str] | set[str]) -> bool:
    return any(keyword_matches(haystack, k) for k in keywords)


_GENDER_MARKERS = re.compile(
    r"\(\s*[mwfdxa]\s*(?:[/:*_]\s*[mwfdxa]\s*)*\)|\(m/w/d\)|\(all genders\)|\(gn\)",
    re.IGNORECASE,
)


def normalize_title(title: str) -> str:
    """Drop the (m/w/d)-style markers that make otherwise identical titles differ."""
    return collapse_whitespace(_GENDER_MARKERS.sub(" ", title))


def dedupe_key(job: Job) -> str:
    city = fold((job.location or "").split(",")[0])
    basis = "|".join([fold(job.company or ""), fold(normalize_title(job.title)), city])
    return hashlib.sha1(basis.encode("utf-8")).hexdigest()


_REMOTE_PATTERNS = re.compile(
    r"\b(remote|homeoffice|home[- ]office|telearbeit|heimarbeit|mobiles arbeiten|"
    r"work from home|full[- ]remote|100\s*%\s*remote)\b",
    re.IGNORECASE,
)

_STUDENT_PATTERNS = re.compile(
    r"\b(werkstudent\w*|werkstudium|praktikum|praktikant\w*|internship|intern|"
    r"studentische\s+hilfskraft|stud\.?\s*hilfskraft|hiwi|working\s+student|"
    r"abschlussarbeit|bachelorarbeit|masterarbeit|thesis)\b",
    re.IGNORECASE,
)


def detect_remote(job: Job) -> bool:
    if job.remote:
        return True
    # The location field matters: boards carry "Remote - Germany" as a location
    # while leaving their own remote flag false.
    haystack = f"{job.title}\n{job.location or ''}\n{job.description[:4000]}"
    if re.search(r"\bho\b", str(job.extra.get("arbeitszeitmodelle", "")), re.IGNORECASE):
        return True
    return bool(_REMOTE_PATTERNS.search(haystack))


def classify_track(job: Job) -> Track:
    """Student-compatible roles need no Blue Card, so they follow different rules."""
    if _STUDENT_PATTERNS.search(job.title):
        return Track.STUDENT
    angebotsart = str(job.extra.get("angebotsart", ""))
    if "PRAKTIKUM" in angebotsart.upper() or "TRAINEE" in angebotsart.upper():
        return Track.STUDENT
    # Only trust the body when the title is silent, and only near the top of it.
    if _STUDENT_PATTERNS.search(job.description[:600]):
        return Track.STUDENT
    return Track.FULLTIME
