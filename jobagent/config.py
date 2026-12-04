"""Configuration: secrets from the environment, everything else from profile.toml."""

from __future__ import annotations

import os
import tomllib
from datetime import date
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator

ROOT = Path(__file__).resolve().parent.parent
PROFILE_PATH = ROOT / "profile" / "profile.toml"
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "jobs.db"
INTERACTIVE_DB_PATH = DATA_DIR / "interactive" / "jobs.db"
PEOPLE_DIR = DATA_DIR / "people"
CV_TEXT_PATH = ROOT / "profile" / "cv_de.txt"
CV_EN_PATH = ROOT / "profile" / "cv_en.txt"


class Identity(BaseModel):
    name: str
    home_city: str
    relocate_within_germany: bool = True


class Languages(BaseModel):
    german: str
    english: str
    other: list[str] = Field(default_factory=list)


class Experience(BaseModel):
    seniority: str
    years_relevant: float
    graduation_date: date
    degree_country: str
    focus: str
    # Optional field of study. When set, the rubric scores how well the posting's
    # stated Studiengang matches; it is a boost, not a hard filter.
    degree: str = ""
    # What that label means for this person (Wirtschaftswissenschaften, Maschinenbau).
    # Empty means the degree label itself is the only field.
    degree_fields: list[str] = Field(default_factory=list)
    # Concrete tools and methods. Empty means the chat UI extracts them from the CV.
    skills: list[str] = Field(default_factory=list)


class Tracks(BaseModel):
    student_enabled: bool = True
    fulltime_enabled: bool = True


class CompanyBoards(BaseModel):
    """Employer career-page slugs. These feeds are not a city or keyword search."""

    personio: list[str] = Field(default_factory=list)
    greenhouse: list[str] = Field(default_factory=list)
    lever: list[str] = Field(default_factory=list)


class Search(BaseModel):
    fulltime_queries: list[str]
    student_queries: list[str]
    locations: list[str]
    radius_km: int = 50
    include_remote: bool = False
    include_germany_wide: bool = False
    published_within_days: int = 7
    max_per_query: int = 50
    boards: CompanyBoards = Field(default_factory=CompanyBoards)


class Filters(BaseModel):
    title_exclude: list[str]
    require_keyword_any: list[str]
    min_description_chars: int = 200
    company_blocklist: list[str] = Field(default_factory=list)
    # Standing words for this person's chat and one-job match. Not a hard filter.
    master_keywords: list[str] = Field(default_factory=list)


class Weights(BaseModel):
    skills: float
    seniority: float
    domain: float
    language: float
    location: float
    # 0 means the degree dimension is unused and the other five must already
    # sum to 1.0. Set this only when experience.degree is non-empty.
    degree: float = 0.0

    @model_validator(mode="after")
    def _sums_to_one(self) -> Weights:
        total = sum(self.as_dict().values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"[weights] must sum to 1.0, got {total:.4f}")
        return self

    def as_dict(self) -> dict[str, float]:
        data = {
            "skills": self.skills,
            "seniority": self.seniority,
            "domain": self.domain,
            "language": self.language,
            "location": self.location,
        }
        if self.degree:
            data["degree"] = self.degree
        return data


WEIGHT_NAMES = ("skills", "seniority", "domain", "language", "location", "degree")


def weights_from_points(points: dict[str, int]) -> Weights:
    """Turn six 0–100 boxes into weights that sum to 1. The boxes must total 100."""
    values = [int(points[name]) for name in WEIGHT_NAMES]
    if any(value < 0 or value > 100 for value in values) or sum(values) != 100:
        raise ValueError(f"weights must total 100, got {sum(values)}")
    fractions: dict[str, float] = {}
    running = 0.0
    for name, value in zip(WEIGHT_NAMES[:-1], values[:-1], strict=True):
        fractions[name] = value / 100
        running += fractions[name]
    fractions[WEIGHT_NAMES[-1]] = round(1.0 - running, 10)
    return Weights(**fractions)


class Scoring(BaseModel):
    max_llm_jobs_per_run: int = 25
    embed_shortlist: int = 40
    description_char_limit: int = 6000
    disqualifier_cap: int = 20


class Visa(BaseModel):
    needs_sponsorship: bool = True
    threshold_standard_eur: float
    threshold_shortage_or_graduate_eur: float
    graduate_bracket_years: int = 3
    blocked_cap: int = 20
    below_threshold_cap: int = 25
    multiplier_unlikely: float = 0.6
    multiplier_unknown: float = 0.9
    sponsor_size_threshold: int = 250


class Chance(BaseModel):
    base_response_rate: float = 0.30
    applications_per_day: int = 3
    rolling_days: int = 7


class Outcomes(BaseModel):
    maturity_days: int = 21
    min_resolved_for_calibration: int = 30


class Digest(BaseModel):
    top_n: int = 25
    min_score_to_show: int = 35


class Profile(BaseModel):
    identity: Identity
    languages: Languages
    experience: Experience
    tracks: Tracks
    search: Search
    filters: Filters
    weights: Weights
    scoring: Scoring
    visa: Visa
    chance: Chance
    outcomes: Outcomes
    digest: Digest

    def applicable_blue_card_threshold(self, on: date | None = None) -> float:
        """The lower bracket applies while the degree is under three years old."""
        on = on or date.today()
        years_since = (on - self.experience.graduation_date).days / 365.25
        if years_since <= self.visa.graduate_bracket_years:
            return self.visa.threshold_shortage_or_graduate_eur
        return self.visa.threshold_standard_eur


class Secrets(BaseModel):
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    openai_embed_model: str = "text-embedding-3-small"
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None
    adzuna_app_id: str | None = None
    adzuna_app_key: str | None = None

    @property
    def has_openai(self) -> bool:
        return bool(self.openai_api_key)

    @property
    def has_telegram(self) -> bool:
        return bool(self.telegram_bot_token and self.telegram_chat_id)

    @property
    def has_adzuna(self) -> bool:
        return bool(self.adzuna_app_id and self.adzuna_app_key)


def _toml_atom(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, list):
        return "[" + ", ".join(_toml_atom(item) for item in value) + "]"
    text = str(value)
    escaped = text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def _profile_to_toml(profile: Profile) -> str:
    data = profile.model_dump(mode="python")
    lines = [
        "# Written by job-agent. profile.toml is gitignored.",
        "",
    ]
    for section, values in data.items():
        lines.append(f"[{section}]")
        if not isinstance(values, dict):
            continue
        nested: list[tuple[str, dict]] = []
        for key, raw in values.items():
            if isinstance(raw, dict):
                nested.append((key, raw))
                continue
            lines.append(f"{key} = {_toml_atom(raw)}")
        lines.append("")
        for key, raw in nested:
            lines.append(f"[{section}.{key}]")
            for child, child_raw in raw.items():
                lines.append(f"{child} = {_toml_atom(child_raw)}")
            lines.append("")
    return "\n".join(lines)


def load_template_profile() -> Profile:
    """Public example used as visa/weights defaults for chat people, not the cron file."""
    example = ROOT / "profile" / "profile.toml.example"
    with open(example, "rb") as fh:
        return Profile.model_validate(tomllib.load(fh))


def save_profile(profile: Profile, path: Path | None = None) -> None:
    """Write `profile.toml` and drop the load cache so the next read is fresh."""
    path = path or PROFILE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_profile_to_toml(profile), encoding="utf-8")
    load_profile.cache_clear()


@lru_cache(maxsize=1)
def load_profile(path: Path | None = None) -> Profile:
    path = path or PROFILE_PATH
    if not path.exists() and path == PROFILE_PATH:
        example = ROOT / "profile" / "profile.toml.example"
        if example.exists():
            path = example
    with open(path, "rb") as fh:
        return Profile.model_validate(tomllib.load(fh))


@lru_cache(maxsize=1)
def load_secrets() -> Secrets:
    load_dotenv(ROOT / ".env")
    return Secrets(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_model=os.getenv("OPENAI_MODEL") or "gpt-4o-mini",
        openai_embed_model=os.getenv("OPENAI_EMBED_MODEL") or "text-embedding-3-small",
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN"),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID"),
        adzuna_app_id=os.getenv("ADZUNA_APP_ID"),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY"),
    )
