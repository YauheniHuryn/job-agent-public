"""On-disk roster of chat people. The daily profile.toml is not used here."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .brief import SearchBrief, apply_brief, concrete_skills, extract_brief, search_keywords
from .chat import (
    ChatScope,
    ChatSession,
    ProfileCard,
    extract_skills,
    fresh_scope,
    scope_from_profile,
)
from .config import (
    PEOPLE_DIR,
    Profile,
    load_profile,
    load_template_profile,
    save_profile,
)


class PersonMeta(BaseModel):
    id: str
    name: str
    created_at: str = ""


class Roster(BaseModel):
    people: list[PersonMeta] = Field(default_factory=list)
    active: str | None = None


class ChatMeta(BaseModel):
    id: str
    title: str
    created_at: str = ""


class ChatIndex(BaseModel):
    active: str = "1"
    chats: list[ChatMeta] = Field(default_factory=list)


class PersonRecord:
    def __init__(
        self,
        meta: PersonMeta,
        directory: Path,
        cv_text: str,
        overlay: Profile,
        card: ProfileCard | None,
        log: list[dict[str, Any]],
        last_state: dict[str, Any] | None,
        messages: list[Any],
        chat_id: str = "1",
        scope: ChatScope | None = None,
        chats: list[ChatMeta] | None = None,
    ) -> None:
        self.meta = meta
        self.directory = directory
        self.cv_text = cv_text
        self.overlay = overlay
        self.card = card
        self.log = log
        self.last_state = last_state
        self.messages = messages
        self.chat_id = chat_id
        self.scope = scope
        self.chats = list(chats or [])


def people_dir() -> Path:
    raw = (os.getenv("JOBAGENT_PEOPLE_DIR") or "").strip()
    return Path(raw) if raw else PEOPLE_DIR


def _roster_path() -> Path:
    return people_dir() / "roster.json"


def _slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (name or "").lower()).strip("-")
    return slug or "person"


def load_roster() -> Roster:
    path = _roster_path()
    if path.exists():
        return Roster.model_validate(json.loads(path.read_text(encoding="utf-8")))
    roster = Roster()
    root = people_dir()
    if not root.exists():
        return roster
    for child in sorted(root.iterdir()):
        meta_path = child / "meta.json"
        if meta_path.exists():
            roster.people.append(
                PersonMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
            )
    if roster.people:
        roster.active = roster.people[0].id
    return roster


def save_roster(roster: Roster) -> None:
    root = people_dir()
    root.mkdir(parents=True, exist_ok=True)
    _roster_path().write_text(
        roster.model_dump_json(indent=2),
        encoding="utf-8",
    )


def list_people() -> list[PersonMeta]:
    return list(load_roster().people)


def person_directory(person_id: str) -> Path:
    return people_dir() / person_id


def _unique_id(name: str, taken: set[str]) -> str:
    base = _slug(name)
    candidate = base
    n = 2
    while candidate in taken:
        candidate = f"{base}-{n}"
        n += 1
    return candidate


def derive_overlay(
    cv_text: str,
    filename: str = "cv.pdf",
    *,
    brief_extractor: Callable[[str, list[str]], SearchBrief] | None = None,
    skill_extractor: Callable[[str], list[str]] | None = None,
    defaults: Profile | None = None,
) -> tuple[Profile, ProfileCard]:
    """Build a chat overlay from a CV. Visa/weights come from the example template."""
    template = (defaults or load_template_profile()).model_copy(deep=True)
    extractor = brief_extractor or extract_brief
    skills_fn = skill_extractor or extract_skills
    brief = extractor(cv_text, [])
    overlay = apply_brief(template, brief)
    skills = concrete_skills(list(skills_fn(cv_text or "")))
    overlay.experience.skills = skills
    # The example template is a data-science profile. A new CV must not keep
    # that focus or the python/sql keyword gate, or unrelated jobs are all that survive.
    if not (brief.focus or "").strip():
        titles = list(brief.fulltime_queries)[:3] or list(brief.student_queries)[:3]
        overlay.experience.focus = ", ".join(titles) or (brief.degree or "").strip()
    keywords = search_keywords(
        list(overlay.search.fulltime_queries) + list(overlay.search.student_queries),
        overlay.experience.degree,
        skills,
    )
    if keywords:
        overlay.filters.require_keyword_any = keywords
    if not (brief.name or "").strip():
        stem = Path(filename).stem.replace("_", " ").replace("-", " ").strip()
        overlay.identity.name = stem or overlay.identity.name
    card = ProfileCard(
        name=overlay.identity.name,
        home_city=overlay.identity.home_city,
        degree=overlay.experience.degree or "",
        languages={
            "german": overlay.languages.german,
            "english": overlay.languages.english,
        },
        tracks={
            "student": overlay.tracks.student_enabled,
            "fulltime": overlay.tracks.fulltime_enabled,
        },
        queries=list(overlay.search.fulltime_queries) + list(overlay.search.student_queries),
        skills=skills,
    )
    return overlay, card


def add_from_cv(
    cv_text: str,
    filename: str = "cv.pdf",
    pdf_bytes: bytes | None = None,
    *,
    brief_extractor: Callable[[str, list[str]], SearchBrief] | None = None,
    skill_extractor: Callable[[str], list[str]] | None = None,
    defaults: Profile | None = None,
) -> PersonMeta:
    overlay, card = derive_overlay(
        cv_text,
        filename,
        brief_extractor=brief_extractor,
        skill_extractor=skill_extractor,
        defaults=defaults,
    )
    roster = load_roster()
    taken = {p.id for p in roster.people}
    person_id = _unique_id(overlay.identity.name, taken)
    directory = person_directory(person_id)
    directory.mkdir(parents=True, exist_ok=True)
    meta = PersonMeta(
        id=person_id,
        name=overlay.identity.name,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    (directory / "meta.json").write_text(meta.model_dump_json(indent=2), encoding="utf-8")
    (directory / "cv.txt").write_text(cv_text, encoding="utf-8")
    if pdf_bytes:
        (directory / "cv.pdf").write_bytes(pdf_bytes)
    save_profile(overlay, directory / "overlay.toml")
    (directory / "card.json").write_text(card.model_dump_json(indent=2), encoding="utf-8")
    _ensure_chat_layout(directory, overlay)
    roster.people.append(meta)
    roster.active = person_id
    save_roster(roster)
    return meta


def _load_messages(path: Path) -> list[Any]:
    if not path.exists():
        return []
    try:
        from langchain_core.load import load

        raw = json.loads(path.read_text(encoding="utf-8"))
        return [load(item) for item in raw]
    except Exception:  # noqa: BLE001
        return []


def _dump_messages(messages: list[Any], path: Path) -> None:
    try:
        from langchain_core.load import dumpd

        path.write_text(
            json.dumps([dumpd(m) for m in messages], indent=2),
            encoding="utf-8",
        )
    except Exception:  # noqa: BLE001
        path.write_text("[]", encoding="utf-8")


def _chat_root(directory: Path) -> Path:
    return directory / "chats"


def _index_path(directory: Path) -> Path:
    return _chat_root(directory) / "index.json"


def _chat_folder(directory: Path, chat_id: str) -> Path:
    return _chat_root(directory) / chat_id


def _load_index(directory: Path) -> ChatIndex:
    path = _index_path(directory)
    if not path.exists():
        return ChatIndex()
    return ChatIndex.model_validate_json(path.read_text(encoding="utf-8"))


def _save_index(directory: Path, index: ChatIndex) -> None:
    root = _chat_root(directory)
    root.mkdir(parents=True, exist_ok=True)
    _index_path(directory).write_text(index.model_dump_json(indent=2), encoding="utf-8")


def write_chat_scope(person_id: str, chat_id: str, scope: ChatScope) -> None:
    folder = _chat_folder(person_directory(person_id), chat_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "scope.json").write_text(scope.model_dump_json(indent=2), encoding="utf-8")


def _write_new_chat(directory: Path, chat_id: str, title: str, scope: ChatScope) -> ChatMeta:
    folder = _chat_folder(directory, chat_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "scope.json").write_text(scope.model_dump_json(indent=2), encoding="utf-8")
    if not (folder / "log.json").exists():
        (folder / "log.json").write_text("[]", encoding="utf-8")
    if not (folder / "messages.json").exists():
        _dump_messages([], folder / "messages.json")
    return ChatMeta(
        id=chat_id,
        title=title,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def _move_legacy_chat_files(directory: Path, folder: Path) -> None:
    for name in ("messages.json", "log.json", "last_search.json"):
        src = directory / name
        dest = folder / name
        if src.exists() and not dest.exists():
            src.replace(dest)


def _ensure_chat_layout(directory: Path, overlay: Profile) -> None:
    """Create the first chat from the person file, once."""
    if _index_path(directory).exists():
        return
    folder_id = "1"
    scope = scope_from_profile(overlay)
    meta = _write_new_chat(directory, folder_id, "Chat 1", scope)
    _move_legacy_chat_files(directory, _chat_folder(directory, folder_id))
    _save_index(directory, ChatIndex(active=folder_id, chats=[meta]))
    if overlay.filters.master_keywords:
        overlay.filters.master_keywords = []
        save_profile(overlay, directory / "overlay.toml")


def list_chats(person_id: str) -> list[ChatMeta]:
    directory = person_directory(person_id)
    if not (directory / "overlay.toml").exists():
        return []
    overlay = load_profile(directory / "overlay.toml")
    _ensure_chat_layout(directory, overlay)
    return list(_load_index(directory).chats)


def new_chat(person_id: str) -> str:
    """Start a chat from the person's home city and CV queries."""
    directory = person_directory(person_id)
    overlay = load_profile(directory / "overlay.toml")
    _ensure_chat_layout(directory, overlay)
    overlay = load_profile(directory / "overlay.toml")
    index = _load_index(directory)
    taken = {item.id for item in index.chats}
    number = 1
    while str(number) in taken:
        number += 1
    chat_id = str(number)
    meta = _write_new_chat(directory, chat_id, f"Chat {number}", fresh_scope(overlay))
    index.chats.append(meta)
    index.active = chat_id
    _save_index(directory, index)
    return chat_id


def activate_chat(person_id: str, chat_id: str) -> None:
    directory = person_directory(person_id)
    index = _load_index(directory)
    if any(item.id == chat_id for item in index.chats):
        index.active = chat_id
        _save_index(directory, index)


def _read_chat(
    directory: Path, chat_id: str
) -> tuple[ChatScope, list[dict[str, Any]], dict[str, Any] | None, list[Any]]:
    folder = _chat_folder(directory, chat_id)
    scope = ChatScope.model_validate_json((folder / "scope.json").read_text(encoding="utf-8"))
    log: list[dict[str, Any]] = []
    if (folder / "log.json").exists():
        log = json.loads((folder / "log.json").read_text(encoding="utf-8"))
    last_state = None
    if (folder / "last_search.json").exists():
        last_state = json.loads((folder / "last_search.json").read_text(encoding="utf-8"))
    messages = _load_messages(folder / "messages.json")
    return scope, log, last_state, messages


def load_person(person_id: str, chat_id: str | None = None) -> PersonRecord:
    directory = person_directory(person_id)
    meta = PersonMeta.model_validate_json((directory / "meta.json").read_text(encoding="utf-8"))
    cv_text = (
        (directory / "cv.txt").read_text(encoding="utf-8")
        if (directory / "cv.txt").exists()
        else ""
    )
    overlay = load_profile(directory / "overlay.toml")
    _ensure_chat_layout(directory, overlay)
    overlay = load_profile(directory / "overlay.toml")
    card = None
    if (directory / "card.json").exists():
        card = ProfileCard.model_validate_json(
            (directory / "card.json").read_text(encoding="utf-8")
        )
    index = _load_index(directory)
    chosen = chat_id or index.active
    if not any(item.id == chosen for item in index.chats):
        chosen = index.chats[0].id
    scope, log, last_state, messages = _read_chat(directory, chosen)
    return PersonRecord(
        meta,
        directory,
        cv_text,
        overlay,
        card,
        log,
        last_state,
        messages,
        chat_id=chosen,
        scope=scope,
        chats=index.chats,
    )


def session_from_record(record: PersonRecord) -> ChatSession:
    overlay = record.overlay
    scope = record.scope or scope_from_profile(overlay)
    return ChatSession(
        cv_text=record.cv_text,
        profile=overlay,
        skills=list(overlay.experience.skills),
        profile_card=record.card,
        last_state=record.last_state,
        last_results=list((record.last_state or {}).get("results") or []),
        messages=list(record.messages),
        db_path=record.directory / "jobs.db",
        profile_path=record.directory / "overlay.toml",
        person_id=record.meta.id,
        chat_id=record.chat_id,
        scope=scope,
        brief_base=overlay.model_copy(deep=True),
        student_enabled=scope.student_enabled,
        fulltime_enabled=scope.fulltime_enabled,
    )


def persist_session(session: ChatSession, log: list[dict[str, Any]] | None = None) -> None:
    """Write this person's overlay, card, chat log, and agent messages. Never touches cron profile.toml."""
    person_id = getattr(session, "person_id", None)
    if not person_id:
        return
    directory = person_directory(person_id)
    directory.mkdir(parents=True, exist_ok=True)
    profile = session.profile
    if profile is not None:
        save_profile(profile, directory / "overlay.toml")
        session.profile_path = directory / "overlay.toml"
        meta_path = directory / "meta.json"
        if meta_path.exists():
            meta = PersonMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
            if profile.identity.name and meta.name != profile.identity.name:
                meta.name = profile.identity.name
                meta_path.write_text(meta.model_dump_json(indent=2), encoding="utf-8")
                roster = load_roster()
                for item in roster.people:
                    if item.id == person_id:
                        item.name = meta.name
                save_roster(roster)
    if session.profile_card is not None:
        (directory / "card.json").write_text(
            session.profile_card.model_dump_json(indent=2),
            encoding="utf-8",
        )
    if session.cv_text:
        (directory / "cv.txt").write_text(session.cv_text, encoding="utf-8")
    if profile is not None:
        _ensure_chat_layout(directory, profile)
    index = _load_index(directory)
    chat_id = session.chat_id or index.active
    session.chat_id = chat_id
    folder = _chat_folder(directory, chat_id)
    folder.mkdir(parents=True, exist_ok=True)
    if session.scope is None and (folder / "scope.json").exists():
        session.scope = ChatScope.model_validate_json(
            (folder / "scope.json").read_text(encoding="utf-8")
        )
    if session.scope is not None:
        (folder / "scope.json").write_text(
            session.scope.model_dump_json(indent=2), encoding="utf-8"
        )
    if log is not None:
        (folder / "log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    if session.last_state is not None:
        (folder / "last_search.json").write_text(
            json.dumps(session.last_state, indent=2),
            encoding="utf-8",
        )
    _dump_messages(session.messages, folder / "messages.json")
    roster = load_roster()
    roster.active = person_id
    save_roster(roster)


def set_active(person_id: str) -> None:
    roster = load_roster()
    roster.active = person_id
    save_roster(roster)
