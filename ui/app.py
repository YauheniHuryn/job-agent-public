"""Local chat UI: a roster of CV-based people, each with their own memory."""

from __future__ import annotations

import importlib
import inspect
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st


def _fresh_chat():
    """Streamlit keeps imported packages in memory; reload locals if this process predates them."""
    import jobagent.config as config_mod

    reloaded_config = False
    if (
        not hasattr(config_mod, "PEOPLE_DIR")
        or not hasattr(config_mod, "save_profile")
        or not hasattr(config_mod, "WEIGHT_NAMES")
        or not hasattr(config_mod, "weights_from_points")
        or "degree_fields" not in config_mod.Experience.model_fields
    ):
        config_mod = importlib.reload(config_mod)
        reloaded_config = True

    import jobagent.brief as brief_mod
    import jobagent.db as db_mod
    import jobagent.embed as embed_mod
    import jobagent.filters as filters_mod
    import jobagent.llm as llm_mod
    import jobagent.models as models_mod
    import jobagent.pipeline as pipeline_mod
    import jobagent.score as score_mod
    import jobagent.visa as visa_mod

    # An old ScoredJob ignores master_keyword. Reloading models without visa
    # makes visa return a VisaVerdict the new ScoredJob will not accept.
    model_stale = "master_keyword" not in models_mod.ScoredJob.model_fields
    visa_stale = visa_mod.VisaVerdict is not models_mod.VisaVerdict
    if model_stale or visa_stale:
        if model_stale:
            importlib.reload(models_mod)
        importlib.reload(visa_mod)
        importlib.reload(db_mod)
        importlib.reload(score_mod)
    elif not hasattr(score_mod, "finish_score"):
        importlib.reload(score_mod)
    import jobagent.match as match_mod

    if model_stale or visa_stale:
        importlib.reload(match_mod)
    import jobagent.chat as chat_mod
    import jobagent.graph as graph_mod

    def _accepts(func: Any, name: str) -> bool:
        try:
            return name in inspect.signature(func).parameters
        except (TypeError, ValueError):
            return False

    stale = (
        reloaded_config
        or model_stale
        or visa_stale
        or not hasattr(chat_mod, "format_query_cost")
        or not hasattr(chat_mod, "matching_explanation")
        or not hasattr(chat_mod, "apply_scope")
        or not hasattr(chat_mod, "working_profile")
        or not hasattr(chat_mod, "recompute_result_rows")
        or not hasattr(chat_mod, "regrade_recent_scores")
        or not hasattr(chat_mod, "build_search_requirements")
        or not hasattr(chat_mod, "tool_help")
        or not hasattr(chat_mod, "run_named_tool")
        or not hasattr(brief_mod, "format_search_brief")
        or not hasattr(filters_mod, "location_ok")
        or not hasattr(graph_mod, "serialize_scored")
        or not _accepts(pipeline_mod.score_stage, "asked")
        or not _accepts(score_mod.score_job, "asked")
        or not hasattr(match_mod, "match_posting")
        or not hasattr(match_mod, "JobProfile")
        or not hasattr(match_mod, "degree_gloss")
        or not hasattr(match_mod, "fields_align")
        or not hasattr(match_mod, "parse_field_list")
        or not hasattr(match_mod, "drop_covered_examples")
        or not hasattr(embed_mod, "select_jobs")
    )
    if stale:
        importlib.reload(models_mod)
        importlib.reload(visa_mod)
        importlib.reload(db_mod)
        importlib.reload(llm_mod)
        importlib.reload(embed_mod)
        importlib.reload(brief_mod)
        importlib.reload(filters_mod)
        importlib.reload(score_mod)
        importlib.reload(pipeline_mod)
        importlib.reload(match_mod)
        importlib.reload(graph_mod)
        chat_mod = importlib.reload(chat_mod)

    import jobagent.people as people_mod

    if stale or not hasattr(people_mod, "add_from_cv") or not hasattr(people_mod, "new_chat"):
        importlib.reload(people_mod)
    return chat_mod


chat_mod = _fresh_chat()
from jobagent import people as people_mod
from jobagent.chat import ChatSession
from jobagent.config import load_secrets
from jobagent.cv import extract_pdf_text

st.set_page_config(page_title="job-agent", layout="wide")
st.title("German job search")
st.caption(
    "Add people by CV. Each person keeps their own profile, chat, and search. "
    "The daily digest still uses profile.toml. This does not apply for you."
)

secrets = load_secrets()
if not secrets.has_openai:
    st.error("Set OPENAI_API_KEY in `.env` (copy `.env.example`) and restart.")
    st.stop()

if "chat" not in st.session_state:
    st.session_state.chat = ChatSession()
if "log" not in st.session_state:
    st.session_state.log = []
if "active_id" not in st.session_state:
    st.session_state.active_id = None

roster = people_mod.load_roster()
if st.session_state.active_id is None and roster.active and roster.people:
    record = people_mod.load_person(roster.active)
    st.session_state.chat = people_mod.session_from_record(record)
    st.session_state.log = record.log
    st.session_state.active_id = record.meta.id

session: ChatSession = st.session_state.chat


def _save_active() -> None:
    if st.session_state.active_id and getattr(session, "person_id", None):
        people_mod.persist_session(session, st.session_state.log)


def _open_record(record: Any) -> None:
    st.session_state.chat = people_mod.session_from_record(record)
    st.session_state.log = record.log
    st.session_state.active_id = record.meta.id
    st.session_state.pop("student", None)
    st.session_state.pop("fulltime", None)
    st.session_state.pop("track_person", None)
    st.session_state.pop("weight_person", None)
    st.session_state.pop("master_keywords_text", None)
    st.session_state.pop("match_result", None)


def _switch_to(person_id: str) -> None:
    _save_active()
    record = people_mod.load_person(person_id)
    _open_record(record)
    people_mod.set_active(person_id)


def _switch_chat(chat_id: str) -> None:
    _save_active()
    record = people_mod.load_person(st.session_state.active_id, chat_id)
    people_mod.activate_chat(st.session_state.active_id, chat_id)
    _open_record(record)


def _refresh_open_scores() -> None:
    """Reapply weights and master keywords to the job cards already shown."""
    if session.last_state and isinstance(session.last_state.get("results"), list):
        session.last_state["results"] = chat_mod.recompute_result_rows(
            session, session.last_state["results"]
        )
        session.last_results = list(session.last_state["results"])
    for entry in st.session_state.get("log") or []:
        if entry.get("role") != "assistant" or entry.get("tool") not in (
            "search_jobs",
            "list_scored",
        ):
            continue
        payload = entry.get("payload")
        if isinstance(payload, dict) and isinstance(payload.get("results"), list):
            payload["results"] = chat_mod.recompute_result_rows(session, payload["results"])
    if getattr(session, "person_id", None):
        people_mod.persist_session(session, st.session_state.log)


VIEW_OPTIONS = ("chat-agent", "cv-job matcher")
VIEW_LABELS = {"chat-agent": "Chat Agent", "cv-job matcher": "CV Job Matcher"}

if st.session_state.get("view") not in VIEW_OPTIONS:
    st.session_state.view = "chat-agent"

with st.sidebar:
    st.header("View")
    view = st.radio(
        "View",
        VIEW_OPTIONS,
        key="view",
        format_func=lambda key: VIEW_LABELS.get(key, key),
        label_visibility="collapsed",
    )
    is_chat = view == "chat-agent"

    st.header("People")
    names = {p.id: p.name for p in roster.people}
    ids = [p.id for p in roster.people]
    if ids:
        current = st.session_state.active_id if st.session_state.active_id in ids else ids[0]
        choice = st.selectbox(
            "Person",
            ids,
            index=ids.index(current),
            format_func=lambda i: names.get(i, i),
        )
        if choice != st.session_state.active_id:
            _switch_to(choice)
            st.rerun()
    else:
        st.caption("No people yet.")

    if is_chat and st.session_state.active_id and session.profile is not None:
        chat_rows = people_mod.list_chats(st.session_state.active_id)
        chat_ids = [item.id for item in chat_rows]
        chat_names = {item.id: item.title for item in chat_rows}
        if chat_ids:
            current_chat = session.chat_id if session.chat_id in chat_ids else chat_ids[0]
            picked = st.selectbox(
                "Chat",
                chat_ids,
                index=chat_ids.index(current_chat),
                format_func=lambda i: chat_names.get(i, i),
            )
            if picked != session.chat_id:
                _switch_chat(picked)
                st.rerun()
        if st.button("New chat"):
            _save_active()
            created = people_mod.new_chat(st.session_state.active_id)
            _switch_chat(created)
            st.rerun()

    uploaded = st.file_uploader("Add person (CV PDF)", type=["pdf"])

    chat_key = f"{st.session_state.active_id}:{getattr(session, 'chat_id', '')}"
    if st.session_state.get("track_person") != chat_key:
        st.session_state.student = bool(
            session.student_enabled
            if session.student_enabled is not None
            else (session.profile.tracks.student_enabled if session.profile else True)
        )
        st.session_state.fulltime = bool(
            session.fulltime_enabled
            if session.fulltime_enabled is not None
            else (session.profile.tracks.fulltime_enabled if session.profile else True)
        )
        st.session_state.track_person = chat_key

    student = bool(st.session_state.get("student", True))
    fulltime = bool(st.session_state.get("fulltime", True))
    dry_run = bool(st.session_state.get("dry_run", False))

    if is_chat:
        st.header("Search")
        student = st.checkbox("Student / Werkstudent / Praktikum", key="student")
        fulltime = st.checkbox("Full-time", key="fulltime")
        dry_run = st.checkbox("Fast preview (skip rubric LLM)", key="dry_run")

    if session.profile:
        from jobagent.config import WEIGHT_NAMES, weights_from_points
        from jobagent.match import parse_field_list

        if st.session_state.get("weight_person") != chat_key:
            for name in WEIGHT_NAMES:
                st.session_state[f"w_{name}"] = int(
                    round(getattr(session.profile.weights, name) * 100)
                )
            keywords = session.scope.master_keywords if session.scope is not None else []
            st.session_state["master_keywords_text"] = "\n".join(keywords)
            st.session_state["degree_text"] = session.profile.experience.degree or ""
            st.session_state["degree_fields_text"] = "\n".join(
                session.profile.experience.degree_fields
            )
            st.session_state["weight_person"] = chat_key

        st.header("Scoring")
        if is_chat:
            st.text_input("Degree", key="degree_text")
        st.text_area(
            "Degree fields",
            key="degree_fields_text",
            height=80,
            help="One field per line or comma-separated. Matching uses both Degree and these fields.",
        )
        if is_chat:
            st.caption("Weights, out of 100")
            for name in WEIGHT_NAMES:
                st.number_input(
                    name.capitalize(), min_value=0, max_value=100, step=1, key=f"w_{name}"
                )
            total = sum(int(st.session_state.get(f"w_{name}") or 0) for name in WEIGHT_NAMES)
            st.caption(f"Total: {total}" + ("" if total == 100 else " — must be 100"))
        else:
            total = 100
        st.text_area(
            "Master keywords",
            key="master_keywords_text",
            height=120,
            help="One word or phrase per line. A posting that contains one of them scores 10 points higher, once.",
        )
        save_disabled = is_chat and total != 100
        if st.button("Save scoring", disabled=save_disabled):
            try:
                saved = session.profile.model_copy(deep=True)
                if is_chat:
                    saved.weights = weights_from_points(
                        {name: int(st.session_state[f"w_{name}"]) for name in WEIGHT_NAMES}
                    )
                    saved.experience.degree = str(st.session_state.get("degree_text") or "").strip()
                saved.filters.master_keywords = []
                saved.experience.degree_fields = parse_field_list(
                    st.session_state.get("degree_fields_text", "")
                )
                session.profile = saved
                session.brief_base = saved.model_copy(deep=True)
                session.overlay = None
                scope = chat_mod.ensure_scope(session)
                scope.master_keywords = [
                    line.strip()
                    for line in st.session_state.get("master_keywords_text", "").splitlines()
                    if line.strip()
                ]
                people_mod.persist_session(session, st.session_state.log)
                _refresh_open_scores()
                st.success("Saved.")
            except ValueError as exc:
                st.error(str(exc))
        if is_chat and st.button("Regrade last 3 days"):
            outcome = chat_mod.regrade_recent_scores(session, days=3)
            if outcome.get("error"):
                st.error(str(outcome["error"]))
            else:
                _refresh_open_scores()
                st.success(
                    f"Regraded {outcome.get('regraded', 0)} of "
                    f"{outcome.get('considered', 0)} recent jobs "
                    f"(${float(outcome.get('cost_usd') or 0):.4f})"
                    + (
                        f"; {outcome['skipped_failed']} failed"
                        if outcome.get("skipped_failed")
                        else ""
                    )
                )
    elif is_chat:
        st.caption("Upload a CV to set scoring.")

session.student_enabled = student
session.fulltime_enabled = fulltime
session.dry_run = dry_run
if session.scope is not None and session.person_id:
    tracks_changed = session.scope.student_enabled != bool(
        student
    ) or session.scope.fulltime_enabled != bool(fulltime)
    session.scope.student_enabled = bool(student)
    session.scope.fulltime_enabled = bool(fulltime)
    if tracks_changed:
        people_mod.persist_session(session, st.session_state.log)

if uploaded is not None:
    key = (uploaded.name, uploaded.size)
    if st.session_state.get("cv_upload_key") != key:
        tmp = ROOT / "data" / "interactive"
        tmp.mkdir(parents=True, exist_ok=True)
        pdf_path = tmp / uploaded.name
        pdf_path.write_bytes(uploaded.getvalue())
        cv_text = extract_pdf_text(pdf_path)
        _save_active()
        meta = people_mod.add_from_cv(
            cv_text,
            uploaded.name,
            uploaded.getvalue(),
        )
        st.session_state.cv_upload_key = key
        _switch_to(meta.id)
        st.rerun()

if not session.cv_text:
    st.info("Add a person by uploading a CV PDF in the sidebar. Previous people stay in the list.")


def _cost_line(turn: Any) -> str:
    formatter = getattr(chat_mod, "format_query_cost", None)
    if callable(formatter):
        return formatter(turn)
    cost = float(getattr(turn, "cost_usd", 0) or 0)
    prompt = int(getattr(turn, "prompt_tokens", 0) or 0)
    completion = int(getattr(turn, "completion_tokens", 0) or 0)

    def tokens(count: int) -> str:
        if count >= 1000:
            return f"{count / 1000:.1f}k".replace(".0k", "k")
        return str(count)

    return f"This query: ${cost:.3f} · {tokens(prompt)} in / {tokens(completion)} out"


def _render_profile(card: dict[str, Any]) -> None:
    """Same card for every person: identity on the left, search terms on the right."""
    person, search = st.columns(2)
    langs = card.get("languages") or {}
    lang_line = ", ".join(f"{k} {v}" for k, v in langs.items()) if langs else "—"
    tracks = card.get("tracks") or {}
    track_line = ", ".join(name for name, on in tracks.items() if on) or "—"
    queries = card.get("queries") or []
    skills = card.get("skills") or []
    with person:
        st.markdown("**Person**")
        st.markdown(
            "\n\n".join(
                [
                    f"**Name:** {card.get('name') or '—'}",
                    f"**Home city:** {card.get('home_city') or '—'}",
                    f"**Degree:** {card.get('degree') or '—'}",
                    f"**Languages:** {lang_line}",
                ]
            )
        )
    with search:
        st.markdown("**Search**")
        st.markdown(
            "\n\n".join(
                [
                    f"**Tracks:** {track_line}",
                    "**Search cities:** " + (", ".join(card.get("search_cities") or []) or "—"),
                    "**Queries:** " + (", ".join(queries) if queries else "—"),
                ]
            )
        )
    st.markdown("**Skills:** " + (", ".join(skills) if skills else "—"))
    with st.expander("Profile data"):
        st.json(card)


def _render_search_requirements(card: dict[str, Any]) -> None:
    tracks = card.get("tracks") or {}
    track_line = ", ".join(name for name, on in tracks.items() if on) or "—"
    weights = card.get("weights") or {}
    weight_line = (
        ", ".join(f"{name} {int(round(float(value) * 100))}" for name, value in weights.items())
        if weights
        else "—"
    )
    st.markdown("**Search requirements**")
    st.markdown(
        "\n\n".join(
            [
                f"**Tracks:** {track_line}",
                "**Locations:** " + (", ".join(card.get("locations") or []) or "—"),
                f"**Remote:** {'yes' if card.get('include_remote') else 'no'}",
                f"**Germany-wide:** {'yes' if card.get('include_germany_wide') else 'no'}",
                "**Full-time queries:** " + (", ".join(card.get("fulltime_queries") or []) or "—"),
                "**Student queries:** " + (", ".join(card.get("student_queries") or []) or "—"),
                f"**Degree:** {card.get('degree') or '—'}",
                "**Degree fields:** " + (", ".join(card.get("degree_fields") or []) or "—"),
                f"**Weights:** {weight_line}",
                "**Master keywords:** " + (", ".join(card.get("master_keywords") or []) or "—"),
            ]
        )
    )
    if card.get("note"):
        st.caption(card["note"])
    with st.expander("Requirements data"):
        st.json(card)


_HEADER_REASON_CHARS = 90


def _header_reason(reason: str) -> str:
    text = " ".join(str(reason or "").split())
    if len(text) <= _HEADER_REASON_CHARS:
        return text
    cut = text[: _HEADER_REASON_CHARS - 1].rsplit(" ", 1)[0].rstrip(" ,;.")
    return f"{cut}…"


def _job_header(row: dict[str, Any]) -> str:
    title = str(row.get("title") or "Untitled")
    score = row.get("score")
    head = f"{float(score):.0f} · {title}" if score is not None else title
    reason = _header_reason(str(row.get("reason") or ""))
    if not reason:
        return head
    return f"{head} — {reason}"


def _visa_changes_score(row: dict[str, Any]) -> bool:
    cap = row.get("visa_cap")
    if cap is not None:
        return True
    mult = row.get("visa_multiplier")
    return mult is not None and float(mult) != 1.0


def _visa_line(row: dict[str, Any]) -> str:
    visa = str(row.get("visa_state") or "")
    if not visa or visa == "not_applicable":
        return ""
    bits = [f"Visa: {visa}"]
    mult = row.get("visa_multiplier")
    if mult is not None and float(mult) != 1.0:
        bits.append(f"×{float(mult):.2f}")
    if row.get("visa_cap") is not None:
        bits.append(f"cap {row['visa_cap']}")
    reason = str(row.get("visa_reason") or "").strip()
    if reason:
        bits.append(reason)
    return " · ".join(bits)


def _render_gate_flags(row: dict[str, Any]) -> None:
    """Blocker and visa as a normal line, or a warning when they change the score."""
    blockers = row.get("blockers") or []
    if row.get("blocker_cap_applied") and blockers:
        st.warning("Blockers: " + ", ".join(str(item) for item in blockers))
    line = _visa_line(row)
    if not line:
        return
    if _visa_changes_score(row):
        st.warning(line)
    else:
        st.write(line)


def _render_score_breakdown(row: dict[str, Any]) -> None:
    """Score, factor bars, and the fit / bump / visa trail. No band label."""
    if row.get("score") is not None:
        st.metric("Match", f"{float(row['score']):.0f}")
    for factor in row.get("factors") or []:
        if not isinstance(factor, dict):
            continue
        name = str(factor.get("name") or "?")
        grade = factor.get("grade")
        weight = float(factor.get("weight") or 0)
        points = float(factor.get("points") or 0)
        filled = 0.0 if grade is None else max(0.0, min(float(grade) / 10.0, 1.0))
        grade_label = "?" if grade is None else str(grade)
        st.progress(
            filled,
            text=f"{name} · {grade_label}/10 · weight {weight:.0%} · {points:.1f} pts",
        )
    trail: list[str] = []
    weighted = row.get("weighted_fit")
    if weighted is not None:
        trail.append(f"Weighted fit {float(weighted):.1f}")
    bump = float(row.get("master_bump") or 0)
    master = str(row.get("master_keyword") or "")
    if bump and master:
        trail.append(f"Master keyword +{bump:.0f}: {master}")
    elif bump:
        trail.append(f"Master keyword +{bump:.0f}")
    blockers = row.get("blockers") or []
    if row.get("blocker_cap_applied") and blockers:
        trail.append("Blocker cap: " + ", ".join(str(item) for item in blockers))
    if _visa_changes_score(row):
        line = _visa_line(row)
        if line:
            trail.append(line)
    if trail:
        st.caption(" · ".join(trail))
    reason = str(row.get("reason") or "").strip()
    if reason:
        st.write(reason)


def _render_jobs(state: dict[str, Any] | None) -> None:
    if not state:
        st.write("No matching postings in this run.")
        return
    brief = state.get("brief")
    if isinstance(brief, dict) and (brief.get("request") or brief.get("topics")):
        import jobagent.brief as brief_mod

        st.info(brief_mod.format_search_brief(brief))
    if any(key in state for key in ("fetched", "scored", "cost_usd")):
        cols = st.columns(4)
        cols[0].metric("Fetched", state.get("fetched") or 0)
        cols[1].metric("Kept", state.get("kept") or 0)
        cols[2].metric("Scored", state.get("scored") or 0)
        cols[3].metric("Cost (est.)", f"${state.get('cost_usd') or 0:.3f}")
    if state.get("status_line"):
        st.caption(state["status_line"])
    elif state.get("limit") is not None:
        st.caption(f"Showing up to {state.get('limit')} cards")
    if state.get("note"):
        st.caption(state["note"])
    for err in state.get("errors") or []:
        st.warning(err)
    rows = state.get("results") or []
    if not rows:
        st.write("No matching postings in this run.")
        return
    for row in rows:
        with st.expander(_job_header(row), expanded=False):
            st.write(
                f"{row.get('company') or 'unknown'} · {row.get('location') or 'n/a'} · "
                f"{row.get('track') or ''}"
            )
            if row.get("reason"):
                st.write(row["reason"])
            if row.get("master_keyword"):
                st.caption(f"Master keyword: {row['master_keyword']}")
            _render_gate_flags(row)
            if row.get("url"):
                st.link_button("Open posting", row["url"])
    digest = state.get("digest_markdown") or ""
    if digest:
        with st.expander("Markdown digest"):
            st.markdown(digest)


def _render_explain(payload: dict[str, Any] | None) -> None:
    if not payload:
        return
    brief = payload.get("search_brief")
    if isinstance(brief, str) and brief.strip():
        st.info(brief)
    note = payload.get("note")
    if isinstance(note, str) and note.strip() and not payload.get("jobs"):
        st.write(note)
    jobs = payload.get("jobs")
    if isinstance(jobs, list) and jobs:
        for job in jobs:
            if not isinstance(job, dict):
                continue
            title = job.get("title") or "untitled"
            company = job.get("company") or ""
            header = f"**{title}**"
            if company:
                header += f" — {company}"
            st.markdown(header)
            _render_score_breakdown(job)
            st.divider()
        return
    # audit_filters / set_scope / legacy explain payloads
    st.json(payload)


def _render_assistant(entry: dict[str, Any]) -> None:
    tool = entry.get("tool")
    payload = entry.get("payload")
    # The cards are the job list. The model's own titles and scores are a second list.
    if entry.get("content") and not (tool in ("search_jobs", "list_scored") and payload):
        st.markdown(entry["content"])
    if tool in ("show_profile", "edit_profile") and payload:
        _render_profile(payload)
    elif tool == "show_search_requirements" and payload:
        _render_search_requirements(payload if isinstance(payload, dict) else {})
    elif tool in ("search_jobs", "list_scored"):
        _render_jobs(payload if isinstance(payload, dict) else None)
    elif tool == "how_matching" and payload:
        st.markdown(payload.get("text") or "")
    elif tool in ("explain_results", "audit_filters", "set_scope") and payload:
        _render_explain(payload)
    cost_line = entry.get("cost_line")
    if cost_line:
        st.caption(cost_line)


def _render_match(result: dict[str, Any]) -> None:
    if result.get("note"):
        st.info(result["note"])
    if result.get("error") and not result.get("job"):
        st.warning(result["error"])
        return
    if result.get("error"):
        st.warning(result["error"])
    _render_score_breakdown(result)
    job = result.get("job") or {}
    if job:
        st.markdown(f"**{job.get('title') or 'Job'}**")
        bits = [job.get("company") or "", job.get("employment") or ""]
        if job.get("locations"):
            bits.append(", ".join(job["locations"]))
        st.write(" · ".join(bit for bit in bits if bit))
        if job.get("degree"):
            st.write(f"Degree: {job['degree']}")
        if job.get("languages"):
            st.write("Languages: " + ", ".join(job["languages"]))
        if job.get("skills"):
            st.write("Skills: " + ", ".join(job["skills"]))
    met, missing = st.columns(2)
    met_items = result.get("met") or []
    missing_items = result.get("missing") or []
    with met:
        st.markdown("**Met**")
        for item in met_items:
            st.write(item)
        if not met_items:
            st.write("—")
    with missing:
        st.markdown("**Missing**")
        for item in missing_items:
            st.write(item)
        if not missing_items:
            st.write("—")


def _render_matcher() -> None:
    import jobagent.match as match_mod
    from jobagent.models import Track

    st.text_input("Job link", key="match_url")
    st.text_area("Job description", key="match_text", height=220)
    if st.button("Match", disabled=not session.cv_text):
        url = str(st.session_state.get("match_url") or "")
        pasted = str(st.session_state.get("match_text") or "")
        text, note = match_mod.resolve_posting(url, pasted)
        if not text:
            st.session_state.match_result = {"error": note or "Paste a job description or a link."}
        elif session.profile is None:
            st.session_state.match_result = {"error": "Upload a CV first."}
        else:
            track = (
                Track.STUDENT
                if session.student_enabled and not session.fulltime_enabled
                else Track.FULLTIME
            )
            with st.spinner("Matching…"):
                result = match_mod.match_posting(
                    chat_mod.ensure_overlay(session),
                    session.cv_text,
                    text,
                    track,
                    url=url.strip(),
                )
            if note:
                result["note"] = note
            st.session_state.match_result = result
    result = st.session_state.get("match_result")
    if isinstance(result, dict):
        _render_match(result)


st.header(VIEW_LABELS.get(view, view))
if view == "chat-agent":
    for entry in st.session_state.log:
        with st.chat_message(entry["role"]):
            if entry["role"] == "assistant":
                _render_assistant(entry)
            else:
                st.markdown(entry.get("content") or "")

    pending_tool = st.session_state.pop("pending_tool", None)
    if pending_tool:
        st.session_state.log.append({"role": "user", "content": pending_tool})
        with st.chat_message("user"):
            st.markdown(pending_tool)
        with st.chat_message("assistant"):
            with st.spinner("Working…"):
                turn = chat_mod.run_named_tool(session, pending_tool)
            reply = {
                "role": "assistant",
                "content": turn.text,
                "tool": turn.tool_name,
                "payload": turn.payload,
                "cost_line": _cost_line(turn),
            }
            st.session_state.log.append(reply)
            people_mod.persist_session(session, st.session_state.log)
            _render_assistant(reply)

    st.markdown(
        """
        <style>
        [data-testid="stChatInput"] > div { padding-left: 3rem; }
        .st-key-tool_picker {
            position: fixed;
            z-index: 1000002;
            width: 2rem !important;
            height: 2rem !important;
            min-height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
            overflow: visible !important;
            background: transparent !important;
            border: none !important;
        }
        .st-key-tool_picker > [data-testid="stVerticalBlock"] {
            gap: 0 !important;
            overflow: visible !important;
        }
        .st-key-tool_picker::before {
            content: "";
            position: absolute;
            inset: 0;
            border-radius: var(--tool-radius, 0.5rem);
            background: var(--tool-bg, rgba(128, 128, 128, 0.18));
            border: var(--tool-border, 1px solid rgba(128, 128, 128, 0.35));
            box-sizing: border-box;
            pointer-events: none;
        }
        .st-key-tool_picker::after {
            content: "";
            position: absolute;
            left: 50%;
            top: 50%;
            width: 1rem;
            height: 1rem;
            transform: translate(-50%, -50%);
            background: var(--tool-fg, currentColor);
            pointer-events: none;
            -webkit-mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Cpath fill='black' d='M3.7 6.2a.75.75 0 0 1 1.06 0L8 9.44l3.24-3.24a.75.75 0 1 1 1.06 1.06l-3.77 3.77a.75.75 0 0 1-1.06 0L3.7 7.26a.75.75 0 0 1 0-1.06z'/%3E%3C/svg%3E") center / contain no-repeat;
            mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Cpath fill='black' d='M3.7 6.2a.75.75 0 0 1 1.06 0L8 9.44l3.24-3.24a.75.75 0 1 1 1.06 1.06l-3.77 3.77a.75.75 0 0 1-1.06 0L3.7 7.26a.75.75 0 0 1 0-1.06z'/%3E%3C/svg%3E") center / contain no-repeat;
        }
        .st-key-tool_picker:hover::after { transform: translate(-50%, -50%) rotate(180deg); }
        .st-key-tool_menu {
            display: none;
            position: absolute;
            left: 0;
            bottom: calc(100% + 6px);
            min-width: 16rem;
            padding: 0.3rem;
            border-radius: 0.65rem;
            background: var(--tool-menu-bg, #262626);
            color: var(--tool-menu-fg, inherit);
            border: 1px solid rgba(128, 128, 128, 0.35);
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.28);
        }
        .st-key-tool_menu::before {
            content: "";
            position: absolute;
            left: 0;
            right: 0;
            top: 100%;
            height: 8px;
        }
        .st-key-tool_picker:hover .st-key-tool_menu,
        .st-key-tool_picker:focus-within .st-key-tool_menu { display: block; }
        .st-key-tool_menu [data-testid="stElementContainer"] { margin: 0 !important; }
        .st-key-tool_menu [data-testid="stVerticalBlock"] { gap: 0.1rem !important; }
        .st-key-tool_menu [data-testid="stButton"] { width: 100%; }
        .st-key-tool_menu button {
            width: 100% !important;
            justify-content: flex-start !important;
            min-height: 0 !important;
            height: auto !important;
            padding: 0.32rem 0.6rem !important;
            border-radius: 0.4rem !important;
        }
        .st-key-tool_menu button p { margin: 0; text-align: left; white-space: nowrap; font-size: 0.86rem; }
        .st-key-tool_picker [data-testid="stHtml"] { display: none !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    with st.container(key="tool_picker"):
        st.html(
            """
            <script>
            (function () {
              if (window.__toolPickerLoop) return;
              window.__toolPickerLoop = true;
              const place = () => {
                const input = document.querySelector('[data-testid="stChatInput"]');
                const send = document.querySelector('[data-testid="stChatInputSubmitButton"]');
                const picker = document.querySelector('.st-key-tool_picker');
                if (!input || !send || !picker) return;
                const box = input.getBoundingClientRect();
                const sendRect = send.getBoundingClientRect();
                const inset = Math.max(6, box.right - sendRect.right);
                const set = (node, prop, value) => {
                  if (node.style.getPropertyValue(prop) !== value) {
                    node.style.setProperty(prop, value, 'important');
                  }
                };
                set(picker, 'left', (box.left + inset) + 'px');
                set(picker, 'top', sendRect.top + 'px');
                set(picker, 'width', sendRect.width + 'px');
                set(picker, 'height', sendRect.height + 'px');
                const inner = input.firstElementChild;
                if (inner) {
                  set(inner, 'padding-left', (inset + sendRect.width + 10) + 'px');
                }
                const field = getComputedStyle(inner || input);
                const sendStyle = getComputedStyle(send);
                picker.style.setProperty('--tool-bg', sendStyle.backgroundColor);
                picker.style.setProperty('--tool-fg', sendStyle.color);
                picker.style.setProperty('--tool-radius', sendStyle.borderRadius);
                picker.style.setProperty('--tool-border', sendStyle.border);
                picker.style.setProperty('--tool-menu-bg', field.backgroundColor);
                picker.style.setProperty('--tool-menu-fg', field.color);
              };
              place();
              window.addEventListener('resize', place);
              setInterval(place, 250);
            })();
            </script>
            """,
            unsafe_allow_javascript=True,
        )
        with st.container(key="tool_menu"):
            for name, purpose, _example in chat_mod.tool_help():
                if st.button(
                    name,
                    help=purpose,
                    key=f"tool_call_{name}",
                    type="tertiary",
                    disabled=not session.cv_text,
                ):
                    st.session_state.pending_tool = name
                    st.rerun()

    st.caption(
        "Find/search jobs fetches the boards. List / only Berlin uses the database. "
        "Why filtered? runs audit. Regrade is the sidebar button."
    )
    prompt = st.chat_input(
        "Ask about this person's profile or search for jobs…",
        disabled=not session.cv_text,
    )
    if prompt:
        st.session_state.log.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Working…"):
                turn = chat_mod.run_turn(session, prompt)
            reply = {
                "role": "assistant",
                "content": turn.text,
                "tool": turn.tool_name,
                "payload": turn.payload,
                "cost_line": _cost_line(turn),
            }
            st.session_state.log.append(reply)
            people_mod.persist_session(session, st.session_state.log)
            _render_assistant(reply)
else:
    _render_matcher()
