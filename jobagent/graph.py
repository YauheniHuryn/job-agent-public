"""LangGraph wrapper around the existing ingest / filter / judge pipeline.

Nodes do not choose tools. They run in a fixed order:

    profiler → retriever → judge → present
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, TypedDict, cast

from langgraph.graph import END, START, StateGraph

from . import db, pipeline
from .brief import apply_brief, bind_user_request, extract_brief, user_message_from
from .config import INTERACTIVE_DB_PATH, Profile, load_profile
from .models import ScoredJob, Track


class SearchState(TypedDict, total=False):
    cv_text: str
    messages: list[str]
    brief: dict[str, Any]
    overlay: dict[str, Any]
    errors: list[str]
    digest_markdown: str
    results: list[dict[str, Any]]
    chance: float
    cost_usd: float
    fetched: int
    filtered: int
    kept: int
    scored: int


def serialize_scored(item: ScoredJob, weights: dict[str, float] | None = None) -> dict[str, Any]:
    from .score import explain_scored

    job = item.job
    rubric = item.rubric
    visa = item.visa
    weight_map = weights if weights is not None else {}
    explained = explain_scored(item, weight_map) if weight_map or rubric else {}
    return {
        "job_id": job.job_id,
        "title": job.title,
        "company": job.company,
        "location": job.location,
        "url": job.url,
        "track": item.track.value,
        "score": item.score,
        "fit_raw": item.fit_raw,
        "reason": rubric.reason if rubric else "",
        "skills": rubric.skills if rubric else None,
        "seniority": rubric.seniority if rubric else None,
        "domain": rubric.domain if rubric else None,
        "language": rubric.language if rubric else None,
        "location_score": rubric.location if rubric else None,
        "degree": rubric.degree if rubric else None,
        "visa_state": visa.state if visa else "",
        "visa_reason": visa.reason if visa else "",
        "visa_multiplier": visa.multiplier if visa else 1.0,
        "visa_cap": visa.cap if visa else None,
        "master_keyword": item.master_keyword,
        "factors": explained.get("factors") or [],
        "weighted_fit": explained.get("weighted_fit"),
        "master_bump": explained.get("master_bump") or 0.0,
        "blockers": explained.get("blockers") or [],
        "blocker_cap_applied": bool(explained.get("blocker_cap_applied")),
    }


def build_graph(
    profile: Profile | None = None,
    db_path: Path | None = None,
    dry_run: bool = False,
):
    """Compile the search graph. `profile` is the overlay base."""
    base = profile or load_profile()
    path = db_path or INTERACTIVE_DB_PATH

    def profiler(state: SearchState) -> dict[str, Any]:
        messages = state.get("messages") or []
        brief = bind_user_request(
            extract_brief(state.get("cv_text") or "", messages),
            user_message_from(messages),
        )
        overlay = apply_brief(base, brief)
        return {
            "brief": brief.model_dump(),
            "overlay": overlay.model_dump(mode="json"),
        }

    def retriever(state: SearchState) -> dict[str, Any]:
        overlay = Profile.model_validate(state["overlay"])
        result = pipeline.RunResult()
        os.environ["JOBAGENT_CV_TEXT"] = state.get("cv_text") or ""
        with db.connect(path) as conn:
            pipeline.ingest(conn, overlay, result)
            pending = [(job, Track(track)) for job, track in db.unscored_jobs(conn)]
            pipeline.filter_stage(conn, overlay, pending, result)
        return {
            "fetched": result.fetched,
            "filtered": result.filtered,
            "kept": result.kept,
            "errors": result.errors,
        }

    def judge(state: SearchState) -> dict[str, Any]:
        overlay = Profile.model_validate(state["overlay"])
        result = pipeline.RunResult()
        os.environ["JOBAGENT_CV_TEXT"] = state.get("cv_text") or ""
        with db.connect(path) as conn:
            run_id = db.start_run(conn)
            pending = [(job, Track(track)) for job, track in db.unscored_jobs(conn)]
            brief = state.get("brief") or {}
            asked = str(brief.get("request") or "") if isinstance(brief, dict) else ""
            scored = pipeline.score_stage(
                conn, overlay, pending, result, run_id, dry_run=dry_run, asked=asked
            )
            db.finish_run(
                conn,
                run_id,
                status="ok" if not result.errors else "partial",
                n_fetched=state.get("fetched") or 0,
                n_new=0,
                n_scored=result.scored,
                cost_estimate=result.cost_usd,
            )
        from . import llm as llm_mod

        weights = overlay.weights.as_dict()
        return {
            "scored": result.scored,
            "errors": list(state.get("errors") or []) + result.errors,
            "cost_usd": llm_mod.USAGE.cost_usd,
            "results": [serialize_scored(item, weights) for item in scored],
        }

    def present(state: SearchState) -> dict[str, Any]:
        rows = list(state.get("results") or [])
        rows.sort(key=lambda r: r.get("score") or 0, reverse=True)
        lines = ["# Matching jobs", ""]
        if not rows:
            lines.append("No postings passed filters and scoring.")
        for index, row in enumerate(rows, 1):
            lines.append(
                f"{index}. [{row.get('score', 0):.0f}] {row.get('title')} — "
                f"{row.get('company') or '?'} ({row.get('location') or 'n/a'})"
            )
            if row.get("reason"):
                lines.append(f"   {row['reason']}")
            if row.get("url"):
                lines.append(f"   {row['url']}")
            lines.append("")
        return {"digest_markdown": "\n".join(lines), "results": rows}

    graph = StateGraph(SearchState)
    graph.add_node("profiler", profiler)
    graph.add_node("retriever", retriever)
    graph.add_node("judge", judge)
    graph.add_node("present", present)
    graph.add_edge(START, "profiler")
    graph.add_edge("profiler", "retriever")
    graph.add_edge("retriever", "judge")
    graph.add_edge("judge", "present")
    graph.add_edge("present", END)
    return graph.compile()


def run_interactive(
    cv_text: str,
    messages: list[str],
    profile: Profile | None = None,
    db_path: Path | None = None,
    dry_run: bool = False,
) -> SearchState:
    app = build_graph(profile=profile, db_path=db_path, dry_run=dry_run)
    return cast(
        SearchState,
        app.invoke({"cv_text": cv_text, "messages": messages, "errors": []}),
    )
