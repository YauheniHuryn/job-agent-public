"""Command line interface. Stdlib argparse only."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import date

from . import chance as chance_mod
from . import cv as cv_mod
from . import db, digest, report, score
from .config import CV_TEXT_PATH, ROOT, load_profile, load_secrets
from .models import OutcomeStatus, Track
from .notify import telegram


def _add_track_flags(parser: argparse.ArgumentParser) -> None:
    """--student / --fulltime, available on every command that shows or scores jobs."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--student",
        dest="track",
        action="store_const",
        const=Track.STUDENT.value,
        help="only Werkstudent, Praktikum and student-assistant roles",
    )
    group.add_argument(
        "--fulltime",
        dest="track",
        action="store_const",
        const=Track.FULLTIME.value,
        help="only regular full-time roles",
    )
    parser.set_defaults(track=None)


def _track(args: argparse.Namespace) -> Track | None:
    return Track(args.track) if getattr(args, "track", None) else None


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)-24s %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)


def cmd_run(args: argparse.Namespace) -> int:
    from .pipeline import run

    track = _track(args)
    result = run(
        dry_run=args.dry_run,
        send=not args.no_send,
        skip_ingest=args.skip_ingest,
        track=track,
    )
    print(
        f"\nfetched={result.fetched} new={result.new} filtered_out={result.filtered} "
        f"shortlisted={result.shortlisted} scored={result.scored}"
    )
    print(
        f"chance={result.chance}/100 rolling={result.rolling} "
        f"cost=${result.cost_usd:.4f} delivered={result.delivered}"
    )
    if result.errors:
        print("\nerrors:")
        for err in result.errors:
            print(f"  - {err}")
    if args.dry_run or args.no_send:
        print("\n--- digest ---")
        with db.connect() as conn:
            profile = load_profile()
            scored = list(result.scored_jobs) or chance_mod.today_scored(conn) or []
            if track:
                scored = [s for s in scored if s.track is track]
            calibration = chance_mod.fit_calibration(conn, profile)
            stats = digest.DigestStats(
                fetched=result.fetched,
                new=result.new,
                kept=result.kept,
                filtered=result.filtered,
                scored_today=result.scored,
                recent_days=digest.RECENT_DIGEST_DAYS,
            )
            print(
                digest.render_markdown(
                    scored, result.chance, calibration, profile, result.rolling, stats=stats
                )
            )

    # Total fetch failure gets a non-zero exit so the systemd timer retries; a
    # partial failure that still produced a usable digest counts as success.
    # An empty successful page is not a failure — only recorded source errors are.
    fetch_errors = [err for err in result.errors if not err.lower().startswith("scoring failed")]
    if fetch_errors and result.fetched == 0 and not args.skip_ingest:
        print("\nEvery source was unreachable; exiting non-zero so the timer can retry.")
        return 1
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    from .pipeline import RunResult, filter_stage, ingest

    profile = load_profile()
    result = RunResult()
    with db.connect() as conn:
        fresh = ingest(conn, profile, result)
        filter_stage(conn, profile, fresh, result)
    print(f"fetched={result.fetched} new={result.new} filtered_out={result.filtered}")
    for err in result.errors:
        print(f"  error: {err}")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    from .pipeline import run

    result = run(dry_run=args.dry_run, send=False, skip_ingest=True, track=_track(args))
    print(f"scored={result.scored} chance={result.chance}/100 cost=${result.cost_usd:.4f}")
    return 0


def cmd_rescore(args: argparse.Namespace) -> int:
    profile = load_profile()
    with db.connect() as conn:
        count = score.rescore_all(conn, profile)
    print(f"Recomputed {count} scores from stored sub-scores (no tokens spent).")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    """Show what the hard filters rejected, so false negatives stay visible."""
    track = _track(args)
    where = "WHERE filter_reason IS NOT NULL" + (" AND track = ?" if track else "")
    params = (track.value,) if track else ()
    with db.connect() as conn:
        rows = conn.execute(
            f"""SELECT filter_reason, COUNT(*) n FROM jobs {where}
                GROUP BY filter_reason ORDER BY n DESC""",
            params,
        ).fetchall()
        total_where = "WHERE track = ?" if track else ""
        total = conn.execute(f"SELECT COUNT(*) n FROM jobs {total_where}", params).fetchone()["n"]
        scope = f" ({track.value} track)" if track else ""
        print(f"{total} postings stored{scope}; rejection reasons:\n")
        for row in rows:
            print(f"  {row['n']:>5}  {row['filter_reason']}")
        if args.reason:
            print(f"\nSamples for '{args.reason}':\n")
            sample_where = "WHERE filter_reason LIKE ?" + (" AND track = ?" if track else "")
            sample_params = (f"{args.reason}%", *params, args.limit)
            samples = conn.execute(
                f"""SELECT title, company, location, url FROM jobs
                    {sample_where} LIMIT ?""",
                sample_params,
            ).fetchall()
            for row in samples:
                print(f"  - {row['title']} | {row['company']} | {row['location']}")
                if row["url"]:
                    print(f"    {row['url']}")
    return 0


def cmd_log_outcome(args: argparse.Namespace) -> int:
    try:
        status = OutcomeStatus(args.status)
    except ValueError:
        print(f"Unknown status '{args.status}'. Valid: {', '.join(s.value for s in OutcomeStatus)}")
        return 2
    with db.connect() as conn:
        # `job` is either a digest number ("3") or a full job_id ("arbeitnow:slug").
        job_id, error = db.resolve_digest_ref(
            conn, args.job, date.fromisoformat(args.day) if args.day else None
        )
        if error or not job_id:
            print(error or f"Could not resolve '{args.job}'.")
            return 2
        row = conn.execute("SELECT title, company FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if not row:
            print(f"No stored posting with job_id '{job_id}'.")
            return 2
        db.log_application(
            conn,
            job_id,
            status,
            applied_at=date.fromisoformat(args.applied_at) if args.applied_at else None,
            days_since_posted=args.days_since_posted,
            had_referral=args.referral,
            note=args.note,
        )
    label = f"{row['title']} at {row['company'] or 'unknown employer'}"
    print(f"Logged {status.value}: {label}\n  ({job_id})")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    profile = load_profile()
    with db.connect() as conn:
        data = report.build(conn, profile)
        text = report.render(data, profile)
        print(text)
        if args.send:
            telegram.send(f"<pre>{text}</pre>")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    """Top scored postings, with the job_id needed for log-outcome."""
    track = _track(args)
    with db.connect() as conn:
        rows = conn.execute(
            f"""SELECT s.job_id, s.score, s.track, s.visa_state, j.title, j.company,
                       j.location, j.url
                FROM scores s JOIN jobs j ON j.job_id = s.job_id
                {"WHERE s.track = ?" if track else ""}
                ORDER BY s.score DESC LIMIT ?""",
            (track.value, args.limit) if track else (args.limit,),
        ).fetchall()
        if not rows:
            scope = f" for the {track.value} track" if track else ""
            print(f"No scored postings{scope} yet. Run `jobagent run` first.")
            return 0
        for row in rows:
            print(f"[{row['score']:5.1f}] {row['job_id']}")
            print(f"        {row['title']} | {row['company']} | {row['location']}")
            print(f"        track: {row['track']} | visa: {row['visa_state']}")
            if row["url"]:
                print(f"        {row['url']}")
    return 0


def cmd_telegram_setup(args: argparse.Namespace) -> int:
    """Find your chat id from the bot token, and optionally write it to .env."""
    secrets = load_secrets()
    if not secrets.telegram_bot_token:
        print(
            "TELEGRAM_BOT_TOKEN is not set in .env.\n"
            "  1. Message @BotFather on Telegram and send /newbot\n"
            "  2. Put the token it gives you in .env as TELEGRAM_BOT_TOKEN=...\n"
            "  3. Send your new bot any message\n"
            "  4. Run this command again"
        )
        return 2
    if "<" in secrets.telegram_bot_token or secrets.telegram_bot_token.startswith("sk-"):
        print(f"TELEGRAM_BOT_TOKEN still looks like a placeholder: {secrets.telegram_bot_token!r}")
        return 2

    chats, error = telegram.discover_chats(secrets.telegram_bot_token)
    if error:
        print(error)
        return 2
    if not chats:
        print(
            "The token works, but this bot has received no messages yet.\n"
            "Open Telegram, send your bot any message, then run this again.\n"
            "(Telegram only reveals a chat id once that chat has written to the bot.)"
        )
        return 2

    print("Chats that have messaged this bot:\n")
    for chat_id, label in chats:
        print(f"  {chat_id}   {label}")

    if len(chats) > 1 and not args.write:
        print("\nMore than one chat found; add the one you want to .env as TELEGRAM_CHAT_ID.")
        return 0

    chat_id = chats[0][0]
    if not args.write:
        print(f"\nAdd this to .env:\n  TELEGRAM_CHAT_ID={chat_id}")
        print("Or re-run with --write to have it set for you.")
        return 0

    _write_env_value("TELEGRAM_CHAT_ID", chat_id)
    print(f"\nWrote TELEGRAM_CHAT_ID={chat_id} to .env")
    return 0


def _write_env_value(key: str, value: str) -> None:
    """Set one key in .env, replacing any existing line for it."""
    env_path = ROOT / ".env"
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    replaced = False
    for index, line in enumerate(lines):
        if line.split("=", 1)[0].strip() == key:
            lines[index] = f"{key}={value}"
            replaced = True
            break
    if not replaced:
        lines.append(f"{key}={value}")
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_doctor(args: argparse.Namespace) -> int:
    """Check configuration without calling any API."""
    ok = True
    from .config import PROFILE_PATH, ROOT

    using_example = not PROFILE_PATH.exists()
    profile = load_profile()
    secrets = load_secrets()
    if using_example:
        print("profile.toml: missing — using profile/profile.toml.example")
        print(f"  copy it: cp {ROOT / 'profile' / 'profile.toml.example'} {PROFILE_PATH}")
    else:
        print("profile.toml: loaded")
    print(
        f"  weights sum to 1.0, tracks: student={profile.tracks.student_enabled} "
        f"fulltime={profile.tracks.fulltime_enabled}"
    )
    places = ", ".join(profile.search.locations) or "(none)"
    print(
        f"  search: locations=[{places}] "
        f"remote={profile.search.include_remote} "
        f"germany_wide={profile.search.include_germany_wide}"
    )
    boards = profile.search.boards
    print(
        "  company boards: "
        f"personio={len(boards.personio)} greenhouse={len(boards.greenhouse)} "
        f"lever={len(boards.lever)}"
    )
    print(f"  needs_sponsorship={profile.visa.needs_sponsorship}")
    if profile.experience.degree:
        print(f"  degree (soft boost): {profile.experience.degree}")
    print(
        f"  Blue Card threshold in effect: {profile.applicable_blue_card_threshold():,.2f} EUR/yr"
    )
    print(
        "  cloud digest: after editing profile.toml run "
        "./scripts/sync-profile-secret.sh (git push does not update PROFILE_TOML)"
    )
    print(f"OPENAI_API_KEY: {'set' if secrets.has_openai else 'MISSING (scoring disabled)'}")
    print(f"  model={secrets.openai_model} embed={secrets.openai_embed_model}")
    if not secrets.has_openai:
        ok = False
    print(
        f"Telegram: {'configured' if secrets.has_telegram else 'not set (digest will not send; Streamlit still works)'}"
    )
    print(f"Adzuna: {'configured' if secrets.has_adzuna else 'not configured (source skipped)'}")

    pdf = cv_mod.find_cv_pdf()
    if pdf:
        print(f"CV PDF: {pdf.name}")
    elif CV_TEXT_PATH.exists():
        print(f"CV PDF: absent, using {CV_TEXT_PATH}")
    elif os.getenv("JOBAGENT_CV_TEXT", "").strip():
        print("CV PDF: absent, using JOBAGENT_CV_TEXT")
    else:
        print("CV PDF: NOT FOUND")
        ok = False
    with db.connect() as conn:
        try:
            text = cv_mod.cv_text(conn)
        except RuntimeError as exc:
            print(f"  ERROR: {exc}")
            return 1
        print(f"  extracted {len(text)} chars of CV text")
        n_jobs = conn.execute("SELECT COUNT(*) n FROM jobs").fetchone()["n"]
        n_scores = conn.execute("SELECT COUNT(*) n FROM scores").fetchone()["n"]
        n_apps = conn.execute("SELECT COUNT(*) n FROM applications").fetchone()["n"]
        print(f"database: {n_jobs} jobs, {n_scores} scores, {n_apps} applications")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jobagent", description="Daily German job search agent")
    parser.add_argument("-v", "--verbose", action="store_true")
    subs = parser.add_subparsers(dest="command", required=True)

    run_p = subs.add_parser("run", help="full pipeline: ingest, score, digest, send")
    run_p.add_argument("--dry-run", action="store_true", help="no LLM calls, no Telegram")
    run_p.add_argument("--no-send", action="store_true", help="score but do not send the digest")
    run_p.add_argument("--skip-ingest", action="store_true", help="score what is already stored")
    _add_track_flags(run_p)
    run_p.set_defaults(func=cmd_run)

    ingest_p = subs.add_parser("ingest", help="fetch and store postings only")
    ingest_p.set_defaults(func=cmd_ingest)

    score_p = subs.add_parser("score", help="score stored, unscored postings")
    score_p.add_argument("--dry-run", action="store_true")
    _add_track_flags(score_p)
    score_p.set_defaults(func=cmd_score)

    rescore_p = subs.add_parser("rescore", help="re-apply weights to stored sub-scores, free")
    rescore_p.set_defaults(func=cmd_rescore)

    audit_p = subs.add_parser("audit", help="what the hard filters rejected, and why")
    audit_p.add_argument("--reason", help="show sample postings for one reason prefix")
    audit_p.add_argument("--limit", type=int, default=15)
    _add_track_flags(audit_p)
    audit_p.set_defaults(func=cmd_audit)

    list_p = subs.add_parser("list", help="top scored postings with their job_id")
    list_p.add_argument("--limit", type=int, default=20)
    _add_track_flags(list_p)
    list_p.set_defaults(func=cmd_list)

    log_p = subs.add_parser("log-outcome", help="record or update an application outcome")
    log_p.add_argument(
        "job",
        help="the number from today's digest (e.g. 3), or a full job_id",
    )
    log_p.add_argument(
        "--status",
        required=True,
        help="sent | no_answer | auto_reject | human_reject | screening_call | "
        "interview | final | offer | unknown",
    )
    log_p.add_argument("--day", help="resolve the number against this digest date, YYYY-MM-DD")
    log_p.add_argument("--applied-at", help="YYYY-MM-DD, defaults to today")
    log_p.add_argument("--days-since-posted", type=int, help="posting age when you applied")
    log_p.add_argument("--referral", action="store_true")
    log_p.add_argument("--note")
    log_p.set_defaults(func=cmd_log_outcome)

    report_p = subs.add_parser("report", help="response rates by source, speed, score band")
    report_p.add_argument("--send", action="store_true", help="also push to Telegram")
    report_p.set_defaults(func=cmd_report)

    telegram_p = subs.add_parser(
        "telegram-setup", help="find your Telegram chat id from the bot token"
    )
    telegram_p.add_argument("--write", action="store_true", help="save it into .env for you")
    telegram_p.set_defaults(func=cmd_telegram_setup)

    doctor_p = subs.add_parser("doctor", help="verify configuration, no API calls")
    doctor_p.set_defaults(func=cmd_doctor)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    result = args.func(args)
    return int(result) if result is not None else 0


if __name__ == "__main__":
    sys.exit(main())
