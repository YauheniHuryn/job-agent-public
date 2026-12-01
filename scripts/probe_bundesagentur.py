#!/usr/bin/env python
"""Diagnose why the Bundesagentur search returns nothing.

Tries each known access path and parameter combination and reports exactly what
came back, so the fix is based on evidence rather than guesswork.

    .venv/bin/python scripts/probe_bundesagentur.py
"""

from __future__ import annotations

import base64
import json
import sys

import requests

LEGACY_HOST = "https://rest.arbeitsagentur.de/jobboerse/jobsuche-service"
CON_HOST = "https://api-con.arbeitsagentur.de/prod/jobboerse/jobsuche-service"
TOKEN_URL = "https://rest.arbeitsagentur.de/oauth/gettoken_cc"

# Published in the bundesAPI project for this public dataset.
STATIC_KEY = "jobboerse-jobsuche"
OAUTH_CLIENT_ID = "c003a37f-024f-462a-b36d-b001be4cd24a"
OAUTH_CLIENT_SECRET = "32a39620-32b3-4307-9aa1-511e3d7f48a8"

UA = "job-agent/0.1 (personal job search)"


# v6 renamed the envelope from 'stellenangebote' to 'ergebnisliste'.
RESULT_KEYS = ("ergebnisliste", "stellenangebote", "jobs", "results")


def entries_of(payload) -> list | None:
    if not isinstance(payload, dict):
        return None
    for field in RESULT_KEYS:
        value = payload.get(field)
        if isinstance(value, list):
            return value
    return None


def describe(payload) -> str:
    if payload is None:
        return "no JSON body"
    if not isinstance(payload, dict):
        return f"unexpected type {type(payload).__name__}"
    keys = ", ".join(sorted(payload.keys())[:8])
    for field in RESULT_KEYS:
        if field in payload:
            value = payload[field]
            count = len(value) if isinstance(value, list) else "?"
            return f"{count} in '{field}' | total {payload.get('maxErgebnisse', '?')}"
    return f"keys: {keys}"


def attempt(label: str, method, *args, **kwargs) -> dict | None:
    try:
        resp = method(*args, timeout=30, **kwargs)
    except requests.RequestException as exc:
        print(f"  {label:<46} NETWORK ERROR: {exc}")
        return None

    body = None
    try:
        body = resp.json()
    except ValueError:
        pass

    summary = describe(body) if resp.ok else resp.text[:160].replace("\n", " ")
    print(f"  {label:<46} HTTP {resp.status_code}  {summary}")
    return body if resp.ok else None


def main() -> int:
    print("Probing the Bundesagentur Jobsuche API.\n")
    print("1. Legacy host, static X-API-Key")
    headers = {"X-API-Key": STATIC_KEY, "User-Agent": UA}
    variants = [
        ("v6 minimal (was only)", f"{LEGACY_HOST}/pc/v6/jobs", {"was": "Data Scientist"}),
        ("v6 was+wo", f"{LEGACY_HOST}/pc/v6/jobs", {"was": "Data Scientist", "wo": "Berlin"}),
        (
            "v6 exactly what the agent sends",
            f"{LEGACY_HOST}/pc/v6/jobs",
            {
                "was": "Data Scientist",
                "wo": "Berlin",
                "umkreis": 50,
                "size": 50,
                "page": 1,
                "veroeffentlichtseit": 7,
                "zeitarbeit": "false",
            },
        ),
        (
            "v6 no zeitarbeit filter",
            f"{LEGACY_HOST}/pc/v6/jobs",
            {"was": "Data Scientist", "wo": "Berlin", "size": 50, "page": 1},
        ),
        (
            "v4 app/jobs",
            f"{LEGACY_HOST}/pc/v4/app/jobs",
            {"was": "Data Scientist", "wo": "Berlin", "size": 50},
        ),
    ]
    best_legacy = None
    for label, url, params in variants:
        body = attempt(label, requests.get, url, params=params, headers=headers)
        if entries_of(body):
            best_legacy = best_legacy or (label, body)

    print("\n2. OAuth2 client credentials, api-con host")
    token = None
    try:
        resp = requests.post(
            TOKEN_URL,
            data={
                "grant_type": "client_credentials",
                "client_id": OAUTH_CLIENT_ID,
                "client_secret": OAUTH_CLIENT_SECRET,
            },
            headers={"User-Agent": UA},
            timeout=30,
        )
        if resp.ok:
            token = resp.json().get("access_token")
            print(
                f"  {'token request':<46} HTTP {resp.status_code}  "
                f"{'got a token' if token else 'no access_token in body'}"
            )
        else:
            print(f"  {'token request':<46} HTTP {resp.status_code}  {resp.text[:160]}")
    except requests.RequestException as exc:
        print(f"  {'token request':<46} NETWORK ERROR: {exc}")

    best_oauth = None
    if token:
        bearer = {"Authorization": f"Bearer {token}", "User-Agent": UA}
        for label, path in [
            ("con v4 app/jobs", "/pc/v4/app/jobs"),
            ("con v6 jobs", "/pc/v6/jobs"),
            ("con v2 app/jobs", "/pc/v2/app/jobs/"),
        ]:
            body = attempt(
                label,
                requests.get,
                f"{CON_HOST}{path}",
                params={"was": "Data Scientist", "wo": "Berlin", "size": 25},
                headers=bearer,
            )
            if entries_of(body):
                best_oauth = best_oauth or (label, body)

    print("\n3. Verdict")
    winner = best_legacy or best_oauth
    if not winner:
        print("  No combination returned postings. Copy this whole output back.")
        return 1

    label, body = winner
    entries = entries_of(body) or []
    print(f"  WORKS: {label} returned {len(entries)} postings.")
    print(f"  Fields on the first entry: {sorted(entries[0].keys())}")
    print("\n  First entry:")
    print(json.dumps(entries[0], indent=2, ensure_ascii=False)[:1200])

    # The search gives no description, so confirm the detail call still works.
    refnr = entries[0].get("refnr") or entries[0].get("referenznummer")
    print("\n4. Detail endpoint for that posting")
    if not refnr:
        print("  No refnr on the entry, so the detail call cannot be tested.")
        return 0
    code = base64.b64encode(refnr.encode("utf-8")).decode("ascii")
    detail = attempt(
        f"v4 jobdetails ({refnr})",
        requests.get,
        f"{LEGACY_HOST}/pc/v4/jobdetails/{code}",
        headers=headers,
    )
    if isinstance(detail, dict):
        print(f"  Detail fields: {sorted(detail.keys())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
