# job-agent

A German-market job-search helper that turns board feeds into a CV-specific shortlist. It can run every morning and send a Telegram digest, or run locally as a Streamlit app with one profile and multiple chats for each uploaded CV.

It searches, filters, ranks, and explains. It does **not** apply for jobs, scrape inboxes, or operate as a general web-browsing agent.

## Why use it?

- **A ranked shortlist instead of another job feed.** Hard filters remove out-of-scope roles before the expensive judge, then a reproducible 0–100 score orders what remains.
- **German-market constraints are part of the decision.** Student/full-time tracks, German locations, remote scope, Blue Card thresholds, salary signals, sponsorship wording, and public-sector pay information are handled explicitly.
- **Interests do not pretend to be qualifications.** The CV embedding represents what the person can do; a separate intent embedding represents the current request, master keywords, degree fields, focus, and target roles.
- **Important preferences still get seen.** Exact master-keyword jobs and intent-similar jobs have reserved shortlist slots instead of competing only on general CV similarity.
- **The cost is bounded.** Embeddings reduce the pool and rubric calls are capped. Already-scored jobs are not graded again on a normal search; weight or master-keyword changes can recompute displayed scores without another rubric call. A sidebar **Regrade last 3 days** button is the opt-in path for fresh extracts.
- **Rejected jobs remain auditable.** The database stores `filter_reason`, so a narrow keyword, city, title rule, or disabled track can be diagnosed instead of silently losing jobs.
- **Each CV has isolated local memory.** A person has one database and profile plus multiple chat scopes; chat experiments do not rewrite the morning automation profile.

## How matching works

Every surviving posting receives a **match score from 0 to 100**. The Telegram digest shows that number beside the title, for example `56 · Data Analyst`. In chat, each shortlist card starts collapsed. The header is the score, the title, and a short reason; the factor bars are not on those cards. The pipeline is fixed: the model provides structured facts and some grades, while Python applies the final formula and gates.

1. **Retrieve** — fetch postings from Bundesagentur Jobsuche and Arbeitnow, plus Adzuna when credentials are configured. Bundesagentur and Adzuna receive up to five master keywords as supplemental queries, and both are queried for each city in scope. Arbeitnow exposes a general feed, so master keywords participate in local relevance filtering instead. Optional `[search.boards]` slugs add the public Personio, Greenhouse, and Lever feeds for those employers only. An empty list adds nothing. A chat that does not name its own boards uses the lists in `profile.toml` when that file exists. The same city, track, and keyword filters apply afterwards, these postings share the 25-job scoring cap with the other sources, and a dead company feed does not stop the other sources.
2. **Hard-filter** — reject empty or short postings, blocked companies, excluded full-time titles, disabled tracks, locations outside the current scope, and postings with no relevant profile or master keyword. A master keyword can satisfy relevance but cannot bypass city or track.
3. **Build a multi-channel shortlist** — compare each survivor with German and English CV vectors and with a separate intent vector. Up to five exact master-keyword hits and five intent-similar jobs receive reserved slots; CV similarity fills every unused slot. Near-duplicate reposts are removed. Each channel considers up to 40 candidates and the final grading budget remains capped.
4. **Extract structured requirements** — one schema-validated JSON call per shortlisted job, at most 25 by default, returns the required skills and degree fields plus seniority, domain, language, location, blockers, salary, and visa facts.
5. **Compute skills and degree grades**:
   - Skills are the covered share of concrete required tools and subjects on a 0–10 scale. Soft traits are excluded; known equivalents such as Data Analytics and Datenanalyse are handled.
   - Degree is 10 for an exact or expanded field match. Otherwise the two field names are embedded: cosine ≥0.82 gives 8, ≥0.70 gives 5, and lower cosine gives 2. If the posting names no field, or the embed call fails, the model's degree grade remains (failure is not treated as a mismatch).
6. **Weight the grades** — Python combines skills, seniority, domain, language, location, and optional degree. If degree is missing on an older stored row, or its weight is 0, that weight is omitted and the others are renormalized. Chat **`explain_results`** and the CV Job Matcher draw each factor as a bar: grade out of 10, renormalized weight, and points toward the fit. Shortlist cards do not. The shipped example profile leaves degree at 0. When degree is given a share, the fit is:

```text
10 × (0.36×skills + 0.18×seniority + 0.18×domain + 0.08×degree + 0.10×language + 0.10×location)
```

   A 10 everywhere is 100; a 5 everywhere is 50. One exact master keyword adds 10 points once, capped at 100. A formal blocker such as a mandatory licence, citizenship, or clearance caps the fit at 20. Missing experience, tools, or language lower their own dimensions instead of being counted twice.
7. **Apply the visa gate** — student roles are unchanged. For sponsorship-dependent full-time roles, explicit salary and TV-L information are compared with the applicable Blue Card threshold. An under-threshold salary caps the score at 25; an existing-permit, EU-citizenship, or clearance requirement caps it at 20. Sponsorship or relocation wording keeps the fit unchanged. Without a salary signal, a large employer (configured default: at least 250 staff) receives the unknown-signal multiplier, an employer below 20 staff receives the unlikely multiplier, and other unknown cases use the configured default multiplier.
8. **Present the digest** — list the highest match scores and a separate daily 0–100 chance for the applications the person could realistically send that day. This chance uses a noisy-or over the configured daily application count. It starts from an assumed response rate, can calibrate from mature logged outcomes, and discounts employers with repeated silence. It is not a per-job match score.

The short reason in a card header is rebuilt after Python applies skills/degree grades, the master-keyword bump, and blockers, so the sentence matches the number. The full sentence is repeated inside the card. Incomplete requirement extracts (empty skills and degree-field lists on a long posting) are retried once; if still empty, the reason says grades are model-only.

The morning digest and Streamlit use the same matching concepts but different private state:

| Path | Who writes it |
|---|---|
| `profile/profile.toml` + `data/jobs.db` | CLI and GitHub Actions |
| `data/people/<id>/overlay.toml`, CV files, `jobs.db` | Streamlit person-level facts, weights, degree fields, and shared job database |
| `data/people/<id>/chats/<chat_id>/` | One chat's scope, master keywords, transcript, log, and last search |

## Copy to your machine

```bash
git clone <this-repo-url>
cd job-agent
```

A clone has the code only. `.env`, `profile/profile.toml`, CV files, and `data/` are gitignored. Create them with the quick start below.

**Three configs:** local UI/CLI use `profile/profile.toml` + `.env`; the morning cloud digest (private repo only) uses GitHub Actions secrets (`PROFILE_TOML`, `JOBAGENT_CV_TEXT`, API keys, `STATE_PASSPHRASE`); Streamlit people live under `data/people/<id>/`.

**Private cloud vs public code:** run `./scripts/enable-cloud-run.sh` and keep the encrypted `state` branch only on a **private** repo or private fork. Do not push personal state to a public remote. To pull an existing private cloud database locally, set `STATE_PASSPHRASE` and run `./scripts/cloud-state.sh restore`.

## Quick start

Python 3.12+ and an [OpenAI API key](https://platform.openai.com/api-keys). Optional: Telegram bot for the morning message. CV PDFs work with `pdftotext` (poppler) or the bundled `pypdf` fallback. Personal files (`.env`, `profile/profile.toml`, CV, `data/`) stay on your machine — they are not in git.

### 1. Shared prep (Linux, macOS, Windows)

```bash
cp .env.example .env
cp profile/profile.toml.example profile/profile.toml
```

Edit `.env` and set `OPENAI_API_KEY`. Optionally drop a CV PDF in `profile/` or set `JOBAGENT_CV_TEXT` in `.env`.

On Windows, if `cp` is missing, copy the files in Explorer or PowerShell:

```powershell
Copy-Item .env.example .env
Copy-Item profile\profile.toml.example profile\profile.toml
```

Edit `profile/profile.toml` (queries, city, tracks, optional degree and degree fields). `[search.boards]` is optional: put a Personio, Greenhouse, or Lever slug there only for an employer you already want. Leave the lists empty and those feeds are not called. Changing `[weights]` does not require another rubric grading call: `jobagent rescore` reapplies the stored sub-scores and may use a small field-embedding call when degree fields do not match by wording.

### 2. Native install

**Linux**

```bash
sudo apt install -y python3-venv poppler-utils   # poppler optional; pypdf is a fallback
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m jobagent.cli doctor
python -m jobagent.cli run --no-send
python -m streamlit run ui/app.py
```

**macOS**

```bash
brew install poppler   # optional
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m jobagent.cli doctor
python -m jobagent.cli run --no-send
python -m streamlit run ui/app.py
```

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m jobagent.cli doctor
python -m jobagent.cli run --no-send
python -m streamlit run ui/app.py
```

If poppler is not installed, PDF text still works through `pypdf`. Streamlit opens at `http://localhost:8501`.

### 3. Docker (optional)

Same personal files on the host. The image only ships Python, dependencies, and `pdftotext`. `.env`, `profile/`, and `data/` are mounted and are not baked into the image. The morning Telegram digest still runs on GitHub Actions in a private repo, not in this container.

Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) (macOS and Windows) or Docker Engine (Linux), then from the repo root:

```bash
docker compose up --build
```

Open `http://localhost:8501`. CLI inside the same image:

```bash
docker compose run --rm ui python -m jobagent.cli doctor
docker compose run --rm ui python -m jobagent.cli run --no-send
```

Put a CV PDF in `profile/` so the container can see it (that folder is mounted).

### Local chat UI

Upload a CV PDF to add a person. The app extracts a profile and concrete skills, then gives that person a private database and any number of chats. Uploading the same CV again creates another person; it does not replace the existing one.

The state is deliberately split:

- **Person-level:** name, original CV, degree, degree fields, focus, seniority, languages, CV skills, home city, weights, and visa/scoring settings.
- **Chat-level:** search cities, Germany-wide/remote flags, enabled tracks, board queries, master keywords, skill additions/removals, transcript, and last shortlist.

Skill edits in chat modify that chat's effective CV; they do not rewrite the extracted CV skill list. A city named in chat changes search scope, not the person's home city. **New chat** starts from the home city, CV-derived queries, and default tracks, with no master keywords or extra skills. Older chats retain their own scope.

The sidebar is for **setting** requirements. Open the icon on the left of the chat box and click **show_search_requirements**, or ask the chat, to inspect locations, weights, degree fields, and master keywords. The sidebar does not print status captions for name, city, or degree.

**Shared on both views:** Person picker and **Add person (CV PDF)**.

**Chat Agent sidebar:**
- **Chat** / **New chat** select the conversation.
- **Student / Werkstudent / Praktikum** and **Full-time** control the open chat unless the current message explicitly names a track.
- **Fast preview** skips rubric calls and shows CV embedding proximity ×100. It is not the final match score.
- **Degree** (label) and **Degree fields** belong to the person. Fields accept one per line or comma-separated. Matching uses both the label and the fields list.
- **Weights** belong to the person and must total 100.
- **Master keywords** belong to the open chat, one word or phrase per line. An exact hit receives reserved retrieval treatment and adds 10 fit points once.
- **Save scoring** stores degree, degree fields, and weights on the person and master keywords on the chat. It reloads stored rubric sub-scores and refreshes open cards without another rubric call.
- **Regrade last 3 days** runs new rubric calls for scored jobs first seen in that window, overwrites those scores in the person's `jobs.db`, and refreshes open cards. Does not fetch boards. Costs tokens.

**CV Job Matcher sidebar:** Degree fields, Master keywords, and Save only (no chats, tracks, weights, or Regrade).

The chat box has a chevron on the left, the same kind of control as the send arrow on the right. Hover it and the tool names open above it. Hover a name for what it does, and click it to run that tool with no model reply. The reply is a normal message in the main chat, not inside the tool menu. A click has no extra details, so **edit_profile** and **set_scope** show the current card or scope; type a sentence when you want to change skills, queries, cities, or remote. **search_jobs** does fetch the boards. The line above the chat box is the short reminder: find/search fetches, list uses the database, “why filtered?” runs audit, and **Regrade** is the sidebar button.

### What the chat shows

Every `search_jobs` and `list_scored` result list is:

1. Newly scored jobs from this run (search only), plus
2. Already-scored jobs **first seen in the last 3 days** that still fit the current city/track scope,

deduped by `job_id`, sorted by match score. The default card count is **25**. Saying e.g. “show me 35 best suitable jobs in Berlin” raises that display limit for that request (capped at 100). This is separate from the rubric budget (`max_llm_jobs_per_run`, still 25 by default): asking for 35 cards does not grade 35 brand-new postings in one run.

A search still ingests from the boards first. It renders one collapsed card per job. The header is the score, title, and a short reason. Opening a card shows the company, location, track, full reason, and any visa or blocker flag. The run also shows the search brief, a status line (fetched · kept · filtered · scored · showing/limit), estimated API cost, and any source errors. `filtered` counts every unscored row already stored for this person, not only the postings fetched in this run. The assistant message does not print a second job list above the cards. Each chat turn also records prompt, completion, and embedding cost.

The **View** switch has two surfaces (labels **Chat Agent** and **CV Job Matcher**):

- **Chat Agent** — a tool-calling conversation for profile display/editing, search-requirement inspection, scope changes, searches, stored lists, result explanations, filter audits, and a fixed matching explanation.
- **CV Job Matcher** — paste a posting or provide a URL. The app extracts a structured job profile (title, company, locations, employment, degree, languages, skills), compares it with the open chat's effective CV profile, and shows the same score block as `explain_results`: the 0–100 score, a bar per factor, then weighted fit, master-keyword bump, and any visa or blocker adjustment. Met and Missing requirements follow that block. It does not ingest the posting or write to `jobs.db`. If a page is thin or JavaScript-only, paste its description.

The chat shows a brief for each search: the user's words, temporary subject phrases, geography, and track. Naming several cities in one request, for example Berlin and Hamburg, puts every one of them in scope. That is still not Germany-wide, and remote stays off unless the same request asks for it. A topic such as gentrification becomes a query and relevance keyword for that search only. It is not written into the person or chat query lists. A named track overrides the sidebar for that search; otherwise the ticks apply.

### Chat examples

Type these in the box, or hover the chevron on the left of the box and click the same name. The model is supposed to call the tool in the second column; the UI then renders the card, job list, or JSON. A typed reply that only talks about the pipeline without a tool card is the model skipping the tool. The table below is the longer reference.

| You type | Tool | What you should see |
|---|---|---|
| `What is my profile?` | `show_profile` | Name, city, degree, languages, queries, skills |
| `What are my search requirements?` / `Show my weights` | `show_search_requirements` | Locations, remote, tracks, queries, degree, degree fields, weights, master keywords |
| `Add Tableau to my skills` | `edit_profile` | Updated card. Cron `profile.toml` is unchanged |
| `How does matching work? Do you use embeddings?` | `how_matching` | Fixed text: retrieve → hard filters → three-channel shortlist → structured grading → visa math |
| `Find me jobs in Leipzig.` | `set_scope`, then `search_jobs` | Leipzig only. Berlin and remote roles from other cities stay out |
| `Find me jobs in Berlin and Hamburg.` | `search_jobs` | Both cities, still not Germany-wide. The cards are the only job list |
| `Show me jobs in Leipzig. Remote from other cities can be included too.` | `set_scope`, then `search_jobs` | Leipzig, plus remote roles whose office is elsewhere |
| `Search for Werkstudent data jobs. Germany-wide is fine.` | `search_jobs` | Jobs across Germany. Remote stays off unless you also asked |
| `Only Berlin.` (after a search) | `set_scope`, then `list_scored` | Berlin cards first seen in the last 3 days. Not a second ingest |
| `Show me 35 best suitable jobs in Berlin.` | `search_jobs` (or `list_scored`) | Same 3-day merge, top 35 by score for this request |
| `Why were jobs filtered out?` | `audit_filters` | Counts of `filter_reason` (location, keywords, title, …) |
| `What were the top scores?` / `How was this score computed?` | `explain_results` | Recap of the last shortlist. Each job shows a score, a bar per factor (grade out of 10, weight, points), then weighted fit, master-keyword bump, and visa or blocker when those change the number. Includes the brief of what you asked for. No new fetch |

`set_scope` only changes geography (`locations`, Germany-wide, remote). It does not fetch jobs. Already-scored rows are not sent to the rubric again on a normal search; use the sidebar **Regrade last 3 days** when you want fresh skills/degree extracts for recent stored jobs.

### Optional degree boost

Set `experience.degree` and its `degree_fields`, then give `[weights].degree` a share that still keeps the block summing to 1.0:

```toml
[experience]
degree = "Bachelor (IBA)"
degree_fields = ["International Business Administration", "Wirtschaftswissenschaften"]

[weights]
skills = 0.36
seniority = 0.18
domain = 0.18
degree = 0.08
language = 0.10
location = 0.10
```

This is a **soft boost**, not a hard filter: a posting that requires Informatik still appears, but a business-aligned one ranks higher. Matching uses **both** the `degree` label and every `degree_fields` entry (not only the list). Abbreviations such as IBA, IBWL, BWL, and MBA are expanded on both sides. Several posting alternatives keep the best match. In Streamlit, edit **Degree** and **Degree fields** (one per line or comma-separated). Leave `degree = ""`, `degree_fields = []`, and `weights.degree = 0` to skip the dimension.

## Project layout

```
ui/app.py                 Streamlit roster, chats, scoring controls, Chat Agent, CV Job Matcher
jobagent/
  cli.py                  Commands: doctor, ingest, score, run, list, audit, rescore, log-outcome, report
  config.py               profile.toml models and .env secrets
  models.py               Job, rubric JSON, visa verdict, scored job
  db.py                   SQLite: jobs, scores, embeddings, applications
  pipeline.py             Ingest → filter → multi-channel shortlist → score → digest
  graph.py                Chat search graph: profiler → retriever → judge → present
  chat.py                 ReAct tools, direct tool runs, person/chat merge, 3-day result window, display limit
  people.py               Person roster and per-chat persistence under data/people/<id>/
  brief.py                CV + user message → structured person/search brief
  sources/                Job boards
    bundesagentur.py      Arbeitsagentur Jobsuche API
    arbeitnow.py          Arbeitnow feed
    adzuna.py             Optional; needs API keys
    company_boards.py     Personio, Greenhouse, and Lever feeds for named employers
  filters.py              Hard rejects; stores filter_reason, no LLM
  embed.py                CV, intent, and exact-master shortlist with reserved slots
  score.py                Rubric, Python skills/degree grades, fresh reasons, regrade_recent
  match.py                URL or pasted posting → job profile, Met/Missing, score
  visa.py                 Blue Card salary / TV-L gate, after the rubric
  digest.py               Morning message (markdown and Telegram)
  chance.py               Daily 0–100 chance from jobs you would apply to
  cv.py                   PDF text and DE/EN variants for embeddings
  llm.py                  OpenAI chat, JSON schema, embeddings, token cost
  normalize.py            Dedupe keys, remote detection, student vs full-time
  notify/telegram.py      Send the digest; split long messages
  report.py               Outcome rates after you log applications
profile/profile.toml      Cron and CLI profile (gitignored; copy the .example)
.github/workflows/daily.yml   Morning cloud run
scripts/                  systemd timer, cloud enable, encrypted DB sync
Dockerfile                Optional Streamlit/CLI image (Python 3.12 + poppler)
docker-compose.yml        Mounts .env, profile/, and data/ from the host
tests/                    One module per area (pipeline, chat, visa, UI, …)
```

`graph.py` runs the same retrieval and scoring stages for a chat search. `chat.py` exposes tools, merges person facts with the open chat scope, merges last-3-day scored jobs into every result list, and refreshes cards after weight or regrade changes. `db.py` opens SQLite with WAL and a busy timeout and applies a small `schema_version` migration list on connect.

## CLI

| Command | Purpose |
|---|---|
| `jobagent doctor` | Check profile, keys, CV. No API calls. |
| `jobagent run` | Ingest, score, send Telegram (if configured). |
| `jobagent run --no-send` | Same, print the digest locally. |
| `jobagent run --dry-run` | Skip rubric grading and Telegram; embedding calls can still occur. |
| `jobagent run --skip-ingest` | Score eligible unscored postings already in the database. |
| `jobagent ingest` | Fetch, deduplicate, and store postings without scoring. |
| `jobagent score` | Filter and score stored unscored postings (`--student` / `--fulltime`). |
| `jobagent list` | Top scored jobs (`--student` / `--fulltime`). |
| `jobagent audit` | Count filter reasons; use `--reason` for sample postings. |
| `jobagent log-outcome 3 --status sent` | Record an application from that day's digest numbering. |
| `jobagent rescore` | Reapply profile weights and gates to stored sub-scores without rubric calls. |
| `jobagent report` | Response rates once outcomes exist; `--send` also pushes to Telegram. |
| `jobagent telegram-setup --write` | Discover your Telegram chat id. |

## Morning delivery

**Laptop (only while it is on or after the next boot):**

```bash
./scripts/install-timer.sh
```

A systemd user timer cannot fire while the machine is powered off.

**Cloud (scheduled even if the laptop is off):**

```bash
./scripts/enable-cloud-run.sh
```

That path belongs in a **private fork**. `profile/profile.toml`, the CV, and `.env` are gitignored. Store them as GitHub Actions secrets (`OPENAI_API_KEY`, `TELEGRAM_*`, `JOBAGENT_CV_TEXT`, `STATE_PASSPHRASE`, and `PROFILE_TOML` for the full profile file). See `.env.example`.

After you edit `profile/profile.toml`, push it to Actions with:

```bash
./scripts/sync-profile-secret.sh
```

**`git push` does not update `PROFILE_TOML`.** `jobagent doctor` prints the local search geography and reminds you to sync. `./scripts/enable-cloud-run.sh` also runs the sync script when the profile file exists.

The workflow is scheduled at **07:10 UTC** (`10 7 * * *`): **08:10 in Germany during CET** (winter). During CEST the same cron is 09:10 Berlin — change it to `10 6 * * *` for 08:10 summer time. GitHub Actions schedules are not exact and may start later when the queue is busy.

The Telegram digest lists today’s newly scored jobs **merged with** scored jobs first seen in the last 3 days (same `min_score_to_show` / `top_n` caps). The chance number still uses today’s scores only. The message includes a stats line (`Fetched · new · kept · scored today · showing`) and, on thin days, the top filter rejection reasons.

After a cloud digest, sync the database before logging an outcome:

```bash
./scripts/cloud-state.sh restore
jobagent log-outcome 3 --status sent
./scripts/cloud-state.sh push
```

## Architecture (short)

```text
boards → hard filters → embed shortlist → rubric JSON → Python skills/degree
      → weights + master bump + blockers → visa gate → digest / chat cards
```

- **Morning path:** `jobagent run` / GitHub Actions `daily.yml` → `data/jobs.db` + Telegram. Profile from `profile.toml` or `PROFILE_TOML`.
- **Chat path:** Streamlit → `jobagent.graph` / tools in `chat.py` → per-person DB under `data/people/`. Same scoring math; separate state. `explain_results` returns weighted factor contributions for the last shortlist, and the chat draws them as bars. The CV Job Matcher uses the same block for one posting.
- **Model vs Python:** the model fills a schema (skills lists, grades, salary/visa facts). Python owns the final 0–100 number, degree cosine grades, weights, caps, and visa multipliers.
- **Cost caps:** embed shortlist size and `scoring.max_llm_jobs_per_run` (default 25). Already-scored jobs are reused unless you regrade.

## Current limitations

- After the skills/degree reliability pass, top match scores are often lower than early digests that trusted softer model grades. That is intentional honesty, not a broken scale.
- Hard keyword filters trade cost for recall and can reject a relevant role before grading. Use `audit_filters` in chat or `jobagent audit` to inspect false negatives. Each filter pass clears prior `filter_reason` values and re-checks unscored jobs, so a wider city or keyword list can revive earlier rejects.
- Source APIs and feeds define what can be found. Master keywords supplement supported source queries and reserve shortlist slots, but they do not turn the app into a whole-web crawler. A transport failure is recorded as an error; an empty successful page is not.
- Card reasons are regenerated from the final Python grades after skills/degree correction. Incomplete requirement extracts are retried once; if still empty, the reason says grades are model-only.
- SQLite opens with WAL and a busy timeout. Schema upgrades run through a small `schema_version` table on connect.
- Already-scored jobs are not sent to the rubric again during a normal search. Chat **and** the morning Telegram digest still include them when first seen within 3 days, merged with anything newly scored that day, then capped (`digest.top_n` / chat display limit). Weight and master-keyword changes can reuse stored sub-scores. The sidebar **Regrade last 3 days** button runs fresh rubric calls for that window and overwrites those scores.
- Local chat sidebar settings do not change the cloud digest until you run `./scripts/sync-profile-secret.sh`.
- Fast preview is embedding proximity, not the rubric-based match score.
- A typed reply can skip the tool and stay prose. A search or card appears when the tool runs. Hover the chevron on the left of the chat box and click a name to run that tool directly. Search and list cards do not also print the model's own job list.
- Some job pages expose too little text or require JavaScript. Paste the description into the cv-job matcher when URL extraction is incomplete.
- Re-uploading a CV creates another person. There is no replace/merge flow.
- A laptop timer cannot run while the machine is off; GitHub's scheduled start can be delayed.

## Privacy

Never commit `.env`, `profile/profile.toml`, CV PDFs, `profile/cv_*.txt`, or `data/`. The example profile and `.env.example` are the public templates.

## Tests

CI runs unit tests, **Ruff** (lint + format check), and **Mypy** (on `jobagent/`). Locally:

```bash
pip install -r requirements-dev.txt
.venv/bin/python -m unittest discover -s tests -q
.venv/bin/ruff check jobagent tests ui scripts
.venv/bin/ruff format --check jobagent tests ui scripts
.venv/bin/mypy
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full contributor workflow.
