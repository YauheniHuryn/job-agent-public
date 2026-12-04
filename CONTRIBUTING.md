# Contributing

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt   # ruff, mypy, and pre-commit
cp .env.example .env
cp profile/profile.toml.example profile/profile.toml
pre-commit install
```

Do **not** commit `.env`, `profile/profile.toml`, CV PDFs, `profile/cv_*.txt`, `data/`, or `*.gpg`.

Docker is optional for the Streamlit UI and CLI (`docker compose up --build`). It does not replace the morning digest on GitHub Actions. See README “Quick start”.

## Tests

Behavioral tests load `profile/profile.toml.example` via `load_template_profile()`, so they pass without a personal profile (and CI asserts `profile.toml` is absent).

```bash
python -m unittest discover -s tests -q
```

## Lint and types

CI runs the same commands. Config lives in `pyproject.toml`. After `pre-commit install`, `git commit` runs Ruff on the staged files and stops if it rewrites them; stage the result and commit again.

```bash
ruff check jobagent tests ui scripts
ruff format jobagent tests ui scripts          # apply formatting
ruff format --check jobagent tests ui scripts  # CI mode
mypy                                           # type-checks jobagent/ only
```

## Cloud digest

Morning Telegram delivery belongs on a **private** repo or private fork with Actions secrets and an encrypted `state` branch. See README “Morning delivery”. Never push `state` to a public remote.

## License

MIT — see [LICENSE](LICENSE).
