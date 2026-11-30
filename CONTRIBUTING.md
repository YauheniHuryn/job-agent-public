# Contributing

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
cp profile/profile.toml.example profile/profile.toml
```

Do **not** commit `.env`, `profile/profile.toml`, CV PDFs, `profile/cv_*.txt`, `data/`, or `*.gpg`.

## Tests

Behavioral tests load `profile/profile.toml.example` via `load_template_profile()`, so they pass without a personal profile (and CI asserts `profile.toml` is absent).

```bash
python -m unittest discover -s tests -q
```

## Cloud digest

Morning Telegram delivery belongs on a **private** repo or private fork with Actions secrets and an encrypted `state` branch. See README “Morning delivery”. Never push `state` to a public remote.

## License

MIT — see [LICENSE](LICENSE).
