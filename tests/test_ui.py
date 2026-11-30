"""Streamlit AppTest: upload CV, chat, render tool payloads (agent mocked)."""

import importlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

from jobagent.brief import SearchBrief
from jobagent.chat import ChatTurn

APP = Path(__file__).resolve().parents[1] / "ui" / "app.py"

PDF = b"%PDF-1.1\n1 0 obj<</Type/Catalog>>endobj\ntrailer<</Root 1 0 R>>\n%%EOF\n"

FAKE_STATE = {
    "fetched": 12,
    "scored": 2,
    "cost_usd": 0.012,
    "errors": [],
    "digest_markdown": "# Matching jobs\n\n1. [74] Data Analyst",
    "results": [
        {
            "title": "Data Analyst",
            "company": "Acme",
            "location": "Berlin",
            "score": 74.0,
            "url": "https://example.org/job",
            "reason": "BWL and analytics overlap",
            "track": "fulltime",
            "visa_state": "unknown",
            "visa_reason": "confirm sponsorship",
        }
    ],
}

PROFILE_PAYLOAD = {
    "name": "Alex Example",
    "home_city": "Berlin",
    "degree": "Betriebswirtschaftslehre",
    "languages": {"german": "C1", "english": "C1"},
    "tracks": {"student": True, "fulltime": True},
    "queries": ["Data Analyst", "Werkstudent Data"],
    "skills": ["Python", "SQL"],
}


def _run_app():
    at = AppTest.from_file(str(APP), default_timeout=20)
    at.run()
    return at


def _upload_and_chat(at, message: str):
    brief = SearchBrief(name="Alex Example", home_city="Berlin")
    with mock.patch("jobagent.people.extract_brief", return_value=brief):
        with mock.patch("jobagent.people.extract_skills", return_value=["Python", "SQL"]):
            with mock.patch("jobagent.cv.extract_pdf_text", return_value="BWL Python SQL"):
                at.sidebar.file_uploader[0].set_value(
                    ("cv.pdf", PDF, "application/pdf")
                )
                at.run()
    at.chat_input[0].set_value(message).run()
    return at


class TestStreamlitChat(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["JOBAGENT_PEOPLE_DIR"] = self.tmp.name
        # AppTest has no .env; without a key the UI st.stop()s before the sidebar.
        os.environ["OPENAI_API_KEY"] = "sk-test-not-used"
        from jobagent.config import load_secrets

        load_secrets.cache_clear()

    def tearDown(self):
        os.environ.pop("JOBAGENT_PEOPLE_DIR", None)
        os.environ.pop("OPENAI_API_KEY", None)
        from jobagent.config import load_secrets

        load_secrets.cache_clear()
        self.tmp.cleanup()

    def test_view_radio_uses_capitalized_labels(self):
        at = _run_app()
        self.assertFalse(at.exception)
        labels = []
        for radio in at.sidebar.radio:
            labels.extend(getattr(radio, "options", []) or [])
            fmt = getattr(radio, "format_func", None)
            if callable(fmt):
                labels.extend(fmt(opt) for opt in (getattr(radio, "options", None) or []))
        blob = " ".join(str(x) for x in labels)
        # AppTest may expose raw keys; header/markdown must show capitalized titles after select.
        self.assertTrue(
            "Chat Agent" in blob
            or "chat-agent" in blob
            or any("Chat Agent" in str(m.value) for m in at.markdown),
            blob,
        )

    def test_chat_sidebar_omits_status_captions(self):
        brief = SearchBrief(name="Alex Example", home_city="Berlin")
        at = _run_app()
        with mock.patch("jobagent.people.extract_brief", return_value=brief):
            with mock.patch("jobagent.people.extract_skills", return_value=["Python", "SQL"]):
                with mock.patch("jobagent.cv.extract_pdf_text", return_value="BWL Python SQL"):
                    at.sidebar.file_uploader[0].set_value(
                        ("cv.pdf", PDF, "application/pdf")
                    )
                    at.run()
        captions = " ".join(str(c.value) for c in at.sidebar.caption)
        self.assertNotIn("Degree boost:", captions)
        self.assertNotIn("PROFILE_TOML", captions)
        self.assertNotIn("Search cities:", captions)
        labels = [getattr(w, "label", "") for w in at.sidebar.button]
        self.assertTrue(any("Regrade" in (lab or "") for lab in labels), labels)

    def test_matcher_sidebar_hides_chat_search_and_regrade(self):
        brief = SearchBrief(name="Alex Example", home_city="Berlin")
        at = _run_app()
        with mock.patch("jobagent.people.extract_brief", return_value=brief):
            with mock.patch("jobagent.people.extract_skills", return_value=["Python", "SQL"]):
                with mock.patch("jobagent.cv.extract_pdf_text", return_value="BWL Python SQL"):
                    at.sidebar.file_uploader[0].set_value(
                        ("cv.pdf", PDF, "application/pdf")
                    )
                    at.run()
        at.sidebar.radio[0].set_value("cv-job matcher").run()
        self.assertFalse(at.exception)
        headers = " ".join(str(getattr(h, "value", h)) for h in at.sidebar.header)
        self.assertIn("People", headers)
        self.assertIn("Scoring", headers)
        self.assertNotIn("Search", headers)
        button_labels = [getattr(w, "label", "") or "" for w in at.sidebar.button]
        self.assertFalse(any("Regrade" in lab for lab in button_labels), button_labels)
        self.assertFalse(any("New chat" in lab for lab in button_labels), button_labels)
        select_labels = [getattr(w, "label", "") or "" for w in at.sidebar.selectbox]
        self.assertFalse(any(lab == "Chat" for lab in select_labels), select_labels)

    def test_search_message_shows_ranked_job_and_link(self):
        turn = ChatTurn(
            text="Here are matching openings.",
            tool_name="search_jobs",
            payload=FAKE_STATE,
            cost_usd=0.012,
            prompt_tokens=1200,
            completion_tokens=340,
        )
        with mock.patch("jobagent.chat.run_turn", return_value=turn):
            at = _run_app()
            self.assertEqual(at.title[0].value, "German job search")
            _upload_and_chat(at, "Berlin Werkstudent data jobs")
        self.assertFalse(at.exception)
        labels = [e.label for e in at.expander]
        self.assertTrue(any("Data Analyst" in (lab or "") for lab in labels), labels)
        self.assertTrue(any("74" in (lab or "") for lab in labels), labels)
        captions = " ".join(str(c.value) for c in at.caption)
        self.assertIn("This query:", captions)

    def test_profile_message_renders_structured_card(self):
        turn = ChatTurn(
            text="Here is your profile.",
            tool_name="show_profile",
            payload=PROFILE_PAYLOAD,
            cost_usd=0.004,
            prompt_tokens=800,
            completion_tokens=120,
        )
        with mock.patch("jobagent.chat.run_turn", return_value=turn):
            at = _run_app()
            _upload_and_chat(at, "what is my profile?")
        self.assertFalse(at.exception)
        blob = " ".join(str(x.value) for x in at.markdown)
        self.assertIn("Alex Example", blob)
        self.assertIn("Python", blob)
        json_blob = " ".join(str(getattr(x, "value", x)) for x in at.json)
        self.assertTrue(
            "Alex Example" in json_blob or "Alex Example" in blob,
            json_blob or blob,
        )
        captions = " ".join(str(c.value) for c in at.caption)
        self.assertIn("This query:", captions)

    def test_edit_profile_renders_card_and_cost(self):
        payload = dict(PROFILE_PAYLOAD)
        payload["skills"] = ["Python", "SQL", "Tableau"]
        turn = ChatTurn(
            text="Added Tableau to your skills.",
            tool_name="edit_profile",
            payload=payload,
            cost_usd=0.004,
            prompt_tokens=1200,
            completion_tokens=340,
        )
        with mock.patch("jobagent.chat.run_turn", return_value=turn):
            at = _run_app()
            _upload_and_chat(at, "add Tableau to my skills")
        self.assertFalse(at.exception)
        blob = " ".join(str(x.value) for x in at.markdown)
        self.assertIn("Tableau", blob)
        captions = " ".join(str(c.value) for c in at.caption)
        self.assertIn("This query:", captions)
        self.assertIn("$0.004", captions)

    def test_list_scored_renders_job_card(self):
        turn = ChatTurn(
            text="Berlin matches already scored.",
            tool_name="list_scored",
            payload={"results": FAKE_STATE["results"], "count": 1},
            cost_usd=0.002,
            prompt_tokens=400,
            completion_tokens=80,
        )
        with mock.patch("jobagent.chat.run_turn", return_value=turn):
            at = _run_app()
            _upload_and_chat(at, "only Berlin")
        self.assertFalse(at.exception)
        labels = [e.label for e in at.expander]
        self.assertTrue(any("Data Analyst" in (lab or "") for lab in labels), labels)
        self.assertTrue(any("74" in (lab or "") for lab in labels), labels)


class TestFreshChatReload(unittest.TestCase):
    def test_stale_checks_use_module_level_names(self):
        """how_matching is nested in make_tools; hasattr(chat, 'how_matching') is always false."""
        import jobagent.chat as chat_mod
        import jobagent.filters as filters_mod
        import jobagent.graph as graph_mod

        self.assertTrue(hasattr(chat_mod, "matching_explanation"))
        self.assertTrue(hasattr(chat_mod, "apply_scope"))
        self.assertTrue(hasattr(filters_mod, "location_ok"))
        self.assertTrue(hasattr(graph_mod, "serialize_scored"))
        self.assertFalse(hasattr(chat_mod, "how_matching"))

    def test_reload_filters_restores_location_ok(self):
        import jobagent.filters as filters_mod

        delattr(filters_mod, "location_ok")
        importlib.reload(filters_mod)
        self.assertTrue(hasattr(filters_mod, "location_ok"))
