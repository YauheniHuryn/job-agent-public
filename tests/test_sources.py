"""Source parsing against fixtures.

The Arbeitnow fixture is a verbatim capture of four entries from the live feed.
The Bundesagentur fixtures follow the v6 schema as actually returned by the API
(see scripts/probe_bundesagentur.py), which renames every field relative to the
older revision: referenznummer, stellenangebotsTitel, firma, stellenlokationen.
An earlier fixture used the older names, so the suite passed green while the
source silently fetched nothing in production. Keep these matching reality.
"""

import json
import logging
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import requests
from jobagent.config import load_template_profile
from jobagent.models import Job, Track
from jobagent.normalize import classify_track, detect_remote
from jobagent.sources.arbeitnow import ArbeitnowSource
from jobagent.sources.base import HttpClient, SourceUnavailable
from jobagent.sources.bundesagentur import BundesagenturSource, encode_refnr
from jobagent.sources.company_boards import CompanyBoardsSource

FIXTURES = Path(__file__).parent / "fixtures"
PROFILE = load_template_profile()


def fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _fake(title: str) -> Job:
    return Job(source="arbeitnow", source_id="x", title=title)


class FakeClient:
    """Stands in for HttpClient, returning canned payloads by URL fragment."""

    def __init__(self, routes: dict[str, object]) -> None:
        self.routes = routes
        self.calls: list[str] = []

        class _Session:
            headers: dict[str, str] = {}

        self.session = _Session()

    def get_json(self, url: str, **kwargs):
        self.calls.append(url)
        for fragment, payload in self.routes.items():
            if fragment in url:
                return payload
        return None


class TestBundesagentur(unittest.TestCase):
    def test_refnr_base64_matches_documented_example(self):
        self.assertEqual(encode_refnr("10001-1002716922-S"), "MTAwMDEtMTAwMjcxNjkyMi1T")

    def test_search_and_detail_are_merged(self):
        client = FakeClient(
            {
                "/pc/v6/jobs": fixture("bundesagentur_search.json"),
                "/pc/v4/jobdetails/": fixture("bundesagentur_detail.json"),
            }
        )
        source = BundesagenturSource(client=client)
        narrowed = PROFILE.model_copy(deep=True)
        narrowed.search.fulltime_queries = ["Data Scientist"]
        narrowed.search.student_queries = []
        narrowed.search.locations = ["Berlin"]

        jobs = source.fetch(narrowed)
        # Three came back; the Austrian one is not a German job.
        self.assertEqual(len(jobs), 2)
        self.assertNotIn("11949-17356279-S", {job.source_id for job in jobs})

        by_ref = {job.source_id: job for job in jobs}
        job = by_ref["10000-1183999289-S"]
        self.assertEqual(job.company, "Universität Beispiel")
        self.assertEqual(job.location, "Berlin, 13597")
        self.assertEqual(job.region, "Berlin")
        # The description only exists after the detail call, and arrives as HTML.
        self.assertIn("Panelökonometrie", job.description)
        self.assertIn("Python", job.description)
        self.assertNotIn("<p>", job.description)
        self.assertNotIn("&uuml;", job.description)
        # v6 exposes working time as booleans; they are mapped to the codes the
        # filters and detect_remote already understand.
        self.assertIn("TZ", job.extra["arbeitszeitmodelle"])
        self.assertEqual(job.extra["befristung"], "BEFRISTET")
        self.assertEqual(job.extra["angebotsart"], "ARBEIT")
        # The richer detail title replaces the search stub.
        self.assertIn("Ökonometrie", job.title)

    def test_placeholder_pay_enum_is_not_treated_as_a_salary(self):
        """'KEINE_ANGABEN' means the employer said nothing, not a pay string."""
        client = FakeClient({"/pc/v6/jobs": fixture("bundesagentur_search.json")})
        source = BundesagenturSource(client=client)
        narrowed = PROFILE.model_copy(deep=True)
        narrowed.search.fulltime_queries = ["Data Scientist"]
        narrowed.search.student_queries = []
        for job in source.fetch(narrowed):
            self.assertIsNone(job.extra.get("verguetung"))

    def test_homeoffice_flag_reaches_remote_detection(self):
        client = FakeClient({"/pc/v6/jobs": fixture("bundesagentur_search.json")})
        source = BundesagenturSource(client=client)
        narrowed = PROFILE.model_copy(deep=True)
        narrowed.search.fulltime_queries = ["Data Scientist"]
        narrowed.search.student_queries = []
        jobs = {job.source_id: job for job in source.fetch(narrowed)}
        self.assertTrue(detect_remote(jobs["10000-1184867112-S"]))

    def test_portal_url_built_when_external_url_missing(self):
        client = FakeClient({"/pc/v6/jobs": fixture("bundesagentur_search.json")})
        source = BundesagenturSource(client=client)
        narrowed = PROFILE.model_copy(deep=True)
        narrowed.search.fulltime_queries = ["Data Scientist"]
        narrowed.search.student_queries = []
        jobs = {job.source_id: job for job in source.fetch(narrowed)}
        self.assertEqual(
            jobs["10000-1184867112-S"].url,
            "https://www.arbeitsagentur.de/jobsuche/jobdetail/10000-1184867112-S",
        )
        self.assertEqual(jobs["10000-1183999289-S"].url, "https://example.org/stelle/123")

    def test_detail_cache_prevents_repeat_requests(self):
        client = FakeClient(
            {
                "/pc/v6/jobs": fixture("bundesagentur_search.json"),
                "/pc/v4/jobdetails/": fixture("bundesagentur_detail.json"),
            }
        )
        source = BundesagenturSource(
            client=client, detail_cache=lambda refnr: "cached body text, long enough to keep"
        )
        narrowed = PROFILE.model_copy(deep=True)
        narrowed.search.fulltime_queries = ["Data Scientist"]
        narrowed.search.student_queries = []
        jobs = source.fetch(narrowed)
        self.assertTrue(all(job.description.startswith("cached body") for job in jobs))
        self.assertFalse(any("jobdetails" in call for call in client.calls))

    def test_search_params_exclude_staffing_agencies(self):
        client = FakeClient({"/pc/v6/jobs": {"stellenangebote": []}})
        source = BundesagenturSource(client=client)
        captured = {}
        original = client.get_json

        def spy(url, **kwargs):
            captured.update(kwargs.get("params") or {})
            return original(url, **kwargs)

        client.get_json = spy
        narrowed = PROFILE.model_copy(deep=True)
        narrowed.search.fulltime_queries = ["Data Scientist"]
        narrowed.search.student_queries = []
        source.fetch(narrowed)
        self.assertEqual(captured["zeitarbeit"], "false")
        self.assertEqual(captured["was"], "Data Scientist")
        self.assertEqual(captured["umkreis"], narrowed.search.radius_km)

    def test_master_keywords_are_supplemental_queries(self):
        source = BundesagenturSource(client=FakeClient({}))
        narrowed = PROFILE.model_copy(deep=True)
        narrowed.search.fulltime_queries = ["Data Scientist"]
        narrowed.search.student_queries = []
        narrowed.filters.master_keywords = ["neurotech", "climate policy"]
        with mock.patch.object(source, "_search", return_value=[]) as search:
            source.fetch(narrowed)
        asked = [call.args[0] for call in search.call_args_list]
        self.assertIn("Data Scientist", asked)
        self.assertIn("neurotech", asked)
        self.assertIn("climate policy", asked)

    def test_api_key_header_is_set(self):
        client = FakeClient({})
        BundesagenturSource(client=client)
        self.assertEqual(client.session.headers["X-API-Key"], "jobboerse-jobsuche")

    def _fetch_envelope(self, payload) -> list:
        client = FakeClient({"/pc/v6/jobs": payload})
        source = BundesagenturSource(client=client)
        narrowed = PROFILE.model_copy(deep=True)
        narrowed.search.fulltime_queries = ["Data Scientist"]
        narrowed.search.student_queries = []
        return source.fetch(narrowed)

    def test_legacy_envelope_still_parses(self):
        """The API used 'stellenangebote' before v6; keep reading it."""
        entry = fixture("bundesagentur_search.json")["ergebnisliste"][0]
        jobs = self._fetch_envelope({"stellenangebote": [entry]})
        self.assertEqual(len(jobs), 1)

    def test_unknown_envelope_warns_instead_of_reporting_zero(self):
        """A silent 0 hits hid a total outage of this source once already."""
        with self.assertLogs("jobagent.sources.bundesagentur", level="WARNING") as logs:
            jobs = self._fetch_envelope({"somethingElse": [], "maxErgebnisse": 12})
        self.assertEqual(jobs, [])
        self.assertIn("probe_bundesagentur", "".join(logs.output))

    def test_no_matches_is_quiet(self):
        """A real no-match omits the list entirely; that is not a schema break."""
        for payload in ({"maxErgebnisse": 0, "page": 1}, {"ergebnisliste": []}):
            with self.assertNoLogs("jobagent.sources.bundesagentur", level="WARNING"):
                self.assertEqual(self._fetch_envelope(payload), [])


class TestHttpClientBreaker(unittest.TestCase):
    """A dead network must not turn one run into minutes of retrying."""

    def setUp(self):
        # These tests fail requests on purpose; keep the warnings out of the report.
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)

    def make_client(self, exc: Exception | None = None, status: int = 200):
        client = HttpClient(delay=0.0, retries=2, max_consecutive_failures=3)
        calls: list[str] = []

        class Response:
            status_code = status
            ok = 200 <= status < 300
            text = "{}"

            def json(self):
                return {"ok": True}

        def fake_get(url, **kwargs):
            calls.append(url)
            if exc is not None:
                raise exc
            return Response()

        client.session.get = fake_get
        return client, calls

    def test_breaker_trips_after_repeated_connection_failures(self):
        client, calls = self.make_client(requests.ConnectionError("no dns"))
        with mock.patch("time.sleep"):
            self.assertIsNone(client.get_json("https://example.org/1"))
            self.assertIsNone(client.get_json("https://example.org/2"))
            with self.assertRaises(SourceUnavailable):
                client.get_json("https://example.org/3")
        # 3 URLs x 2 retries, and nothing after the breaker trips.
        self.assertEqual(len(calls), 6)

    def test_successful_response_resets_the_breaker(self):
        client, _ = self.make_client()
        client._consecutive_failures = 2
        self.assertEqual(client.get_json("https://example.org/ok"), {"ok": True})
        self.assertEqual(client._consecutive_failures, 0)

    def test_404_is_a_live_host_not_a_failure(self):
        client, _ = self.make_client(status=404)
        self.assertIsNone(client.get_json("https://example.org/missing"))
        self.assertEqual(client._consecutive_failures, 0)

    def test_breaker_surfaces_through_the_source(self):
        """The pipeline's per-source guard turns this into a recorded error."""
        client, _ = self.make_client(requests.ConnectionError("no dns"))
        source = BundesagenturSource(client=client)
        with mock.patch("time.sleep"), self.assertRaises(SourceUnavailable):
            source.fetch(PROFILE)


class TestArbeitnow(unittest.TestCase):
    def setUp(self):
        self.payload = fixture("arbeitnow.json")
        self.client = FakeClient({"job-board-api": self.payload})
        self.source = ArbeitnowSource(client=self.client)

    def all_jobs(self):
        """Every fixture entry mapped, bypassing the relevance gate."""
        return [self.source._to_job(entry) for entry in self.payload["data"]]

    def test_relevance_gate_rejects_unrelated_roles(self):
        titles = [job.title for job in self.source.fetch(PROFILE)]
        # A sales role and a generic management role must not survive. The frontend
        # Werkstudent role is also correctly dropped: it matches no data keyword.
        self.assertNotIn("Business Development Representative", titles)
        self.assertFalse(any("Founder's Associate" in t for t in titles))
        self.assertFalse(any("Frontend" in t for t in titles))
        # The AI engineering role matches on "ai" and survives the source gate; the
        # "Head of" title exclusion is the filter stage's job, not the source's.
        self.assertTrue(any("AI Engineering" in t for t in titles))

    def test_short_keywords_do_not_match_inside_longer_words(self):
        self.assertFalse(self.source._relevant(_fake("HTML Developer"), ["ml"]))
        self.assertFalse(self.source._relevant(_fake("Ausbildung Kaufmann"), ["bi"]))
        self.assertFalse(self.source._relevant(_fake("Banking Advisor"), ["ki"]))
        self.assertTrue(self.source._relevant(_fake("ML Engineer"), ["ml"]))
        self.assertTrue(self.source._relevant(_fake("KI Spezialist"), ["ki"]))

    def test_master_keyword_can_match_the_description(self):
        posting = _fake("Research Associate")
        posting.description = "Work on neurotechnology and clinical data."
        self.assertTrue(self.source._relevant(posting, ["software"], ["neurotechnology"]))

    def test_descriptions_are_stripped_of_html(self):
        for job in self.all_jobs():
            self.assertNotIn("<strong>", job.description)
            self.assertNotIn("</h1>", job.description)
            self.assertNotIn("&amp;", job.description)
            self.assertGreater(len(job.description), 50)

    def test_fields_map_across(self):
        werkstudent = next(j for j in self.all_jobs() if "Werkstudent" in j.title)
        self.assertEqual(werkstudent.source, "arbeitnow")
        self.assertEqual(werkstudent.company, "Amber")
        self.assertEqual(werkstudent.location, "Köln")
        self.assertTrue(werkstudent.url.startswith("http"))
        self.assertIsNotNone(werkstudent.published)
        self.assertEqual(werkstudent.extra["tags"], ["Marketing"])

    def test_track_classification_on_real_titles(self):
        for job in self.all_jobs():
            expected = Track.STUDENT if "Werkstudent" in job.title else Track.FULLTIME
            self.assertIs(classify_track(job), expected, job.title)

    def test_remote_detected_from_location_string(self):
        """This entry has remote=false but 'Remote - Germany' as its location."""
        entry = next(e for e in self.payload["data"] if "Remote" in (e.get("location") or ""))
        job = self.source._to_job(entry)
        self.assertFalse(job.remote)
        self.assertTrue(detect_remote(job))

    def test_pagination_stops_without_next_link(self):
        self.source.fetch(PROFILE)
        self.assertEqual(len(self.client.calls), 1)


class TestAdzunaCities(unittest.TestCase):
    def test_fetch_queries_each_city(self):
        from types import SimpleNamespace

        from jobagent.sources.adzuna import AdzunaSource

        class RecordingClient:
            def __init__(self) -> None:
                self.calls: list[dict] = []

            def get_json(self, url: str, params: dict | None = None, **kwargs):
                self.calls.append(params or {})
                where = (params or {}).get("where")
                return {
                    "results": [
                        {
                            "id": where,
                            "title": "Data Analyst",
                            "description": "Python",
                            "redirect_url": "https://example.test/job",
                            "location": {"display_name": where},
                        }
                    ]
                }

        client = RecordingClient()
        source = AdzunaSource(client=client)
        source.secrets = SimpleNamespace(has_adzuna=True, adzuna_app_id="id", adzuna_app_key="key")
        profile = PROFILE.model_copy(deep=True)
        profile.tracks.student_enabled = False
        profile.search.fulltime_queries = ["Data Analyst"]
        profile.search.student_queries = []
        profile.filters.master_keywords = []
        profile.search.locations = ["Berlin", "Hamburg"]

        jobs = source.fetch(profile)
        self.assertEqual([call["where"] for call in client.calls], ["Berlin", "Hamburg"])
        self.assertEqual({job.source_id for job in jobs}, {"Berlin", "Hamburg"})


class BoardClient:
    def __init__(
        self, text: dict[str, str] | None = None, json_body: dict[str, object] | None = None
    ):
        self.text = text or {}
        self.json_body = json_body or {}
        self.calls: list[str] = []

    def get_text(self, url: str, **kwargs):
        self.calls.append(url)
        for fragment, body in self.text.items():
            if fragment in url:
                return body
        return None

    def get_json(self, url: str, **kwargs):
        self.calls.append(url)
        for fragment, body in self.json_body.items():
            if fragment in url:
                return body
        return None


class TestCompanyBoards(unittest.TestCase):
    def test_empty_lists_do_not_fetch(self):
        client = BoardClient()
        profile = PROFILE.model_copy(deep=True)
        with mock.patch("jobagent.sources.company_boards.PROFILE_PATH") as path:
            path.exists.return_value = False
            jobs = CompanyBoardsSource(client=client).fetch(profile)
        self.assertEqual(jobs, [])
        self.assertEqual(client.calls, [])

    def test_an_empty_overlay_uses_the_cron_profile(self):
        personio = (FIXTURES / "personio_board.xml").read_text(encoding="utf-8")
        client = BoardClient(text={"jobs.personio.de": personio})
        cron = PROFILE.model_copy(deep=True)
        cron.search.boards.personio = ["acme"]
        overlay = PROFILE.model_copy(deep=True)
        with (
            mock.patch("jobagent.sources.company_boards.PROFILE_PATH") as path,
            mock.patch("jobagent.sources.company_boards.load_profile", return_value=cron),
        ):
            path.exists.return_value = True
            jobs = CompanyBoardsSource(client=client).fetch(overlay)
        self.assertEqual([job.source_id for job in jobs], ["acme:481516"])

    def test_named_boards_parse_beside_each_other(self):
        personio = (FIXTURES / "personio_board.xml").read_text(encoding="utf-8")
        client = BoardClient(
            text={"jobs.personio.de": personio},
            json_body={
                "boards-api.greenhouse.io": fixture("greenhouse_board.json"),
                "api.eu.lever.co": fixture("lever_board.json"),
            },
        )
        profile = PROFILE.model_copy(deep=True)
        profile.search.boards.personio = ["Acme"]
        profile.search.boards.greenhouse = ["acme"]
        profile.search.boards.lever = ["acme"]

        jobs = CompanyBoardsSource(client=client).fetch(profile)
        by_source = {job.source: job for job in jobs}
        self.assertEqual(set(by_source), {"personio", "greenhouse", "lever"})

        personio_job = by_source["personio"]
        self.assertEqual(personio_job.source_id, "acme:481516")
        self.assertEqual(personio_job.location, "Berlin")
        self.assertIn("Python and SQL", personio_job.description)
        self.assertEqual(personio_job.url, "https://acme.jobs.personio.de/job/481516")
        self.assertEqual(personio_job.published, date(2026, 3, 1))

        self.assertEqual(by_source["greenhouse"].title, "Data Analyst")
        self.assertIn("SQL and statistics", by_source["greenhouse"].description)
        self.assertEqual(by_source["lever"].location, "Hamburg")
        self.assertEqual(by_source["lever"].published, date(2024, 4, 1))
        self.assertFalse(any("api.lever.co" in url and "api.eu" not in url for url in client.calls))

    def test_lever_falls_back_when_the_eu_feed_is_missing(self):
        client = BoardClient(json_body={"api.lever.co/v0": fixture("lever_board.json")})
        profile = PROFILE.model_copy(deep=True)
        profile.search.boards.lever = ["acme"]
        jobs = CompanyBoardsSource(client=client).fetch(profile)
        self.assertEqual(len(jobs), 1)
        self.assertIn("api.eu.lever.co", client.calls[0])
        self.assertIn("api.lever.co/v0", client.calls[1])

    def test_a_missing_feed_does_not_drop_the_other_company(self):
        personio = (FIXTURES / "personio_board.xml").read_text(encoding="utf-8")
        client = BoardClient(
            text={"gone.jobs.personio.de": None, "acme.jobs.personio.de": personio}
        )
        profile = PROFILE.model_copy(deep=True)
        profile.search.boards.personio = ["gone", "acme", "../evil", ""]
        jobs = CompanyBoardsSource(client=client).fetch(profile)
        self.assertEqual([job.source_id for job in jobs], ["acme:481516"])
        self.assertTrue(all("evil" not in url for url in client.calls))


if __name__ == "__main__":
    unittest.main()
