import unittest

from jobagent.models import Job, Track
from jobagent.normalize import (
    classify_track,
    dedupe_key,
    detect_remote,
    normalize_title,
    strip_html,
)


def job(**kwargs) -> Job:
    base = {"source": "t", "source_id": "1", "title": "Data Scientist"}
    return Job(**{**base, **kwargs})


class TestStripHtml(unittest.TestCase):
    def test_tags_become_line_breaks_and_entities_decode(self):
        html = "<h1>About</h1><p>We use Python &amp; SQL.</p><ul><li>ETL</li><li>ML</li></ul>"
        text = strip_html(html)
        self.assertIn("We use Python & SQL.", text)
        self.assertIn("ETL", text)
        self.assertNotIn("<", text)

    def test_plain_text_passes_through(self):
        self.assertEqual(strip_html("  already   clean  "), "already clean")

    def test_empty(self):
        self.assertEqual(strip_html(""), "")


class TestTitles(unittest.TestCase):
    def test_gender_markers_removed(self):
        for raw in [
            "Data Scientist (m/w/d)",
            "Data Scientist (m/f/d)",
            "Data Scientist (all genders)",
            "Data Scientist (gn)",
        ]:
            self.assertEqual(normalize_title(raw), "Data Scientist", raw)

    def test_dedupe_key_ignores_gender_marker_and_case(self):
        a = job(title="Data Scientist (m/w/d)", company="ACME GmbH", location="Berlin, 10115")
        b = job(
            source_id="2", title="data scientist", company="acme gmbh", location="Berlin, 10115"
        )
        self.assertEqual(dedupe_key(a), dedupe_key(b))

    def test_dedupe_key_separates_different_employers(self):
        a = job(company="ACME", location="Berlin")
        b = job(source_id="2", company="Globex", location="Berlin")
        self.assertNotEqual(dedupe_key(a), dedupe_key(b))


class TestRemote(unittest.TestCase):
    def test_location_field_signals_remote(self):
        self.assertTrue(detect_remote(job(location="Remote - Germany")))

    def test_german_terms(self):
        self.assertTrue(detect_remote(job(description="Wir bieten Homeoffice und flexible Zeiten")))
        self.assertTrue(detect_remote(job(description="100 % remote moeglich")))

    def test_bundesagentur_working_time_model(self):
        self.assertTrue(detect_remote(job(extra={"arbeitszeitmodelle": ["HO", "VZ"]})))

    def test_on_site_is_not_remote(self):
        self.assertFalse(detect_remote(job(location="Berlin", description="Vor Ort in Berlin")))


class TestTrack(unittest.TestCase):
    def test_student_titles(self):
        for title in [
            "Werkstudent Data Science",
            "Werkstudent*in - Web Developement / Frontend",
            "Praktikum Data Analytics",
            "Studentische Hilfskraft Statistik",
            "Working Student Machine Learning",
            "HiWi Lehrstuhl Statistik",
        ]:
            self.assertIs(classify_track(job(title=title)), Track.STUDENT, title)

    def test_fulltime_titles(self):
        for title in ["Data Scientist", "Wissenschaftlicher Mitarbeiter", "Head of AI Engineering"]:
            self.assertIs(classify_track(job(title=title)), Track.FULLTIME, title)

    def test_body_only_counts_near_the_top(self):
        early = job(description="Wir suchen eine studentische Hilfskraft fuer unser Team.")
        self.assertIs(classify_track(early), Track.STUDENT)
        late = job(description=("x" * 700) + " Praktikum moeglich")
        self.assertIs(classify_track(late), Track.FULLTIME)

    def test_offer_type_from_bundesagentur(self):
        self.assertIs(
            classify_track(job(title="Analyst", extra={"angebotsart": "PRAKTIKUM"})), Track.STUDENT
        )


if __name__ == "__main__":
    unittest.main()
