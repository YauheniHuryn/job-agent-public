"""CV-based people roster: add, list, persist memory, leave cron toml alone."""

import os
import tempfile
import unittest
from pathlib import Path

from jobagent.brief import SearchBrief, concrete_skills
from jobagent.config import PROFILE_PATH
from jobagent.people import (
    add_from_cv,
    list_chats,
    list_people,
    load_person,
    new_chat,
    persist_session,
    session_from_record,
)


class TestPeopleStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["JOBAGENT_PEOPLE_DIR"] = self.tmp.name

    def tearDown(self):
        os.environ.pop("JOBAGENT_PEOPLE_DIR", None)
        self.tmp.cleanup()

    def test_two_people_stay_in_list_with_separate_memory(self):
        ada = add_from_cv(
            "Python Berlin Ada Lovelace",
            "ada.pdf",
            brief_extractor=lambda cv, msgs: SearchBrief(
                name="Ada Lovelace", home_city="Berlin"
            ),
            skill_extractor=lambda cv: ["Python"],
        )
        bob = add_from_cv(
            "SQL Hamburg Bob",
            "bob.pdf",
            brief_extractor=lambda cv, msgs: SearchBrief(name="Bob", home_city="Hamburg"),
            skill_extractor=lambda cv: ["SQL"],
        )
        names = [p.name for p in list_people()]
        self.assertEqual(names, ["Ada Lovelace", "Bob"])

        ada_session = session_from_record(load_person(ada.id))
        ada_session.messages = []
        persist_session(
            ada_session,
            [{"role": "user", "content": "hello ada"}],
        )
        bob_record = load_person(bob.id)
        self.assertEqual(bob_record.overlay.identity.name, "Bob")
        self.assertEqual(bob_record.overlay.experience.skills, ["SQL"])
        self.assertEqual(bob_record.log, [])

        ada_again = load_person(ada.id)
        self.assertEqual(ada_again.log[0]["content"], "hello ada")
        self.assertEqual(ada_again.overlay.identity.home_city, "Berlin")
        self.assertEqual(ada_again.overlay.experience.skills, ["Python"])
        self.assertNotEqual(ada.id, bob.id)

    def test_chat_edits_stay_out_of_the_person_profile(self):
        ada = add_from_cv(
            "Python Berlin Ada",
            "ada.pdf",
            brief_extractor=lambda cv, msgs: SearchBrief(name="Ada", home_city="Berlin"),
            skill_extractor=lambda cv: ["Python"],
        )
        first = session_from_record(load_person(ada.id))
        from jobagent.chat import apply_profile_edits, apply_scope

        apply_profile_edits(first, add_skills=["Tableau"], home_city="Leipzig", persist=True)
        apply_scope(first, locations=["Leipzig"], include_germany_wide=False, persist=True)
        first.scope.master_keywords = ["kubernetes"]
        persist_session(first, [])

        person = load_person(ada.id)
        self.assertEqual(person.overlay.identity.home_city, "Berlin")
        self.assertEqual(person.overlay.experience.skills, ["Python"])
        self.assertEqual(person.overlay.filters.master_keywords, [])
        self.assertEqual(person.scope.locations, ["Leipzig"])
        self.assertIn("Tableau", person.scope.skill_adds)
        self.assertEqual(person.scope.master_keywords, ["kubernetes"])

        new_chat(ada.id)
        second = load_person(ada.id)
        self.assertNotEqual(second.chat_id, person.chat_id)
        self.assertEqual(second.overlay.identity.home_city, "Berlin")
        self.assertEqual(second.overlay.experience.skills, ["Python"])
        self.assertEqual(second.scope.locations, ["Berlin"])
        self.assertEqual(second.scope.skill_adds, [])
        self.assertEqual(second.scope.master_keywords, [])
        self.assertEqual(len(list_chats(ada.id)), 2)
        first_again = load_person(ada.id, person.chat_id)
        self.assertEqual(first_again.scope.locations, ["Leipzig"])
        self.assertIn("Tableau", first_again.scope.skill_adds)

    def test_add_person_does_not_write_cron_profile(self):
        before = PROFILE_PATH.read_bytes() if PROFILE_PATH.exists() else None
        add_from_cv(
            "Python",
            "x.pdf",
            brief_extractor=lambda cv, msgs: SearchBrief(name="X"),
            skill_extractor=lambda cv: ["Python"],
        )
        after = PROFILE_PATH.read_bytes() if PROFILE_PATH.exists() else None
        self.assertEqual(before, after)

    def test_new_cv_does_not_keep_the_data_science_template(self):
        meta = add_from_cv(
            "Kellnerin in Berlin",
            "n.pdf",
            brief_extractor=lambda cv, msgs: SearchBrief(
                name="Natalia Franczak",
                home_city="Frankfurt (Oder)",
                degree="Cultural and Social Studies",
                fulltime_queries=["Kellnerin", "Cafe-Mitarbeiterin"],
                student_queries=["Werkstudent Service"],
            ),
            skill_extractor=lambda cv: ["Kundenbetreuung", "Motivation", "Verkauf"],
        )
        overlay = load_person(meta.id).overlay
        keywords = [item.lower() for item in overlay.filters.require_keyword_any]
        self.assertIn("kellnerin", keywords)
        self.assertNotIn("python", keywords)
        self.assertNotIn("data science", overlay.experience.focus.lower())
        self.assertEqual(overlay.experience.focus, "Kellnerin, Cafe-Mitarbeiterin")
        self.assertEqual(overlay.experience.skills, ["Kundenbetreuung", "Verkauf"])
        self.assertEqual(concrete_skills(["Motivation", "Teamarbeit"]), [])

    def test_unique_ids_for_same_name(self):
        first = add_from_cv(
            "A",
            "a.pdf",
            brief_extractor=lambda cv, msgs: SearchBrief(name="Ada"),
            skill_extractor=lambda cv: [],
        )
        second = add_from_cv(
            "B",
            "b.pdf",
            brief_extractor=lambda cv, msgs: SearchBrief(name="Ada"),
            skill_extractor=lambda cv: [],
        )
        self.assertEqual(first.id, "ada")
        self.assertEqual(second.id, "ada-2")
