"""CV loading without a PDF — the path GitHub Actions uses."""

import os
import unittest
from unittest import mock

from jobagent import cv


class TestCvTextFallback(unittest.TestCase):
    def test_env_var_used_when_no_pdf(self):
        with mock.patch.object(cv, "find_cv_pdf", return_value=None):
            with mock.patch.dict(os.environ, {"JOBAGENT_CV_TEXT": "  Python, SQL\n\n  "}):
                text = cv.cv_text(mock.Mock())
        self.assertEqual(text, "Python, SQL")

    def test_env_var_wins_over_repo_pdf(self):
        with mock.patch.object(cv, "find_cv_pdf", return_value=os.path.abspath("x.pdf")):
            with mock.patch.dict(os.environ, {"JOBAGENT_CV_TEXT": "from-env"}):
                text = cv.cv_text(mock.Mock())
        self.assertEqual(text, "from-env")

    def test_missing_everything_raises(self):
        with mock.patch.object(cv, "find_cv_pdf", return_value=None):
            with mock.patch.dict(os.environ, {"JOBAGENT_CV_TEXT": ""}, clear=False):
                with mock.patch.object(cv, "CV_TEXT_PATH") as path:
                    path.exists.return_value = False
                    with self.assertRaises(RuntimeError):
                        cv.cv_text(mock.Mock())
