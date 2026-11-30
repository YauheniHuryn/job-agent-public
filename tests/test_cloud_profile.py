"""PROFILE_TOML secret sync helper."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from jobagent.cloud_profile import sync_profile_toml


class TestSyncProfileToml(unittest.TestCase):
    def test_missing_file_raises(self):
        with self.assertRaises(RuntimeError) as ctx:
            sync_profile_toml(Path("/tmp/does-not-exist-profile.toml"), gh_bin="gh")
        self.assertIn("missing profile file", str(ctx.exception))

    def test_missing_gh_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.toml"
            path.write_text("x = 1\n", encoding="utf-8")
            with mock.patch("jobagent.cloud_profile.shutil.which", return_value=None):
                with self.assertRaises(RuntimeError) as ctx:
                    sync_profile_toml(path)
        self.assertIn("gh not found", str(ctx.exception))

    def test_runs_gh_secret_set_with_file_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.toml"
            body = b'locations = ["Berlin"]\n'
            path.write_bytes(body)
            with mock.patch("jobagent.cloud_profile.subprocess.run") as run:
                run.return_value = mock.Mock(returncode=0)
                message = sync_profile_toml(path, gh_bin="/usr/bin/gh")
        run.assert_called_once()
        args, kwargs = run.call_args
        self.assertEqual(args[0], ["/usr/bin/gh", "secret", "set", "PROFILE_TOML"])
        self.assertEqual(kwargs["input"], body)
        self.assertIn("PROFILE_TOML", message)
        self.assertIn("git push does not update", message)

    def test_gh_failure_surfaces_stderr(self):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.toml"
            path.write_text("x = 1\n", encoding="utf-8")
            err = subprocess.CalledProcessError(1, ["gh"], stderr=b"HTTP 401")
            with mock.patch("jobagent.cloud_profile.subprocess.run", side_effect=err):
                with self.assertRaises(RuntimeError) as ctx:
                    sync_profile_toml(path, gh_bin="gh")
        self.assertIn("401", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
