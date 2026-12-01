"""Chat-id discovery, including the failure modes that are easy to hit by hand."""

import contextlib
import io
import unittest
from unittest import mock

import requests
from jobagent.notify import telegram


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload or {}
        self.text = text

    def json(self):
        return self._payload


def _update(chat_id, **chat):
    return {"message": {"chat": {"id": chat_id, **chat}}}


class TestDiscoverChats(unittest.TestCase):
    def test_placeholder_token_gives_a_useful_404_message(self):
        """Pasting the URL with <TOKEN> still in it returns 404 from Telegram."""
        with mock.patch("requests.get", return_value=FakeResponse(404)):
            chats, error = telegram.discover_chats("<TOKEN>")
        self.assertEqual(chats, [])
        self.assertIn("404", error)
        self.assertIn("@BotFather", error)

    def test_unauthorized_token(self):
        with mock.patch("requests.get", return_value=FakeResponse(401)):
            _, error = telegram.discover_chats("123:bad")
        self.assertIn("unauthorized", error.lower())

    def test_no_messages_yet_returns_empty_without_error(self):
        payload = {"ok": True, "result": []}
        with mock.patch("requests.get", return_value=FakeResponse(payload=payload)):
            chats, error = telegram.discover_chats("123:good")
        self.assertEqual(chats, [])
        self.assertIsNone(error)

    def test_extracts_chat_id_and_label(self):
        payload = {
            "ok": True,
            "result": [_update(10001, username="alex", first_name="Alex")],
        }
        with mock.patch("requests.get", return_value=FakeResponse(payload=payload)):
            chats, error = telegram.discover_chats("123:good")
        self.assertIsNone(error)
        self.assertEqual(chats, [("10001", "alex")])

    def test_falls_back_to_name_when_no_username(self):
        payload = {"ok": True, "result": [_update(42, first_name="Alex", last_name="Example")]}
        with mock.patch("requests.get", return_value=FakeResponse(payload=payload)):
            chats, _ = telegram.discover_chats("123:good")
        self.assertEqual(chats, [("42", "Alex Example")])

    def test_duplicate_updates_collapse_to_one_chat(self):
        payload = {
            "ok": True,
            "result": [
                _update(42, username="a"),
                _update(42, username="a"),
                _update(7, title="Grp"),
            ],
        }
        with mock.patch("requests.get", return_value=FakeResponse(payload=payload)):
            chats, _ = telegram.discover_chats("123:good")
        self.assertEqual(len(chats), 2)

    def test_network_failure_is_reported_not_raised(self):
        with mock.patch("requests.get", side_effect=requests.ConnectionError("no dns")):
            chats, error = telegram.discover_chats("123:good")
        self.assertEqual(chats, [])
        self.assertIn("Could not reach Telegram", error)

    def test_api_level_error_is_surfaced(self):
        payload = {"ok": False, "description": "Unauthorized"}
        with mock.patch("requests.get", return_value=FakeResponse(payload=payload)):
            _, error = telegram.discover_chats("123:good")
        self.assertIn("Unauthorized", error)


class TestSendFallback(unittest.TestCase):
    def test_html_parse_error_is_resent_as_plain_text(self):
        secrets = mock.Mock(has_telegram=True, telegram_bot_token="t", telegram_chat_id="1")
        bad = FakeResponse(400, text='{"description":"can\'t parse entities: Unclosed start tag"}')
        good = FakeResponse(200, payload={"ok": True})
        with (
            mock.patch("jobagent.notify.telegram.load_secrets", return_value=secrets),
            mock.patch("requests.post", side_effect=[bad, good]) as post,
        ):
            ok = telegram.send('<b>1. 80</b> - <a href="https://example.org/1">Data Scientist</a>')
        self.assertTrue(ok)
        self.assertEqual(post.call_count, 2)
        second = post.call_args_list[1].kwargs["json"]
        self.assertNotIn("parse_mode", second)
        self.assertEqual(second["text"], "1. 80 - Data Scientist (https://example.org/1)")


class TestTelegramSetupCommand(unittest.TestCase):
    def run_cmd(self, write=False):
        from jobagent.cli import build_parser, cmd_telegram_setup

        argv = ["telegram-setup"] + (["--write"] if write else [])
        args = build_parser().parse_args(argv)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = cmd_telegram_setup(args)
        return code, out.getvalue()

    def test_missing_token_explains_the_botfather_steps(self):
        with mock.patch("jobagent.cli.load_secrets") as secrets:
            secrets.return_value.telegram_bot_token = None
            code, output = self.run_cmd()
        self.assertEqual(code, 2)
        self.assertIn("/newbot", output)

    def test_placeholder_token_is_caught_before_any_request(self):
        with (
            mock.patch("jobagent.cli.load_secrets") as secrets,
            mock.patch("requests.get") as get,
        ):
            secrets.return_value.telegram_bot_token = "<TOKEN>"
            code, output = self.run_cmd()
        self.assertEqual(code, 2)
        self.assertIn("placeholder", output)
        get.assert_not_called()

    def test_prints_chat_id_when_found(self):
        with (
            mock.patch("jobagent.cli.load_secrets") as secrets,
            mock.patch(
                "jobagent.cli.telegram.discover_chats",
                return_value=([("10001", "alex")], None),
            ),
        ):
            secrets.return_value.telegram_bot_token = "123:good"
            code, output = self.run_cmd()
        self.assertEqual(code, 0)
        self.assertIn("10001", output)
        self.assertIn("TELEGRAM_CHAT_ID=10001", output)

    def test_tells_you_to_message_the_bot_first(self):
        with (
            mock.patch("jobagent.cli.load_secrets") as secrets,
            mock.patch("jobagent.cli.telegram.discover_chats", return_value=([], None)),
        ):
            secrets.return_value.telegram_bot_token = "123:good"
            code, output = self.run_cmd()
        self.assertEqual(code, 2)
        self.assertIn("send your bot any message", output.lower())

    def test_write_flag_updates_env_in_place(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / ".env"
            env.write_text("OPENAI_API_KEY=sk-real\nTELEGRAM_CHAT_ID=\n", encoding="utf-8")
            with (
                mock.patch("jobagent.cli.ROOT", Path(tmp)),
                mock.patch("jobagent.cli.load_secrets") as secrets,
                mock.patch(
                    "jobagent.cli.telegram.discover_chats",
                    return_value=([("10001", "alex")], None),
                ),
            ):
                secrets.return_value.telegram_bot_token = "123:good"
                code, _ = self.run_cmd(write=True)

            self.assertEqual(code, 0)
            written = env.read_text(encoding="utf-8")
            self.assertIn("TELEGRAM_CHAT_ID=10001", written)
            # Other keys must survive untouched.
            self.assertIn("OPENAI_API_KEY=sk-real", written)
            self.assertEqual(written.count("TELEGRAM_CHAT_ID"), 1)


if __name__ == "__main__":
    unittest.main()
