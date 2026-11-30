"""Telegram delivery. Plain HTTP, no SDK."""

from __future__ import annotations

import logging
import re
import time

import requests

from ..config import load_secrets

log = logging.getLogger(__name__)

API = "https://api.telegram.org/bot{token}/sendMessage"
UPDATES_API = "https://api.telegram.org/bot{token}/getUpdates"
LIMIT = 4096


def discover_chats(token: str) -> tuple[list[tuple[str, str]], str | None]:
    """Find chat ids that have messaged this bot.

    Returns ([(chat_id, label)], error). Saves hand-assembling the getUpdates
    URL, where leaving the <TOKEN> placeholder in place is an easy mistake.
    """
    try:
        resp = requests.get(UPDATES_API.format(token=token), timeout=20)
    except requests.RequestException as exc:
        return [], f"Could not reach Telegram: {exc}"

    if resp.status_code == 404:
        return [], (
            "Telegram returned 404 Not Found, which means the bot token is wrong. "
            "Copy it again from @BotFather; it looks like 8123456789:AAH...xyz"
        )
    if resp.status_code == 401:
        return [], "Telegram rejected the token as unauthorized. Re-copy it from @BotFather."
    if not resp.ok:
        return [], f"Telegram returned HTTP {resp.status_code}: {resp.text[:200]}"

    payload = resp.json()
    if not payload.get("ok"):
        return [], f"Telegram error: {payload.get('description', 'unknown')}"

    found: dict[str, str] = {}
    for update in payload.get("result", []):
        message = update.get("message") or update.get("channel_post") or {}
        chat = message.get("chat") or {}
        chat_id = chat.get("id")
        if chat_id is None:
            continue
        label = (
            chat.get("username")
            or " ".join(filter(None, [chat.get("first_name"), chat.get("last_name")]))
            or chat.get("title")
            or chat.get("type", "chat")
        )
        found[str(chat_id)] = label
    return list(found.items()), None


def split_message(text: str, limit: int = LIMIT) -> list[str]:
    """Split on blank lines so a job entry is never cut in half.

    A block that is still too long is packed line by line. Only a single line
    longer than the limit is cut by character, which is the one case where an
    HTML tag can break.
    """
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    current = ""
    for block in text.split("\n\n"):
        if not block:
            continue
        if len(block) <= limit:
            candidate = f"{current}\n\n{block}" if current else block
            if len(candidate) <= limit:
                current = candidate
            else:
                chunks.append(current)
                current = block
            continue
        if current:
            chunks.append(current)
            current = ""
        for line in block.split("\n"):
            if len(line) > limit:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(_hard_split(line, limit))
                continue
            candidate = f"{current}\n{line}" if current else line
            if len(candidate) <= limit:
                current = candidate
            else:
                chunks.append(current)
                current = line
    if current:
        chunks.append(current)
    return chunks


def _hard_split(text: str, limit: int) -> list[str]:
    return [text[i : i + limit] for i in range(0, len(text), limit)]


def _plain(text: str) -> str:
    """Drop tags so a chunk Telegram refused as HTML can still be read."""
    text = re.sub(r'<a href="([^"]+)">([^<]*)</a>', r"\2 (\1)", text)
    return re.sub(r"<[^>]+>", "", text)


def send(text: str) -> bool:
    secrets = load_secrets()
    if not secrets.has_telegram:
        log.warning("Telegram not configured (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID), skipping")
        return False

    url = API.format(token=secrets.telegram_bot_token)
    ok = True
    for index, chunk in enumerate(split_message(text)):
        payload = {
            "chat_id": secrets.telegram_chat_id,
            "text": chunk,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        try:
            resp = requests.post(url, json=payload, timeout=20)
        except requests.RequestException as exc:
            log.error("Telegram send failed: %s", exc)
            return False
        if not resp.ok and "parse entities" in resp.text:
            log.warning("Telegram rejected HTML, resending this part as plain text")
            payload = {
                "chat_id": secrets.telegram_chat_id,
                "text": _plain(chunk),
                "disable_web_page_preview": True,
            }
            try:
                resp = requests.post(url, json=payload, timeout=20)
            except requests.RequestException as exc:
                log.error("Telegram send failed: %s", exc)
                return False
        if not resp.ok:
            log.error("Telegram returned %d: %s", resp.status_code, resp.text[:300])
            ok = False
        if index:
            time.sleep(0.4)  # stay clear of the per-chat rate limit
    return ok
