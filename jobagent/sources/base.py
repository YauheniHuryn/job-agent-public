"""Shared HTTP plumbing for job sources."""

from __future__ import annotations

import logging
import time
from typing import Any, Protocol

import requests

from ..config import Profile
from ..models import Job

log = logging.getLogger(__name__)

USER_AGENT = "job-agent/0.1 (+https://github.com; personal job search bot)"


class JobSource(Protocol):
    name: str

    def available(self) -> bool: ...

    def fetch(self, profile: Profile) -> list[Job]: ...


class SourceUnavailable(RuntimeError):
    """Raised when a source has failed enough times that retrying is pointless."""


class HttpClient:
    """Small session wrapper with a fixed delay between calls and bounded retries.

    The delay matters for Bundesagentur, where one search of 50 results turns into
    50 follow-up detail requests.

    The circuit breaker matters more than it looks: without it, a morning with no
    network turns one scheduled run into minutes of retrying every query against
    a host that will not resolve.
    """

    def __init__(
        self,
        delay: float = 0.35,
        timeout: int = 25,
        retries: int = 3,
        max_consecutive_failures: int = 4,
    ) -> None:
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.delay = delay
        self.timeout = timeout
        self.retries = retries
        self.max_consecutive_failures = max_consecutive_failures
        self._last_call = 0.0
        self._consecutive_failures = 0
        # Last transport-level failure after retries. Cleared on any live HTTP answer.
        self.last_transport_error: str | None = None

    def get_json(self, url: str, **kwargs) -> Any | None:
        resp = self._exchange(url, **kwargs)
        if resp is None:
            return None
        try:
            return resp.json()
        except ValueError:
            log.warning("GET %s returned non-JSON body", url)
            return None

    def get_text(self, url: str, **kwargs) -> str | None:
        resp = self._exchange(url, **kwargs)
        if resp is None:
            return None
        return resp.text

    def _exchange(self, url: str, **kwargs) -> requests.Response | None:
        """GET until a real answer or the retries run out. 404 and other HTTP errors are None."""
        for attempt in range(self.retries):
            elapsed = time.monotonic() - self._last_call
            if elapsed < self.delay:
                time.sleep(self.delay - elapsed)
            self._last_call = time.monotonic()
            try:
                resp = self.session.get(url, timeout=self.timeout, **kwargs)
            except requests.RequestException as exc:
                # DNS and connection failures do not heal in a few seconds, so keep
                # the backoff short and let the breaker decide when to give up.
                log.warning("GET %s failed (%s), attempt %d", url, exc, attempt + 1)
                time.sleep(min(1.0 * (attempt + 1), 2.0))
                continue

            if resp.status_code in (429, 500, 502, 503, 504):
                wait = 2.0 * (attempt + 1)
                log.warning("GET %s returned %d, backing off %.1fs", url, resp.status_code, wait)
                time.sleep(wait)
                continue

            # Any real answer, including 404, means the host is alive.
            self._consecutive_failures = 0
            self.last_transport_error = None
            if resp.status_code == 404:
                return None
            if not resp.ok:
                log.warning("GET %s returned %d", url, resp.status_code)
                return None
            return resp

        self._consecutive_failures += 1
        self.last_transport_error = f"request failed after {self.retries} attempts: {url}"
        if self._consecutive_failures >= self.max_consecutive_failures:
            raise SourceUnavailable(
                f"{self._consecutive_failures} consecutive request failures, last was {url}"
            )
        return None
