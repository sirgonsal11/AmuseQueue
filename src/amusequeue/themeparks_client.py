"""Calls to the ThemeParks.wiki API.

Each call returns the response body as bytes, exactly as the server sent it,
so the collector can save it untouched. Use json.loads to read it.
"""

import logging
import time

import requests

BASE_URL = "https://api.themeparks.wiki"
TIMEOUT_SECONDS = 30
MAX_ATTEMPTS = 4

log = logging.getLogger(__name__)


class ThemeParksError(Exception):
    """The API could not give us a good response."""


class ThemeParksClient:
    def __init__(self, api_key: str, session=None, sleep=time.sleep):
        # Tests pass a fake session and sleep, so they need no network or waiting.
        self.session = session or requests.Session()
        self.headers = {"x-api-key": api_key}
        self.sleep = sleep

    def get_live(self, park_id: str) -> bytes:
        return self._get(f"/v1/entity/{park_id}/live")

    def get_schedule(self, park_id: str, year: int | None = None, month: int | None = None) -> bytes:
        """Upcoming schedule, or one month if year and month are given."""
        path = f"/v1/entity/{park_id}/schedule"
        if year and month:
            path += f"/{year}/{month:02}"
        return self._get(path)

    def get_history(self, park_id: str, date: str) -> bytes:
        """Every recorded change on one park day, written as YYYY-MM-DD."""
        return self._get(f"/v1/entity/{park_id}/history", {"date": date})

    def _get(self, path: str, params: dict | None = None) -> bytes:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            delay = 2 ** (attempt - 1)  # backoff: 1, 2, then 4 seconds
            try:
                response = self.session.get(
                    BASE_URL + path,
                    params=params,
                    headers=self.headers,
                    timeout=TIMEOUT_SECONDS,
                )
            except (requests.ConnectionError, requests.Timeout) as error:
                problem = type(error).__name__
            else:
                if response.status_code == 200:
                    return response.content
                problem = f"HTTP {response.status_code}"
                if response.status_code == 429:
                    # Too many requests: the server says how long to wait.
                    delay = int(response.headers.get("Retry-After", delay))
                elif response.status_code < 500:
                    # A bad key or ID will not fix itself, so don't retry.
                    raise ThemeParksError(f"{problem} for {path}: {response.text[:200]}")

            if attempt < MAX_ATTEMPTS:
                log.warning("%s for %s, retrying in %s seconds", problem, path, delay)
                self.sleep(delay)

        raise ThemeParksError(f"{problem} for {path} after {MAX_ATTEMPTS} attempts")
