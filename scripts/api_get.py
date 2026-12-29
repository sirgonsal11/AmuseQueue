"""Local helper: GET a ThemeParks.wiki path using the key in .env.

Usage: python scripts/api_get.py /v1/destinations [output.json]
"""

import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://api.themeparks.wiki"


def read_key() -> str:
    for line in (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines():
        name, _, value = line.partition("=")
        if name.strip() == "THEMEPARKS_API_KEY" and value.strip():
            return value.strip().strip("\"'")
    sys.exit("THEMEPARKS_API_KEY is blank or missing in .env")


def get(path: str, params: dict | None = None) -> requests.Response:
    """GET a path. On HTTP 429, wait as long as the server asks, then retry."""
    headers = {"x-api-key": read_key()}
    while True:
        response = requests.get(BASE_URL + path, params=params, headers=headers, timeout=30)
        if response.status_code != 429:
            return response
        wait = int(response.headers.get("Retry-After", "60"))
        print(f"Rate limited, waiting {wait} seconds", file=sys.stderr)
        time.sleep(wait)


if __name__ == "__main__":
    response = get(sys.argv[1])
    print("HTTP", response.status_code)
    for name, value in response.headers.items():
        if "ratelimit" in name.lower():
            print(f"{name}: {value}")
    if response.ok and len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(response.json(), indent=1), encoding="utf-8")
        print("saved", sys.argv[2])
    else:
        print(response.text[:1500])
