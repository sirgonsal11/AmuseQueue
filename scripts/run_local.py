"""Local helper: run an app module with the settings from .env.

Usage: python scripts/run_local.py amusequeue.collector

Containers and AWS set real environment variables, so only your computer
needs this.
"""

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_env_file(path: Path) -> None:
    """Copy NAME=value lines into the environment. Variables already set win."""
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        name, equals, value = line.strip().partition("=")
        if equals and not name.startswith("#"):
            os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    load_env_file(ROOT / ".env")
    os.chdir(ROOT)  # so DATA_DIR=data means this project's data/ folder
    module = sys.argv.pop(1)
    runpy.run_module(module, run_name="__main__", alter_sys=True)
