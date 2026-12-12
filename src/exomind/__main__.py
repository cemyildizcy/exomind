"""Allow running ExoMind via `python -m exomind`."""

from __future__ import annotations

import sys

from exomind.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
