"""Sandbox entrypoint for predicted-crypto-week-02 (program/v1, Python 3.13, stdlib only).

The make.fun sandbox runs offline with env_secrets: false. This program does
exactly one thing: copy PREDICTED.json (the bind-by-receipt proof written by
bind.py, sitting next to this file in the repo, mounted at /bot in the
sandbox) to /output/PREDICTED.json. Live trading happens outside the sandbox
via bot.py on the entrant's own machine. No network, no secrets, no orders.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys


def find_source() -> Path | None:
    """Locate PREDICTED.json: MAKEFUN_BOT_DIR, then /bot, then beside this file."""
    candidates = []
    env_dir = os.environ.get("MAKEFUN_BOT_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(Path("/bot"))
    candidates.append(Path(__file__).resolve().parent)
    candidates.append(Path.cwd())
    seen: set[Path] = set()
    for directory in candidates:
        if directory in seen:
            continue
        seen.add(directory)
        src = directory / "PREDICTED.json"
        if src.is_file():
            return src
    return None


def main() -> int:
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    src = find_source()
    if src is None:
        print("PREDICTED.json not found next to main.py or in /bot", file=sys.stderr)
        return 1
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, output_dir / "PREDICTED.json")
    except OSError as exc:
        print(f"could not copy {src} to {output_dir}: {exc}", file=sys.stderr)
        return 1
    print(f"copied {src} -> {output_dir / 'PREDICTED.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
