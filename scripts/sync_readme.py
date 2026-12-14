"""Regenerate the README rules table and default `select` example from the rule registry.

Usage: `uv run python scripts/sync_readme.py [--check]`. With `--check`, exit 1 instead of
writing when the README is out of date.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

from py_type_narrower.registry import render_rules_table, render_select_example

logger = logging.getLogger("sync_readme")

README = Path(__file__).resolve().parent.parent / "README.md"
_TABLE_RE = re.compile(
    r"(<!-- rules-table:start[^\n]*-->\n).*?(\n<!-- rules-table:end -->)", re.DOTALL
)
_SELECT_RE = re.compile(r'^select = \["NT\d+"(?:, "NT\d+")*\]$', re.MULTILINE)


def main(argv: list[str] | None = None) -> int:
    """Rewrite (or check) the generated README sections."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail instead of writing")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    current = README.read_text(encoding="utf-8")
    updated = sync(current)
    if updated == current:
        return 0
    if args.check:
        logger.error("%s is out of date: run scripts/sync_readme.py", README.name)
        return 1
    README.write_text(updated, encoding="utf-8")
    logger.info("Updated %s", README.name)
    return 0


def sync(text: str) -> str:
    """Return README text with the generated sections replaced."""
    if not _TABLE_RE.search(text) or not _SELECT_RE.search(text):
        msg = "README generated-section markers not found"
        raise ValueError(msg)
    text = _TABLE_RE.sub(lambda m: m.group(1) + render_rules_table() + m.group(2), text)
    return _SELECT_RE.sub(lambda _: render_select_example(), text)


if __name__ == "__main__":
    sys.exit(main())
