#!/usr/bin/env bash
set -euo pipefail
uv run stepdown fix py_type_narrower/
uv run ruff check . --fix
uv run ruff format .
uv run ty check
uv run python scripts/sync_readme.py

# Ruff has no module-length rule: keep source modules navigable.
max_lines=1000
too_long=$(find py_type_narrower scripts tests -name '*.py' -print0 | xargs -0 wc -l | awk -v max="$max_lines" '$2 != "total" && $1 > max')
if [ -n "$too_long" ]; then
    echo "Modules over $max_lines lines:"
    echo "$too_long"
    exit 1
fi
