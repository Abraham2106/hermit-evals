#!/usr/bin/env bash
# One-time, idempotent setup. Git cannot run this on clone.
set -euo pipefail
cd "$(dirname "$0")"

if command -v uv >/dev/null 2>&1; then
  uv sync --extra dev
else
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -e ".[dev]"
fi

.venv/bin/python evals/scripts/validate
.venv/bin/python -m pytest
.venv/bin/python -m hermit_evals run --dry-run --set all --runs-dir runs/setup-smoke
echo "setup ok"
