"""Locate the clone and load the checked-in test bank. Does not modify it."""

from __future__ import annotations

import json
import os
from pathlib import Path


def repo_root() -> Path:
    override = os.environ.get("HERMIT_EVALS_ROOT")
    if override:
        root = Path(override).resolve()
        if not (root / "evals" / "data" / "core40.json").is_file():
            raise SystemExit(f"HERMIT_EVALS_ROOT has no evals/data/core40.json: {root}")
        return root
    here = Path.cwd().resolve()
    for candidate in (here, *here.parents):
        if (candidate / "evals" / "data" / "core40.json").is_file():
            return candidate
    raise SystemExit("Run this from a clone of hermit-evals (evals/data/core40.json was not found).")


def load_cases(root: Path, which: str) -> list[dict]:
    names = {"core40": ["core40.json"], "blind100": ["blind100.json"], "all": ["core40.json", "blind100.json"]}
    if which not in names:
        raise SystemExit(f"unknown set {which}")
    cases: list[dict] = []
    for name in names[which]:
        path = root / "evals" / "data" / name
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise SystemExit(f"{path} is not a list")
        cases.extend(data)
    return cases


def load_menu(root: Path) -> dict:
    return json.loads((root / "evals" / "data" / "skills_menu.json").read_text(encoding="utf-8"))
