"""scoreCase, ported from DojoCodingLabs/hermit packages/eval/src/score.ts.

Deviations live in README.md under "Runner deviations". This module does not
run skill.normalize. It scores the arguments it is given.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

ASK_MARK = re.compile(r"[?？¿]")
ASK_OPEN = re.compile(
    r"^(?:i need (?:to know|more)|could you|necesito|podr[ií]as|puedes)\b",
    re.IGNORECASE,
)
QUOTED = re.compile(r'"[^"]*"|“[^”]*”|«[^»]*»|\'[^\']*\'')


def canonical_json(value: Any) -> str:
    """Match packages/core/src/canonical.ts for the values these cases use."""
    if value is None or isinstance(value, (bool, str)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, int) and not isinstance(value, bool):
        return json.dumps(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TypeError("canonical_json: non-finite number")
        if value.is_integer():
            return json.dumps(int(value))
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ",".join(canonical_json(item) for item in value) + "]"
    if isinstance(value, dict):
        parts = [
            json.dumps(key, ensure_ascii=False) + ":" + canonical_json(value[key])
            for key in sorted(value)
        ]
        return "{" + ",".join(parts) + "}"
    raise TypeError(f"canonical_json: unsupported {type(value).__name__}")


def classify_text(text: str) -> str:
    """ask_user when the reply looks like a question; otherwise respond.

    Simplified from the native_tools branch of packages/model/src/port.ts.
    Quoted question marks do not count. This is not the full classifier.
    """
    raw = (text or "").strip()
    if not raw:
        return "respond"
    unquoted = QUOTED.sub("", raw)
    if ASK_MARK.search(unquoted) or ASK_OPEN.match(raw):
        return "ask_user"
    return "respond"


def score_case(case: dict[str, Any], choice: str, args: dict[str, Any] | None) -> tuple[bool, str | None]:
    """Return (pass, reason). Extra arguments are ignored.

    If the expected choice is respond, ask_user passes immediately, before
    argument checks. That is scoreCase's first branch, recorded here as
    expected.alsoAccepts.
    """
    expected = case["expected"]["choice"]
    also = case["expected"].get("alsoAccepts") or []
    if choice != expected:
        if choice in also:
            return True, None
        return False, f"choice: expected {expected}, got {choice}"
    got = args or {}
    for spec in case.get("arguments") or []:
        name = spec["name"]
        value = got.get(name, None)
        present = name in got
        if spec["match"] == "exact_canonical_json":
            if not present or canonical_json(value) != canonical_json(spec["value"]):
                return False, f"arg {name}: expected {json.dumps(spec['value'])}, got {json.dumps(value)}"
        elif spec["match"] == "contains_case_insensitive":
            needle = str(spec["value"])
            if not isinstance(value, str) or needle.lower() not in value.lower():
                return False, f"arg {name}: expected to contain {json.dumps(needle)}, got {json.dumps(value)}"
        else:
            return False, f"arg {name}: unknown match {spec['match']}"
    return True, None


def reference_answer(case: dict[str, Any]) -> tuple[str, dict[str, Any] | None, str]:
    """A known-passing first action for dry-run. Returns choice, args, visible text."""
    choice = case["expected"]["choice"]
    if choice == "respond":
        return "respond", None, "Okay."
    if choice == "ask_user":
        return "ask_user", None, "What should I use?"
    args: dict[str, Any] = {}
    for spec in case.get("arguments") or []:
        args[spec["name"]] = spec["value"]
    return choice, args, ""
