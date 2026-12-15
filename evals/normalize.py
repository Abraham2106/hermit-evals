"""Deterministic argument normalizers mirroring DojoCodingLabs/hermit@3b88b52 packages/skills/src/normalize.ts.

Uses precomputed per-case hints in evals/data/normalizer_hints.json (generated from upstream
extractWhen + normalizeReadMessages + normalizeReply + normalizeRemember with fixed clock
2026-11-11T21:00:00-06:00 America/Costa_Rica) so Molab runs stay 100% pure Python with zero drift.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

_PARTS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:T(\d{2}:\d{2}))?")
_WORD_SPLIT = re.compile(r"[^\w]+", re.UNICODE)
_TITLE_RE = re.compile(r"^(?:dra?|dr|don|mr|mrs|ms|sr|sra)\.?$")
_INSTRUCTION_RE = re.compile(
    r"^\s*(?:(?:por favor|porfa|please|pls)[,\s]+)?(?:d[ií]le|dec[ií]le|d[ií]gale|cont[eé]stale|contestale|"
    r"resp[oó]ndele|av[ií]sale|escr[ií]bele|m[aá]ndale|tell|text|message|reply to|answer|write)"
    r"(?:\s+(?:a\s+)?[^\s]+(?:\s+[^\s]+)?)?\s+(?:que|that|diciendo que|saying)\s+",
    re.IGNORECASE,
)
_REMEMBER_RE = re.compile(
    r"^\s*(?:(?:por favor|porfa|please|pls)[,\s]+)?(?:recuerda|record[aá]|acu[eé]rdate(?: de)?|acordate(?: de)?|"
    r"anota|apunta|guarda|guard[aá]|toma nota(?: de)?|ten en cuenta|remember|note|keep in mind|save|store|"
    r"write down|jot down)(?:\s+(?:esto|this))?\s*(?:que|that|:)?\s+",
    re.IGNORECASE,
)


def _fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn")


def _fold_words(text: str) -> list[str]:
    return [w for w in _WORD_SPLIT.split(_fold(text)) if len(w) >= 3]


def _parts(value: Any) -> tuple[str | None, str | None]:
    if not isinstance(value, str):
        return None, None
    m = _PARTS_RE.match(value)
    return (m.group(1), m.group(2)) if m else (None, None)


def _local_iso(date_s: str, time_s: str) -> str:
    return f"{date_s}T{time_s}:00"


def _next_day(date_s: str) -> str:
    d = _dt.date.fromisoformat(date_s) + _dt.timedelta(days=1)
    return d.isoformat()


def _add_hour(date_s: str, time_s: str) -> str:
    h, m = (int(x) for x in time_s.split(":"))
    if h < 23:
        return _local_iso(date_s, f"{h + 1:02d}:{m:02d}")
    return _local_iso(_next_day(date_s), f"00:{m:02d}")


def load_hints(path: Path | None = None) -> dict[str, dict[str, Any]]:
    target = path or (Path(__file__).resolve().parent / "data" / "normalizer_hints.json")
    if not target.is_file():
        return {}
    return json.loads(target.read_text(encoding="utf-8"))


def normalize_args(
    skill: str,
    args: dict[str, Any],
    user_text: str,
    hint: dict[str, Any] | None,
) -> dict[str, Any]:
    if not hint or not isinstance(args, dict):
        return args
    out = dict(args)

    if skill == "remind":
        w = hint.get("remind_when") or hint.get("when") or {}
        m_date, m_time = _parts(out.get("at"))
        at: str | None = None
        if w.get("at_iso"):
            at = w["at_iso"]
        elif w.get("date") and w.get("time"):
            chosen_date = m_date if (not w.get("named_day") and m_date and m_date > w["date"]) else w["date"]
            at = _local_iso(chosen_date, w["time"])
        elif w.get("named_day") and w.get("date") and m_time:
            at = _local_iso(w["date"], m_time)
        if at:
            out["at"] = at
        return out

    if skill == "calendar_add":
        w = hint.get("when") or {}
        ms_date, ms_time = _parts(out.get("start"))
        me_date, me_time = _parts(out.get("end"))
        date_s = w.get("date") or ms_date
        start_time = w.get("time") or ms_time
        if not date_s or not start_time:
            return out
        start = _local_iso(date_s, start_time)
        model_end = _local_iso(date_s if me_date == ms_date else me_date, me_time) if (me_date and me_time) else None
        end_date = _next_day(date_s) if w.get("end_next_day") else date_s
        if w.get("end_time"):
            end = _local_iso(end_date, w["end_time"])
        elif not w.get("time") and model_end and model_end > start:
            end = model_end
        else:
            end = _add_hour(date_s, start_time)
        out["start"] = start
        out["end"] = end
        return out

    if skill == "calendar_read":
        w = hint.get("when") or {}
        if w.get("named_day") and w.get("date"):
            out["from"] = _local_iso(w["date"], "00:00")
            out["to"] = f"{w['date']}T23:59:59"
        return out

    if skill == "reminder_cancel":
        w = hint.get("when") or {}
        if w.get("time"):
            out["which"] = user_text
        return out

    if skill == "read_messages":
        given = out.get("contact").strip() if isinstance(out.get("contact"), str) else ""
        if given:
            head = next((w for w in _fold(given).split() if len(w) > 1 and not _TITLE_RE.match(w)), "")
            if head and head in _fold(user_text):
                return out
            out.pop("contact", None)
        if hint.get("contact_from_user"):
            out["contact"] = hint["contact_from_user"]
        return out

    if skill == "reply_message":
        if not isinstance(out.get("text"), str):
            return out
        if hint.get("reply_from_user"):
            out["text"] = hint["reply_from_user"]
            return out
        cut = _INSTRUCTION_RE.sub("", out["text"])
        if cut != out["text"] and cut.strip():
            out["text"] = cut[0].upper() + cut[1:]
        return out

    if skill == "remember":
        if not isinstance(out.get("fact"), str):
            return out
        said = hint.get("remember_from_user")
        if said:
            theirs = set(_fold_words(said))
            mine = _fold_words(out["fact"])
            shared = sum(1 for w in mine if w in theirs)
            if mine and (shared / len(mine)) < 0.5:
                out["fact"] = said
                return out
        cut = _REMEMBER_RE.sub("", out["fact"])
        if cut != out["fact"] and len(cut.strip()) >= 3:
            out["fact"] = cut[0].upper() + cut[1:]
        return out

    return out
