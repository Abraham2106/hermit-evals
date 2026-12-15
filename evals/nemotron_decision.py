#!/usr/bin/env python3
"""Score nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 on the 140 Hermit cases.

Nemotron 3.5 Decision is a bidirectional decision model (not a generative tool caller).
It returns a choice and per-option probabilities in one forward pass, without generating
tool arguments. So this script grades `choice_correct` using Hermit's choice rule
(`respond` also accepts `ask_user`; `ask_user` and all 10 skills stay strict) and
records `correct: null` so comparison tables keep choice-only and full-action metrics separate.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"
INSTRUCTIONS = (
    "Choose the single best first action for Hermit, a personal assistant running on the user's phone. "
    "Pick one of the 10 skills when the user is asking for that action and gave the needed details; "
    "pick ask_user when the request is ambiguous or essential details are missing; "
    "pick respond when no tool is needed (plain chat) or the request is outside the menu (decline)."
)


def bank_root() -> Path:
    here = Path(__file__).resolve().parent
    if (here / "data" / "core40.json").is_file():
        return here
    raise SystemExit(f"evals bank not found next to {__file__}")


def load_bank(which: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = bank_root()
    names = {"core40": ["core40.json"], "blind100": ["blind100.json"], "all": ["core40.json", "blind100.json"]}
    if which not in names:
        raise SystemExit(f"unknown set {which}")
    cases: list[dict[str, Any]] = []
    for name in names[which]:
        cases.extend(json.loads((root / "data" / name).read_text(encoding="utf-8")))
    menu = json.loads((root / "data" / "skills_menu.json").read_text(encoding="utf-8"))
    return cases, menu


def build_criteria(menu: dict[str, Any]) -> dict[str, str]:
    criteria: dict[str, str] = {}
    for skill in menu["skills"]:
        criteria[skill["name"]] = skill["description"]
    criteria["respond"] = "Answer the user in plain words without calling any tool (plain chat, greetings, or declining requests outside the menu)."
    criteria["ask_user"] = "Ask the user a short clarifying question because essential information is missing or the request is ambiguous."
    return criteria


def build_request(case: dict[str, Any], criteria: dict[str, str]) -> dict[str, Any]:
    return {
        "state": {
            "user_message": case["prompt"],
            "language": case["language"],
            "now": case["context"]["clock"]["promptLine"],
        },
        "questions": {
            "action": {
                "type": "choice",
                "instructions": INSTRUCTIONS,
                "criteria": criteria,
            }
        },
    }


def score_choice(case: dict[str, Any], choice: str) -> tuple[bool, str | None]:
    expected = case["expected"]["choice"]
    also = case["expected"].get("alsoAccepts") or []
    if choice == expected or choice in also:
        return True, None
    return False, f"choice: expected {expected}, got {choice}"


def load_pipeline(model_id: str, device: str):
    import torch
    from transformers import pipeline

    dev = 0 if device == "cuda" else -1
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    return pipeline(
        "decision",
        model=model_id,
        trust_remote_code=True,
        device=dev,
        dtype=dtype,
    )


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)


def _rate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    choice_correct = sum(1 for row in rows if row["choice_correct"])
    return {
        "correct": None,
        "choice_correct": choice_correct,
        "total": total,
        "accuracy": None,
        "choice_accuracy": (choice_correct / total) if total else None,
    }


def summarize(rows: list[dict[str, Any]], model_id: str, run_name: str, wall_s: float, load_s: float) -> dict[str, Any]:
    by_set = {name: _rate([row for row in rows if row["set"] == name]) for name in ("core40", "blind100")}
    by_language: dict[str, Any] = {}
    for language in sorted({row["language"] for row in rows}):
        by_language[language] = _rate([row for row in rows if row["language"] == language])
    return {
        "run_name": run_name,
        "model": model_id,
        "mode": "decision",
        "wall_time_s": wall_s,
        "load_time_s": load_s,
        "core40": by_set["core40"],
        "blind100": by_set["blind100"],
        "total": _rate(rows),
        "by_language": by_language,
        "normalization_applied": False,
        "note": "Choice-only evaluation: Nemotron 3.5 Decision selects from the 12 actions and does not generate tool arguments.",
    }


def summary_markdown(summary: dict[str, Any]) -> str:
    def line(label: str, block: dict[str, Any]) -> str:
        choice_acc = block["choice_accuracy"]
        shown = "n/a" if choice_acc is None else f"{100 * choice_acc:.1f}%"
        return f"| {label} | {block['choice_correct']} | {shown} | — | {block['total']} |"

    lines = [
        f"# {summary['model']} (`decision`)",
        "",
        summary["note"],
        "",
        f"Wall time: {summary['wall_time_s']:.1f}s. Model load: {summary['load_time_s']:.1f}s.",
        "",
        "| Slice | Choice OK | Choice Acc | Full Acc | Total |",
        "| --- | ---: | ---: | ---: | ---: |",
        line("core40", summary["core40"]),
        line("blind100", summary["blind100"]),
        line("total", summary["total"]),
    ]
    for language, block in summary["by_language"].items():
        lines.append(line(f"language={language}", block))
    lines.append("")
    return "\n".join(lines)


def write_outputs(
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    results: Path,
    file_stem: str,
) -> tuple[Path, Path, Path]:
    results.mkdir(parents=True, exist_ok=True)
    jsonl = results / f"{file_stem}.jsonl"
    with jsonl.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary_json = results / f"{file_stem}.summary.json"
    summary_md = results / f"{file_stem}.summary.md"
    summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary_md.write_text(summary_markdown(summary), encoding="utf-8")
    return jsonl, summary_json, summary_md


def run(args: argparse.Namespace) -> int:
    cases, menu = load_bank(args.set)
    if args.limit is not None:
        cases = cases[: args.limit]
    criteria = build_criteria(menu)
    if len(criteria) != 12:
        print(f"expected 12 choices, got {len(criteria)}", file=sys.stderr)
        return 1
    file_stem = args.run_name or slug(args.model)
    if args.check:
        req = build_request(cases[0], criteria)
        assert req["questions"]["action"]["type"] == "choice"
        print(f"check ok mode=decision cases={len(cases)} choices={len(criteria)} first={cases[0]['id']}")
        return 0
    started = time.perf_counter()
    decide = load_pipeline(args.model, args.device)
    load_s = time.perf_counter() - started
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    jsonl = results_dir / f"{file_stem}.jsonl"
    rows: list[dict[str, Any]] = []
    with jsonl.open("w", encoding="utf-8") as handle:
        for case in cases:
            t0 = time.perf_counter()
            req = build_request(case, criteria)
            answers = decide(req)
            action = answers["action"]
            choice = str(action["choice"])
            probs = action.get("probabilities") or {}
            confidence = action.get("confidence")
            choice_correct, reason = score_choice(case, choice)
            row = {
                "run_name": file_stem,
                "model": args.model,
                "mode": "decision",
                "id": case["id"],
                "set": case["set"],
                "language": case["language"],
                "family": case["family"],
                "predicted_choice": choice,
                "parsed_args": None,
                "raw_output": json.dumps(action, ensure_ascii=False),
                "correct": None,
                "choice_correct": choice_correct,
                "confidence": confidence,
                "probabilities": probs,
                "latency_s": time.perf_counter() - t0,
                "reason": reason,
            }
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            print(
                f"[{len(rows)}/{len(cases)}] {case['id']} choice={choice} choice_ok={choice_correct} conf={confidence:.2f} {row['latency_s']:.2f}s"
                if isinstance(confidence, (int, float))
                else f"[{len(rows)}/{len(cases)}] {case['id']} choice={choice} choice_ok={choice_correct} {row['latency_s']:.2f}s",
                flush=True,
            )
    wall_s = time.perf_counter() - started
    summary = summarize(rows, args.model, file_stem, wall_s, load_s)
    jsonl, summary_json, summary_md = write_outputs(rows, summary, results_dir, file_stem)
    print(summary_markdown(summary))
    print(f"wrote {jsonl}")
    print(f"wrote {summary_json}")
    print(f"wrote {summary_md}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score NVIDIA Nemotron 3.5 Decision 8B on the Hermit cases (choice-only).")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--run-name", default="nemotron-3.5-decision-8b")
    parser.add_argument("--set", default="all", choices=["core40", "blind100", "all"])
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--results-dir", default=str(bank_root() / "results"))
    parser.add_argument("--check", action="store_true", help="Build one decision request and exit without loading the model.")
    args = parser.parse_args(argv)
    if args.device is None:
        try:
            import torch

            args.device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            args.device = "cpu"
    if args.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            print("CUDA was requested but is not available", file=sys.stderr)
            return 2
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
