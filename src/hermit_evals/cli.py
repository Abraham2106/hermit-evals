"""hermit-evals run / report."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hermit_evals.client import complete, redact, system_prompt, tool_payload
from hermit_evals.load import load_cases, load_menu, repo_root
from hermit_evals.report import load_jsonl_dir, write_report
from hermit_evals.score import reference_answer, score_case


def _safe(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")
    return cleaned or "model"


def _run(args: argparse.Namespace) -> int:
    if args.repeats < 1:
        print("repeats must be >= 1", file=sys.stderr)
        return 2
    if not args.dry_run and (not args.model or not args.base_url):
        print("A live run needs --model and --base-url. Use --dry-run to skip the model.", file=sys.stderr)
        return 2
    root = repo_root()
    cases = load_cases(root, args.set)
    menu = load_menu(root)
    model = args.model or "mock"
    runs = Path(args.runs_dir) if args.runs_dir else root / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = runs / f"{stamp}-{_safe(model)}-{args.set}.jsonl"
    prompt_line = cases[0]["context"]["clock"]["promptLine"]
    system = system_prompt(menu, prompt_line)
    tools = tool_payload(menu)
    expected_ids = [case["id"] for case in cases]
    seen: list[str] = []
    with path.open("w", encoding="utf-8") as handle:
        for repeat in range(args.repeats):
            seed = args.seed + repeat
            for case in cases:
                if args.dry_run:
                    choice, got_args, text = reference_answer(case)
                    raw: dict[str, Any] = {"dry_run": True, "text": text, "choice": choice, "args": got_args}
                else:
                    result = complete(
                        base_url=args.base_url,
                        model=model,
                        system=system,
                        user=case["prompt"],
                        tools=tools,
                        temperature=args.temperature,
                        seed=seed,
                        max_tokens=args.max_tokens,
                    )
                    choice = result["choice"]
                    got_args = result["args"]
                    raw = result["raw"]
                passed, reason = score_case(case, choice, got_args)
                row = {
                    "id": case["id"],
                    "set": case["set"],
                    "language": case["language"],
                    "family": case["family"],
                    "category": case["category"],
                    "model": model,
                    "repeat": repeat,
                    "seed": seed,
                    "temperature": args.temperature,
                    "dry_run": bool(args.dry_run),
                    "prompt": case["prompt"],
                    "got": {"choice": choice, "args": got_args},
                    "pass": passed,
                    "reason": reason,
                    "normalizeBeforeScore": case.get("normalizeBeforeScore"),
                    "normalizationApplied": False,
                    "raw": raw,
                }
                handle.write(redact(json.dumps(row, ensure_ascii=False)) + "\n")
                handle.flush()
                seen.append(case["id"])
    missing = [case_id for case_id in expected_ids if seen.count(case_id) != args.repeats]
    if missing:
        print(f"missing results for {missing[:5]}", file=sys.stderr)
        return 1
    rows = load_jsonl_dir(runs)
    markdown, table = write_report(rows, runs)
    print(f"recorded {len(seen)} trials in {path}")
    print(f"report {markdown}")
    print(f"csv {table}")
    return 0


def _report(args: argparse.Namespace) -> int:
    root = repo_root()
    runs = Path(args.runs_dir) if args.runs_dir else root / "runs"
    rows = load_jsonl_dir(runs)
    if not rows:
        print(f"no jsonl in {runs}", file=sys.stderr)
        return 1
    markdown, table = write_report(rows, runs)
    print(f"report {markdown}")
    print(f"csv {table}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hermit-evals")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Score core40, blind100, or both.")
    run.add_argument("--set", required=True, choices=["core40", "blind100", "all"])
    run.add_argument("--model", help="Model name sent to the server.")
    run.add_argument("--base-url", help="OpenAI-compatible base URL, with or without /v1.")
    run.add_argument("--repeats", type=int, default=1)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--max-tokens", type=int, default=512)
    run.add_argument("--dry-run", action="store_true", help="Score a reference answer. No network call.")
    run.add_argument("--runs-dir", help="Directory for JSONL and the report. Default: ./runs")
    run.set_defaults(func=_run)

    report = sub.add_parser("report", help="Rebuild the comparative report from JSONL already in the runs directory.")
    report.add_argument("--runs-dir")
    report.set_defaults(func=_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
