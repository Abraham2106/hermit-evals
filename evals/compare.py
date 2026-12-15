#!/usr/bin/env python3
"""Compare all JSONL runs under evals/results/ on choice accuracy and full action accuracy."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def bank_root() -> Path:
    here = Path(__file__).resolve().parent
    if (here / "data" / "core40.json").is_file():
        return here
    raise SystemExit(f"evals bank not found next to {__file__}")


def load_runs(results_dir: Path) -> dict[str, list[dict[str, Any]]]:
    runs: dict[str, list[dict[str, Any]]] = {}
    if not results_dir.is_dir():
        return runs
    for path in sorted(results_dir.glob("*.jsonl")):
        rows: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        if rows:
            name = rows[0].get("run_name") or path.stem
            runs[name] = rows
    return runs


def _pct(num: int, den: int) -> str:
    return "—" if den == 0 else f"{100.0 * num / den:.1f}%"


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    choice_ok = sum(1 for r in rows if r.get("choice_correct"))
    has_full = any(r.get("correct") is not None for r in rows)
    full_ok = sum(1 for r in rows if r.get("correct") is True) if has_full else None
    latencies = [float(r["latency_s"]) for r in rows if isinstance(r.get("latency_s"), (int, float))]
    return {
        "total": total,
        "choice_ok": choice_ok,
        "choice_acc": (choice_ok / total) if total else None,
        "full_ok": full_ok,
        "full_acc": (full_ok / total) if (has_full and total and full_ok is not None) else None,
        "mean_latency_s": (sum(latencies) / len(latencies)) if latencies else None,
    }


def build_comparison(runs: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, Any], str]:
    summary: dict[str, Any] = {}
    for name, rows in runs.items():
        by_set = {s: _stats([r for r in rows if r.get("set") == s]) for s in ("core40", "blind100")}
        by_lang = {lang: _stats([r for r in rows if r.get("language") == lang]) for lang in ("en", "es")}
        families = sorted({r.get("family", "") for r in rows if r.get("family")})
        by_family = {fam: _stats([r for r in rows if r.get("family") == fam]) for fam in families}
        summary[name] = {
            "model": rows[0].get("model", name),
            "mode": rows[0].get("mode", "menu"),
            "total": _stats(rows),
            "core40": by_set["core40"],
            "blind100": by_set["blind100"],
            "en": by_lang["en"],
            "es": by_lang["es"],
            "by_family": by_family,
        }

    lines = [
        "# Hermit Evals Comparison",
        "",
        "Every run shares the same 140 cases (`core40` + `blind100`).",
        "- **Choice accuracy** is comparable across **all** models, including choice-only models like `NVIDIA-Nemotron-3.5-Decision-8B-BF16`.",
        "- **Full accuracy** requires both the right choice and valid arguments (`—` for choice-only models). Hermit's `skill.normalize` is not applied.",
        "",
        "## Choice accuracy (all models)",
        "",
        "| Run | Mode | core40 | blind100 | total | en | es | Mean latency |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, block in summary.items():
        lat = block["total"]["mean_latency_s"]
        lat_s = "—" if lat is None else f"{lat:.2f}s"
        lines.append(
            f"| `{name}` | `{block['mode']}` "
            f"| {_pct(block['core40']['choice_ok'], block['core40']['total'])} "
            f"| {_pct(block['blind100']['choice_ok'], block['blind100']['total'])} "
            f"| {_pct(block['total']['choice_ok'], block['total']['total'])} "
            f"| {_pct(block['en']['choice_ok'], block['en']['total'])} "
            f"| {_pct(block['es']['choice_ok'], block['es']['total'])} "
            f"| {lat_s} |"
        )

    lines.extend(
        [
            "",
            "## Full action accuracy (choice + arguments)",
            "",
            "| Run | Mode | core40 | blind100 | total | en | es |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, block in summary.items():
        def fmt_full(sub: dict[str, Any]) -> str:
            if sub["full_ok"] is None:
                return "—"
            return _pct(sub["full_ok"], sub["total"])

        lines.append(
            f"| `{name}` | `{block['mode']}` "
            f"| {fmt_full(block['core40'])} "
            f"| {fmt_full(block['blind100'])} "
            f"| {fmt_full(block['total'])} "
            f"| {fmt_full(block['en'])} "
            f"| {fmt_full(block['es'])} |"
        )

    all_families = sorted({fam for block in summary.values() for fam in block["by_family"]})
    if all_families:
        lines.extend(
            [
                "",
                "## Choice accuracy by family",
                "",
                "| Family | " + " | ".join(f"`{name}`" for name in summary) + " |",
                "| --- | " + " | ".join("---:" for _ in summary) + " |",
            ]
        )
        for fam in all_families:
            cells = []
            for block in summary.values():
                sub = block["by_family"].get(fam)
                cells.append(_pct(sub["choice_ok"], sub["total"]) if sub else "—")
            lines.append(f"| {fam} | " + " | ".join(cells) + " |")
    lines.append("")
    return summary, "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare JSONL runs in a results directory.")
    parser.add_argument("--results-dir", default=str(bank_root() / "results"))
    args = parser.parse_args(argv)
    results_dir = Path(args.results_dir)
    runs = load_runs(results_dir)
    if not runs:
        print(f"No .jsonl runs found in {results_dir}", file=sys.stderr)
        return 1
    summary, md = build_comparison(runs)
    md_path = results_dir / "comparison.md"
    json_path = results_dir / "comparison.json"
    md_path.write_text(md, encoding="utf-8")
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(md)
    print(f"wrote {md_path}")
    print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
