"""Pass rates and a 95% interval from the standard error of the mean.

Quoted method: Anthropic, "A statistical approach to model evaluations"
(https://www.anthropic.com/research/statistical-approach-to-model-evals):
report the SEM from the central limit theorem, and a 95% interval as
mean ± 1.96 × SEM. Cluster standard errors when questions are not independent.

Inferred application here: each case is one cluster. Repeats of that case are
averaged first, so they do not shrink the interval. Questions in the same
family are still treated as independent, which the same note says can make
the interval too narrow. The Wilson interval is not used.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

HERMIT_NOISE = (
    "Quoted from Hermit docs/evals.md: a 40-task set carries about ±15 points of noise "
    "between versions of the harness. That is a caveat about harness changes, not this interval."
)
DEVIATION = (
    "This runner does not apply Hermit's skill.normalize (the date and contact rewrites in "
    "packages/skills/src/normalize.ts). It scores the model's arguments as returned. "
    "Upstream's default eval passes a fixed clock into runEval, which normalizes first, unless --raw is set."
)


def sem_interval(values: list[float]) -> tuple[float, float, float, float]:
    """Return mean, sem, low, high. low and high are clipped to [0, 1]."""
    n = len(values)
    if n == 0:
        return (0.0, 0.0, 0.0, 0.0)
    mean = sum(values) / n
    if n == 1:
        return (mean, 0.0, mean, mean)
    variance = sum((value - mean) ** 2 for value in values) / (n - 1)
    sem = math.sqrt(variance / n)
    half = 1.96 * sem
    return (mean, sem, max(0.0, mean - half), min(1.0, mean + half))


def _clusters(rows: list[dict[str, Any]]) -> list[float]:
    by_case: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_case[row["id"]].append(1.0 if row["pass"] else 0.0)
    return [sum(scores) / len(scores) for scores in by_case.values()]


def _rate_row(model: str, dataset: str, slice_name: str, slice_value: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    mean, sem, low, high = sem_interval(_clusters(rows))
    return {
        "model": model,
        "set": dataset,
        "slice": slice_name,
        "slice_value": slice_value,
        "passed": sum(1 for row in rows if row["pass"]),
        "total": len(rows),
        "cases": len({row["id"] for row in rows}),
        "pass_rate": mean,
        "sem": sem,
        "ci95_low": low,
        "ci95_high": high,
    }


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["model"], row["set"])].append(row)
    out: list[dict[str, Any]] = []
    for (model, dataset), group in sorted(grouped.items()):
        out.append(_rate_row(model, dataset, "all", "all", group))
        for language in sorted({row["language"] for row in group}):
            out.append(_rate_row(model, dataset, "language", language, [row for row in group if row["language"] == language]))
        for family in sorted({row["family"] for row in group}):
            out.append(_rate_row(model, dataset, "family", family, [row for row in group if row["family"] == family]))
    return out


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def render_markdown(rows: list[dict[str, Any]]) -> str:
    summary = summarize(rows)
    models = sorted({row["model"] for row in rows})
    lines = [
        "# Hermit eval report",
        "",
        DEVIATION,
        "",
        "The 95% interval is mean ± 1.96 × SEM, with repeats of one case averaged before the SEM. "
        "That follows the central-limit and clustered-error recommendations in Anthropic's "
        "\"A statistical approach to model evaluations\". Family members are still treated as "
        "independent, so an all-set interval can be too narrow.",
        "",
        HERMIT_NOISE,
        "",
        "Do not change prompts or the case files to chase blind100. Hermit published that set, "
        "so it no longer counts as blind. It is still the held-out report here. Iterate on core40. "
        "Read the failure table by language and family before changing anything.",
        "",
        f"Models in this directory: {', '.join(models) if models else '(none)'}.",
        "",
        "## Pass rate",
        "",
        "| Model | Set | Slice | Passed | Trials | Cases | Rate | SEM 95% |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in summary:
        label = "all" if row["slice"] == "all" else f"{row['slice']}={row['slice_value']}"
        interval = f"{_pct(row['ci95_low'])}–{_pct(row['ci95_high'])}"
        lines.append(
            f"| {row['model']} | {row['set']} | {label} | {row['passed']} | {row['total']} | {row['cases']} | {_pct(row['pass_rate'])} | {interval} |"
        )
    if len(models) >= 2:
        lines.extend(["", "## Comparison", "", "| Set | " + " | ".join(models) + " |", "| --- | " + " | ".join("---:" for _ in models) + " |"])
        for dataset in sorted({row["set"] for row in rows}):
            cells = []
            for model in models:
                match = next(
                    (row for row in summary if row["model"] == model and row["set"] == dataset and row["slice"] == "all"),
                    None,
                )
                cells.append(_pct(match["pass_rate"]) if match else "—")
            lines.append(f"| {dataset} | " + " | ".join(cells) + " |")
    else:
        lines.extend(["", "One model is recorded. Run another `--model` into this same directory, then `hermit-evals report`, for a side-by-side table.", ""])
    failures = [row for row in rows if not row["pass"]]
    lines.extend(["", "## Failures", ""])
    if not failures:
        lines.append("No failures in the recorded trials.")
    else:
        lines.extend(["| Model | Set | Id | Language | Family | Got | Reason |", "| --- | --- | --- | --- | --- | --- | --- |"])
        for row in failures:
            reason = (row.get("reason") or "").replace("|", "/")
            got = (row.get("got") or {}).get("choice", "")
            lines.append(
                f"| {row['model']} | {row['set']} | {row['id']} | {row['language']} | {row['family']} | {got} | {reason} |"
            )
    lines.append("")
    return "\n".join(lines)


def write_report(rows: list[dict[str, Any]], directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    markdown = directory / "report.md"
    table = directory / "report.csv"
    markdown.write_text(render_markdown(rows), encoding="utf-8")
    fieldnames = ["model", "set", "slice", "slice_value", "passed", "total", "cases", "pass_rate", "sem", "ci95_low", "ci95_high"]
    with table.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in summarize(rows):
            writer.writerow({key: row[key] for key in fieldnames})
    return markdown, table


def load_jsonl_dir(directory: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not directory.is_dir():
        return rows
    for path in sorted(directory.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            data = json.loads(line)
            if not isinstance(data, dict):
                raise SystemExit(f"{path} has a non-object row")
            rows.append(data)
    return rows
