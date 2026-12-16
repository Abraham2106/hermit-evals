#!/usr/bin/env python3
"""Compare all JSONL runs under evals/results/ on accuracy + Inference Engineering telemetry."""

from __future__ import annotations

import argparse
import json
import math
import sys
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


def _percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] + (s[c] - s[f]) * (k - f)


def _mean(vals: list[float]) -> float | None:
    return (sum(vals) / len(vals)) if vals else None


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    choice_ok = sum(1 for r in rows if r.get("choice_correct"))
    has_full = any(r.get("correct") is not None for r in rows)
    full_ok = sum(1 for r in rows if r.get("correct") is True) if has_full else None
    latencies = [float(r["latency_s"]) for r in rows if isinstance(r.get("latency_s"), (int, float))]
    gen_rows = [r for r in rows if isinstance(r.get("predicted_n"), (int, float)) and r["predicted_n"] > 0]
    return {
        "total": total,
        "choice_ok": choice_ok,
        "choice_acc": (choice_ok / total) if total else None,
        "full_ok": full_ok,
        "full_acc": (full_ok / total) if (has_full and total and full_ok is not None) else None,
        "mean_latency_s": _mean(latencies),
        "p50_latency_s": _percentile(latencies, 50),
        "p95_latency_s": _percentile(latencies, 95),
        "p99_latency_s": _percentile(latencies, 99),
        "mean_prompt_ms": _mean([float(r["prompt_ms"]) for r in gen_rows if isinstance(r.get("prompt_ms"), (int, float))]),
        "mean_gen_tokens": _mean([float(r["predicted_n"]) for r in gen_rows]),
        "mean_tpot_ms": _mean([float(r["tpot_ms"]) for r in gen_rows if isinstance(r.get("tpot_ms"), (int, float))]),
        "mean_decode_tok_s": _mean([float(r["decode_tok_s"]) for r in gen_rows if isinstance(r.get("decode_tok_s"), (int, float))]),
        "mean_kv_hit_pct": _mean([float(r["kv_cache_hit_pct"]) for r in gen_rows if isinstance(r.get("kv_cache_hit_pct"), (int, float))]),
    }


def _fmt_ms(sec: float | None) -> str:
    if sec is None:
        return "—"
    return f"{sec * 1000:.0f}ms" if sec < 1.0 else f"{sec:.2f}s"


def build_comparison(runs: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, Any], str]:
    summary: dict[str, Any] = {}
    for name, rows in runs.items():
        by_set = {s: _stats([r for r in rows if r.get("set") == s]) for s in ("core40", "blind100")}
        by_lang = {lang: _stats([r for r in rows if r.get("language") == lang]) for lang in ("en", "es")}
        families = sorted({r.get("family", "") for r in rows if r.get("family")})
        by_family = {fam: _stats([r for r in rows if r.get("family") == fam]) for fam in families}
        first = rows[0]
        summary[name] = {
            "model": first.get("model", name),
            "mode": first.get("mode", "menu"),
            "engine": first.get("engine", "PyTorch BF16"),
            "quant": first.get("quant", "BF16"),
            "sampling": first.get("sampling", "—"),
            "normalized": first.get("normalized", None),
            "total": _stats(rows),
            "core40": by_set["core40"],
            "blind100": by_set["blind100"],
            "en": by_lang["en"],
            "es": by_lang["es"],
            "by_family": by_family,
        }

    lines = [
        "# Hermit Evals Comparison (Apples-to-Apples Inference Engineering)",
        "",
        "Every run shares the same 140 cases (`core40` + `blind100`), executed **sequentially** (1 model loaded at a time for exclusive GPU HBM bandwidth).",
        "",
        "## 1. Accuracy (Choice & Full Action)",
        "",
        "| Run | Engine / Quant | Mode | core40 (Choice / Full) | blind100 (Choice / Full) | Total Choice | Total Full | EN | ES |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, block in summary.items():
        def cf(sub: dict[str, Any]) -> str:
            c = _pct(sub["choice_ok"], sub["total"])
            f = "—" if sub["full_ok"] is None else _pct(sub["full_ok"], sub["total"])
            return f"{c} / {f}"

        tot = block["total"]
        tot_full = "—" if tot["full_ok"] is None else _pct(tot["full_ok"], tot["total"])
        lines.append(
            f"| `{name}` | `{block['engine']}` (`{block['quant']}`) | `{block['mode']}` "
            f"| {cf(block['core40'])} | {cf(block['blind100'])} "
            f"| {_pct(tot['choice_ok'], tot['total'])} | {tot_full} "
            f"| {_pct(block['en']['choice_ok'], block['en']['total'])} "
            f"| {_pct(block['es']['choice_ok'], block['es']['total'])} |"
        )

    lines.extend(
        [
            "",
            "## 2. Inference Latency & Throughput Telemetry",
            "",
            "| Run | Sampling | Mean | p50 | p95 | p99 | Prefill (`prompt_ms`) | Decode (`tok/s`) | TPOT | Mean Gen Tok | KV Hit % |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, block in summary.items():
        t = block["total"]
        prefill = "—" if t["mean_prompt_ms"] is None else f"{t['mean_prompt_ms']:.1f}ms"
        dec = "—" if t["mean_decode_tok_s"] is None else f"{t['mean_decode_tok_s']:.1f}"
        tpot = "—" if t["mean_tpot_ms"] is None else f"{t['mean_tpot_ms']:.2f}ms"
        gen_tok = "—" if t["mean_gen_tokens"] is None else f"{t['mean_gen_tokens']:.1f}"
        kv_hit = "—" if t["mean_kv_hit_pct"] is None else f"{t['mean_kv_hit_pct']:.1f}%"
        lines.append(
            f"| `{name}` | `{block['sampling']}` "
            f"| {_fmt_ms(t['mean_latency_s'])} | {_fmt_ms(t['p50_latency_s'])} "
            f"| {_fmt_ms(t['p95_latency_s'])} | {_fmt_ms(t['p99_latency_s'])} "
            f"| {prefill} | {dec} | {tpot} | {gen_tok} | {kv_hit} |"
        )

    all_families = sorted({fam for block in summary.values() for fam in block["by_family"]})
    if all_families:
        lines.extend(
            [
                "",
                "## 3. Choice Accuracy by Family",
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
