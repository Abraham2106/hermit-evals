#!/usr/bin/env python3
"""Two sequential native-tool runs; no network installs or automatic inference."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import compare
import gguf_bench as bench

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
UPSTREAM = "3b88b52bbc66597297e994135f064ce606a80bc7"
BASE_SHA = "482db2dfdbc8ab7db3d3216fd8ef071d7381dd8547aff9933bc03312839d4d83"
SERVER_ARGS = ["--host", "127.0.0.1", "--jinja", "-np", "1", "-c", "8192",
               "-ngl", "99", "-fa", "on", "--cache-type-k", "f16", "--cache-type-v", "f16"]
ARMS = ("official", "lora")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def output(*cmd, cwd=None):
    return subprocess.check_output(cmd, cwd=cwd, text=True, stderr=subprocess.STDOUT).strip()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def check_sources(upstream):
    if output("git", "rev-parse", "HEAD", cwd=upstream) != UPSTREAM:
        raise ValueError(f"expected Hermit at {UPSTREAM}")
    if output("git", "status", "--porcelain", "--untracked-files=no", cwd=upstream):
        raise ValueError("upstream has tracked changes")
    node = output("node", "-v")
    if not node.startswith("v24.") or int(node.split(".")[1]) < 9:
        raise ValueError("expected Node >=24.9 <25")
    spec = dict(base_sha256=BASE_SHA, bank=bench.bl.load_bank("all")[0],
                tools=bench.STRIPPED_TOOLS, system=bench.STRIPPED_SYSTEM_STATIC)
    check = subprocess.run(["node", "--no-warnings", HERE / "upstream_arm.mjs", upstream, "check"],
                           input=json.dumps(spec), text=True, stdout=subprocess.PIPE, check=True)
    config = json.loads(check.stdout)
    sources = [HERE / name for name in ("official_ab.py", "upstream_arm.mjs", "compare.py",
               "baseline.py", "gguf_bench.py", "data/core40.json", "data/blind100.json", "data/skills_menu.json")]
    return spec, dict(node=node, python=sys.version, upstream=UPSTREAM, protocol=config,
                      evals_commit=output("git", "rev-parse", "HEAD", cwd=ROOT),
                      sources={str(p.relative_to(ROOT)): digest(p) for p in sources})


def check_weights(path, expected):
    from gguf import GGUFReader, LlamaFileType

    sha = digest(path)
    if sha != expected.lower():
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    reader = GGUFReader(str(path))
    if reader.fields["general.file_type"].contents() != LlamaFileType.MOSTLY_Q4_K_M:
        raise ValueError(f"not Q4_K_M: {path.name}")
    return dict(file=path.name, sha256=sha, bytes=path.stat().st_size,
                arch=reader.fields["general.architecture"].contents(), quant="Q4_K_M")


def preflight(args, manifest):
    for name in ("official", "lora", "server"):
        p = getattr(args, name)
        if not p or not p.is_file():
            raise ValueError(f"--{name} must be an existing local file")
    if not args.lora_sha256 or args.lora_sha256.lower() == BASE_SHA:
        raise ValueError("provide the distinct merged LoRA GGUF's trusted --lora-sha256")
    models = {"official": check_weights(args.official, BASE_SHA),
              "lora": check_weights(args.lora, args.lora_sha256)}
    if models["official"]["arch"] != models["lora"]["arch"]:
        raise ValueError("mismatched model architectures")
    # Respect the host's visible device selection, never select a hidden GPU.
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    if not gpu or gpu == "-1":
        raise ValueError("no visible CUDA device")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "HERMIT_SEED": "7"}
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(args.server.parent), env.get("LD_LIBRARY_PATH")]))
    info = output("nvidia-smi", "-i", gpu, "--query-gpu=uuid,name,driver_version,memory.total", "--format=csv,noheader")
    version = subprocess.check_output([args.server, "--version"], env=env, text=True, stderr=subprocess.STDOUT)
    manifest.update(models=models, gpu=info, cuda_visible_devices=gpu, seed=7,
                    server=dict(sha256=digest(args.server), version=version.strip(), args=SERVER_ARGS),
                    warmup="5 neutral one-token completions on each fresh server; native prefix cache",
                    timer="upstream runEval: pick, fill, skill.normalize and score; startup/warmup excluded")
    return env


@contextmanager
def server(binary, model, env, log_path):
    port = bench.find_free_port()
    endpoint = f"http://127.0.0.1:{port}"
    start = time.monotonic()
    with log_path.open("x") as log:
        proc = subprocess.Popen([binary, "-m", model, "--port", str(port), *SERVER_ARGS],
                                stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            bench.wait_for_server(endpoint, proc, timeout_s=180)
            startup = time.monotonic() - start
            logs = log_path.read_text(errors="replace")
            if "CUDA0" not in logs or not re.search(r"offloaded ([1-9]\d*)/\1 layers", logs):
                raise RuntimeError(f"full CUDA offload not confirmed; check {log_path.name}")
            for i in range(5):
                bench.complete_raw(endpoint, f"Warmup {i}", n_predict=1, temperature=0, top_p=1,
                                   top_k=1, presence_penalty=0, seed=7, stop=[], cache_prompt=True)
            yield endpoint, startup
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def run_arm(upstream, arm, url, trace, spec):
    subprocess.run(["node", "--no-warnings", HERE / "upstream_arm.mjs", upstream, arm, url, trace],
                   input=json.dumps(spec), env={**os.environ, "HERMIT_SEED": "7"}, text=True,
                   check=True, timeout=3600)


def completion_diagnostics(rows):
    """Sensitivity to final length limits, not a replacement for the native verdict."""
    reasons = [[t.get("finish_reason") or "unknown" for t in row["traces"]] for row in rows]
    counts = Counter(reason for case in reasons for reason in case)
    # Older traces lack raw reasons. Don't present an unobserved rate as zero.
    known = counts.keys() <= {"length", "stop", "tool_calls"}
    final = [row for row, case in zip(rows, reasons) if case and case[-1] == "length"]
    lost = sum(bool(row["correct"]) for row in final)
    return {
        "finish_reasons": dict(counts),
        "any_cut_cases": sum("length" in case for case in reasons) if known else None,
        "final_cut_cases": len(final) if known else None,
        "native_pass_with_final_cut": lost if known else None,
        "pass_without_final_cut": sum(bool(row["correct"]) for row in rows) - lost if known else None,
    }


def replay(directory):
    runs = compare.load_runs(directory)
    if set(runs) != set(ARMS):
        raise ValueError("expected exactly official and lora")
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    for arm in ARMS:
        trace = directory / f"{arm}.jsonl"
        if manifest["runs"][arm]["trace_sha256"] != digest(trace):
            raise ValueError(f"{arm}: trace hash differs from the manifest")
        if runs[arm][0].get("run_name") != arm:
            raise ValueError(f"{arm}: invalid run name")
    summary, md = compare.build_comparison(runs)
    verdicts = {}
    for arm, rows in runs.items():
        stats = summary[arm]["total"]
        if not all(isinstance(r.get("raw_correct"), bool) for r in rows):
            raise ValueError(f"{arm}: missing pre-normalization verdicts")
        stats["raw_full_ok"] = sum(r["raw_correct"] for r in rows)
        stats["normalization_rescues"] = [r["id"] for r in rows if not r["raw_correct"] and r["correct"]]
        stats["normalization_losses"] = [r["id"] for r in rows if r["raw_correct"] and not r["correct"]]
        stats["p90_latency_s"] = compare._percentile([r["latency_s"] for r in rows], 90)
        stats["calls"] = sum(r["calls"] for r in rows)
        stats.update(completion_diagnostics(rows))
        verdicts[arm] = {r["id"] for r in rows if r["correct"]}
    summary["paired"] = {"regressions": sorted(verdicts["official"] - verdicts["lora"]),
                         "improvements": sorted(verdicts["lora"] - verdicts["official"])}
    return summary, md


def run(args):
    spec, manifest = check_sources(args.upstream)
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return
    env = preflight(args, manifest)
    if not args.run:
        print(json.dumps(manifest, indent=2))
        return
    directory = args.out / datetime.now(timezone.utc).strftime("official-ab-%Y%m%dT%H%M%S.%fZ")
    directory.mkdir(parents=True, exist_ok=False)
    print("Evidence directory:", directory, flush=True)
    manifest["runs"] = {}
    write(directory / "manifest.json", manifest)
    for arm in ARMS:
        model = getattr(args, arm)
        with server(args.server, model, env, directory / f"{arm}.log") as (url, startup):
            run_arm(args.upstream, arm, url, directory / f"{arm}.jsonl", {**spec, "model": model.name})
        rows = compare.load_runs(directory)[arm]
        compare.validate_run(arm, rows)
        manifest["runs"][arm] = dict(startup_s=startup, full_cuda_offload_verified=True,
                                      trace_sha256=digest(directory / f"{arm}.jsonl"))
        write(directory / "manifest.json", manifest)
    summary, md = replay(directory)
    write(directory / "summary.json", summary)
    (directory / "comparison.md").write_text(md, encoding="utf-8")
    archive = Path(str(directory) + ".zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("manifest.json", "official.jsonl", "lora.jsonl", "summary.json", "comparison.md"):
            z.write(directory / name, name)
    print(md)
    print("EVIDENCE=" + str(archive.resolve()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="check upstream, imports and 140 cases; no GPU")
    mode.add_argument("--preflight", action="store_true", help="also check local GGUFs, binary and device")
    mode.add_argument("--run", action="store_true", help="validate then run official and LoRA sequentially")
    mode.add_argument("--replay", type=Path, help="recompute aggregates from recorded verdicts offline")
    p.add_argument("--upstream", type=Path, default=ROOT.parent / "hermit")
    p.add_argument("--official", type=Path)
    p.add_argument("--lora", type=Path)
    p.add_argument("--lora-sha256")
    p.add_argument("--server", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "outputs")
    args = p.parse_args()
    if args.replay:
        print(json.dumps(replay(args.replay)[0], indent=2))
        return
    if args.server:
        args.server = args.server.resolve()
    run(args)


if __name__ == "__main__":
    main()
