# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.26.1",
#     "torch>=2.8",
#     "transformers==5.27.1",
#     "huggingface-hub>=0.26",
#     "sentencepiece>=0.2",
#     "protobuf>=4.25",
#     "numpy>=1.26",
# ]
# [tool.marimo.runtime]
# dotenv = [".env"]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import importlib.util
    import os
    import shutil
    import subprocess
    import sys
    from collections import deque
    from pathlib import Path

    import marimo as mo

    for _cand in (Path(".env"), Path("../.env")):
        if _cand.is_file():
            for _line in _cand.read_text(encoding="utf-8").splitlines():
                _s = _line.strip()
                if not _s or _s.startswith("#") or "=" not in _s:
                    continue
                _k, _v = _s.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

    return Path, deque, importlib, mo, os, shutil, subprocess, sys


@app.cell
def _(deque, os, subprocess, sys):
    def run_logged(cmd, cwd=None, env=None, keep=80):
        """Run a command, stream stdout/stderr to the cell console, and clean up on interrupt."""
        tail = deque(maxlen=keep)
        proc = subprocess.Popen(
            [str(part) for part in cmd],
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                tail.append(line)
            return proc.wait(), "".join(tail)
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
            raise

    def run_bench_cmd(
        mo,
        root,
        extra_args,
        summary_stem,
        dataset_value,
        limit_value,
        warmup_value,
        cache_prompt_value,
        normalize_value,
        torch_mod,
    ):
        if not torch_mod.cuda.is_available():
            return mo.callout(
                mo.md("CUDA is not available in this kernel. Attach the GPU in Configure Resources and restart."),
                kind="warn",
            )
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        cmd = [
            sys.executable,
            "evals/gguf_bench.py",
            "--set",
            dataset_value,
            "--device",
            "cuda",
            "--warmup",
            str(int(warmup_value)),
            "--cache-prompt" if cache_prompt_value else "--no-cache-prompt",
            "--normalize" if normalize_value else "--no-normalize",
            "--results-dir",
            "evals/results_fair",
            *extra_args,
        ]
        if int(limit_value) > 0:
            cmd.extend(["--limit", str(int(limit_value))])
        code, tail = run_logged(cmd, cwd=root, env=env)
        summary_path = root / "evals" / "results_fair" / f"{summary_stem}.summary.md"
        if code != 0:
            return mo.callout(
                mo.md(f"`evals/gguf_bench.py` failed (exit {code}). Last lines:\n\n```\n{tail}\n```"),
                kind="danger",
            )
        if not summary_path.is_file():
            return mo.callout(
                mo.md(f"Finished but `{summary_path.name}` is missing.\n\n```\n{tail}\n```"),
                kind="warn",
            )
        return mo.md(summary_path.read_text(encoding="utf-8"))

    return run_bench_cmd, run_logged


@app.cell
def _(mo):
    mo.vstack(
        [
            mo.md(
                """
                # Hermit Apples-to-Apples Benchmark (`llama.cpp` CUDA `Q4_K_M`, Sequential)

                Controlled Inference Engineering comparison between **`qvac/BotPsy-0.8B` (base)** and **`BotPsy-0.8B LoRA`**, eliminating every prior confounder:

                - **Same engine:** `llama-server` CUDA (`-ngl 99 -fa on -c 4096 -np 1 --cache-type-k f16 --cache-type-v f16`).
                - **Same quantization:** `Q4_K_M` built with the exact same `llama.cpp` `convert_hf_to_gguf.py --no-mtp` + `llama-quantize Q4_K_M`.
                - **Sequential execution (1 model at a time):** Zero HBM bandwidth or CUDA SM contention.
                - **Identical warmup, KV prefix cache, and `skill.normalize` across all tool skills.**
                - **Full telemetry:** `p50 / p95 / p99` latency, `prompt_ms` (prefill), `decode tok/s`, `TPOT`, generated tokens, and KV prefix cache hit %.

                ### Tracks
                - **Track A (Weight-only A/B — Runs 1 vs 2):** `Base Q4_K_M` vs `LoRA Q4_K_M`, both `stripped` (`enable_thinking=False`, greedy `T=0.0`, no router).
                - **Track B (System-level A/B — Runs 3 vs 4):** `Base Q4_K_M + Hermit Full Harness` (menu + 2-phase thinking + router + rescue) vs `LoRA Q4_K_M + Stripped` (`T=0.3, pp=1.5`), on the **exact same `llama.cpp` `Q4_K_M` engine**.
                """
            ),
            mo.callout(
                mo.md(
                    "**Scope note (`BotPsy-0.8B LoRA`):** Trained to decline (`respond`) payments, SINPE, Venmo, Zelle, and external apps outside Hermit's current 10-skill menu. Retrain when those skills are added."
                ),
                kind="warn",
            ),
        ]
    )
    return


@app.cell
def _(importlib, mo, run_logged, shutil, sys):
    _needed = {
        "torch": "torch>=2.8",
        "transformers": "transformers==5.27.1",
        "huggingface_hub": "huggingface-hub>=0.26",
        "sentencepiece": "sentencepiece>=0.2",
        "google.protobuf": "protobuf>=4.25",
        "numpy": "numpy>=1.26",
    }
    _missing = [spec for module, spec in _needed.items() if importlib.util.find_spec(module) is None]

    _install_err = None
    if _missing:
        _uv = shutil.which("uv")
        _cmd = (
            [_uv, "pip", "install", "--python", sys.executable, *_missing]
            if _uv
            else ([sys.executable, "-m", "pip", "install", "-q", *_missing] if importlib.util.find_spec("pip") else None)
        )
        if _cmd is None:
            _install_err = mo.callout(mo.md(f"Install missing packages: `{' '.join(_missing)}`"), kind="danger")
        else:
            _code, _tail = run_logged(_cmd)
            if _code != 0:
                _install_err = mo.callout(mo.md(f"Package install failed:\n\n```\n{_tail}\n```"), kind="danger")
            else:
                importlib.invalidate_caches()

    mo.stop(_install_err is not None, _install_err)

    import torch
    import transformers

    _cuda = torch.cuda.is_available()
    mo.md(
        f"torch `{torch.__version__}`, transformers `{transformers.__version__}`, "
        f"CUDA: `{_cuda}`, GPU: `{torch.cuda.get_device_name(0) if _cuda else 'cpu'}`"
    )
    return (torch,)


@app.cell
def _(Path, mo, run_logged, shutil):
    if (Path("evals/gguf_bench.py")).is_file():
        root = Path(".").resolve()
        _msg = f"Using local repository at `{root}`."
    else:
        root = Path("/tmp/hermit-evals")
        if (root / ".git").is_dir():
            _code, _tail = run_logged(["git", "fetch", "--depth", "1", "origin", "main"], cwd=root)
            if _code == 0:
                _code, _tail = run_logged(["git", "reset", "--hard", "FETCH_HEAD"], cwd=root)
        else:
            shutil.rmtree(root, ignore_errors=True)
            _code, _tail = run_logged(
                ["git", "clone", "--depth", "1", "https://github.com/Abraham2106/hermit-evals.git", root]
            )
        mo.stop(
            _code != 0,
            mo.callout(mo.md(f"git sync failed (exit {_code}).\n\n```\n{_tail}\n```"), kind="danger"),
        )
        _msg = f"Repository synced at `{root}`."
    mo.md(_msg)
    return (root,)


@app.cell
def _(mo):
    dataset = mo.ui.dropdown(options=["all", "core40", "blind100"], value="all", label="Dataset")
    limit = mo.ui.number(start=0, stop=140, step=1, value=0, label="Limit (0 = all)")
    warmup = mo.ui.number(start=0, stop=20, step=1, value=5, label="Warmup reqs")
    cache_prompt = mo.ui.checkbox(value=True, label="KV prefix cache (cache_prompt)")
    apply_normalize = mo.ui.checkbox(value=True, label="Identical skill.normalize (all skills)")
    gguf_bucket = mo.ui.text(
        value="hf://buckets/ABE2323/botpsy-0.8b-LoRA",
        label="LoRA GGUF HF Bucket URI",
        full_width=True,
    )
    gguf_local_path = mo.ui.text(
        value="",
        placeholder="Optional local LoRA .gguf path",
        label="Local LoRA GGUF (optional)",
        full_width=True,
    )
    mo.vstack(
        [
            mo.hstack([dataset, limit, warmup, cache_prompt, apply_normalize], align="end"),
            mo.hstack([gguf_bucket, gguf_local_path], align="end"),
        ]
    )
    return apply_normalize, cache_prompt, dataset, gguf_bucket, gguf_local_path, limit, warmup


@app.cell
def _(mo):
    run_base_stripped = mo.ui.run_button(label="1. Track A — BotPsy-0.8B Base (Q4_K_M, stripped, T=0.0)")
    run_base_stripped
    return (run_base_stripped,)


@app.cell
def _(apply_normalize, cache_prompt, dataset, limit, mo, root, run_base_stripped, run_bench_cmd, torch, warmup):
    if not run_base_stripped.value:
        _out = mo.md("Idle — press **1** to run `BotPsy-0.8B Base (Q4_K_M, stripped, T=0.0)`.")
    else:
        _out = run_bench_cmd(
            mo,
            root,
            [
                "--hf-model",
                "qvac/BotPsy-0.8B",
                "--mode",
                "stripped",
                "--temperature",
                "0.0",
                "--presence-penalty",
                "0.0",
                "--run-name",
                "01_botpsy-base_q4km_stripped-greedy",
            ],
            "01_botpsy-base_q4km_stripped-greedy",
            dataset.value,
            limit.value,
            warmup.value,
            cache_prompt.value,
            apply_normalize.value,
            torch,
        )
    _out
    return


@app.cell
def _(mo):
    run_lora_stripped = mo.ui.run_button(label="2. Track A — BotPsy-0.8B LoRA (Q4_K_M, stripped, T=0.0)")
    run_lora_stripped
    return (run_lora_stripped,)


@app.cell
def _(
    apply_normalize,
    cache_prompt,
    dataset,
    gguf_bucket,
    gguf_local_path,
    limit,
    mo,
    root,
    run_bench_cmd,
    run_lora_stripped,
    torch,
    warmup,
):
    if not run_lora_stripped.value:
        _out = mo.md("Idle — press **2** to run `BotPsy-0.8B LoRA (Q4_K_M, stripped, T=0.0)`.")
    else:
        _extra = [
            "--hf-bucket",
            gguf_bucket.value.strip(),
            "--mode",
            "stripped",
            "--temperature",
            "0.0",
            "--presence-penalty",
            "0.0",
            "--run-name",
            "02_botpsy-lora_q4km_stripped-greedy",
        ]
        if gguf_local_path.value.strip():
            _extra.extend(["--gguf", gguf_local_path.value.strip()])
        _out = run_bench_cmd(
            mo,
            root,
            _extra,
            "02_botpsy-lora_q4km_stripped-greedy",
            dataset.value,
            limit.value,
            warmup.value,
            cache_prompt.value,
            apply_normalize.value,
            torch,
        )
    _out
    return


@app.cell
def _(mo):
    run_base_full = mo.ui.run_button(label="3. Track B — BotPsy-0.8B Base (Q4_K_M, Hermit Full Harness, T=0.3)")
    run_base_full
    return (run_base_full,)


@app.cell
def _(apply_normalize, cache_prompt, dataset, limit, mo, root, run_base_full, run_bench_cmd, torch, warmup):
    if not run_base_full.value:
        _out = mo.md("Idle — press **3** to run `BotPsy-0.8B Base (Q4_K_M, Hermit Full Harness, T=0.3, pp=1.5)`.")
    else:
        _out = run_bench_cmd(
            mo,
            root,
            [
                "--hf-model",
                "qvac/BotPsy-0.8B",
                "--mode",
                "hermit_full",
                "--temperature",
                "0.3",
                "--presence-penalty",
                "1.5",
                "--run-name",
                "03_botpsy-base_q4km_hermit-full",
            ],
            "03_botpsy-base_q4km_hermit-full",
            dataset.value,
            limit.value,
            warmup.value,
            cache_prompt.value,
            apply_normalize.value,
            torch,
        )
    _out
    return


@app.cell
def _(mo):
    run_lora_t03 = mo.ui.run_button(label="4. Track B — BotPsy-0.8B LoRA (Q4_K_M, stripped, T=0.3, pp=1.5)")
    run_lora_t03
    return (run_lora_t03,)


@app.cell
def _(
    apply_normalize,
    cache_prompt,
    dataset,
    gguf_bucket,
    gguf_local_path,
    limit,
    mo,
    root,
    run_bench_cmd,
    run_lora_t03,
    torch,
    warmup,
):
    if not run_lora_t03.value:
        _out = mo.md("Idle — press **4** to run `BotPsy-0.8B LoRA (Q4_K_M, stripped, T=0.3, pp=1.5)`.")
    else:
        _extra = [
            "--hf-bucket",
            gguf_bucket.value.strip(),
            "--mode",
            "stripped",
            "--temperature",
            "0.3",
            "--presence-penalty",
            "1.5",
            "--run-name",
            "04_botpsy-lora_q4km_stripped-t03",
        ]
        if gguf_local_path.value.strip():
            _extra.extend(["--gguf", gguf_local_path.value.strip()])
        _out = run_bench_cmd(
            mo,
            root,
            _extra,
            "04_botpsy-lora_q4km_stripped-t03",
            dataset.value,
            limit.value,
            warmup.value,
            cache_prompt.value,
            apply_normalize.value,
            torch,
        )
    _out
    return


@app.cell
def _(mo):
    run_all_seq = mo.ui.run_button(label="5. Run ALL 4 Apples-to-Apples Q4_K_M benchmarks SEQUENTIALLY + Compare")
    run_all_seq
    return (run_all_seq,)


@app.cell
def _(
    apply_normalize,
    cache_prompt,
    dataset,
    gguf_bucket,
    gguf_local_path,
    limit,
    mo,
    root,
    run_all_seq,
    run_bench_cmd,
    run_logged,
    sys,
    torch,
    warmup,
):
    if not run_all_seq.value:
        _out = mo.md(
            "Idle — press **5** to run all 4 `llama.cpp Q4_K_M` benchmarks **sequentially** (1 server at a time for exclusive GPU HBM bandwidth) and generate the unified comparison."
        )
    elif not torch.cuda.is_available():
        _out = mo.callout(mo.md("CUDA is not available in this kernel."), kind="warn")
    else:
        _lora_base = ["--hf-bucket", gguf_bucket.value.strip()]
        if gguf_local_path.value.strip():
            _lora_base.extend(["--gguf", gguf_local_path.value.strip()])

        _jobs = [
            (
                "1/4 Track A: BotPsy-0.8B Base (Q4_K_M, stripped, T=0.0)",
                ["--hf-model", "qvac/BotPsy-0.8B", "--mode", "stripped", "--temperature", "0.0", "--presence-penalty", "0.0", "--run-name", "01_botpsy-base_q4km_stripped-greedy"],
                "01_botpsy-base_q4km_stripped-greedy",
            ),
            (
                "2/4 Track A: BotPsy-0.8B LoRA (Q4_K_M, stripped, T=0.0)",
                [*_lora_base, "--mode", "stripped", "--temperature", "0.0", "--presence-penalty", "0.0", "--run-name", "02_botpsy-lora_q4km_stripped-greedy"],
                "02_botpsy-lora_q4km_stripped-greedy",
            ),
            (
                "3/4 Track B: BotPsy-0.8B Base (Q4_K_M, Hermit Full Harness, T=0.3)",
                ["--hf-model", "qvac/BotPsy-0.8B", "--mode", "hermit_full", "--temperature", "0.3", "--presence-penalty", "1.5", "--run-name", "03_botpsy-base_q4km_hermit-full"],
                "03_botpsy-base_q4km_hermit-full",
            ),
            (
                "4/4 Track B: BotPsy-0.8B LoRA (Q4_K_M, stripped, T=0.3)",
                [*_lora_base, "--mode", "stripped", "--temperature", "0.3", "--presence-penalty", "1.5", "--run-name", "04_botpsy-lora_q4km_stripped-t03"],
                "04_botpsy-lora_q4km_stripped-t03",
            ),
        ]

        _sections = []
        for _label, _extra, _stem in _jobs:
            print(f"\n========== [SEQUENTIAL] {_label} ==========", flush=True)
            _res = run_bench_cmd(
                mo,
                root,
                _extra,
                _stem,
                dataset.value,
                limit.value,
                warmup.value,
                cache_prompt.value,
                apply_normalize.value,
                torch,
            )
            _sections.append(mo.md(f"### {_label}"))
            _sections.append(_res)

        print("\n========== Building Apples-to-Apples Comparison ==========", flush=True)
        _code, _tail = run_logged(
            [sys.executable, "evals/compare.py", "--results-dir", "evals/results_fair"],
            cwd=root,
        )
        _cmp_path = root / "evals" / "results_fair" / "comparison.md"
        if _code == 0 and _cmp_path.is_file():
            _sections.append(mo.md("---"))
            _sections.append(mo.md(_cmp_path.read_text(encoding="utf-8")))
        else:
            _sections.append(mo.callout(mo.md(f"Comparison failed:\n\n```\n{_tail}\n```"), kind="warn"))
        _out = mo.vstack(_sections)
    _out
    return


@app.cell
def _(mo):
    compare_btn = mo.ui.run_button(label="Compare all completed Q4_K_M runs")
    compare_btn
    return (compare_btn,)


@app.cell
def _(compare_btn, mo, root, run_logged, sys):
    if not compare_btn.value:
        _out = mo.md("Press **Compare all completed Q4_K_M runs** to view the unified tables.")
    else:
        _code, _tail = run_logged(
            [sys.executable, "evals/compare.py", "--results-dir", "evals/results_fair"],
            cwd=root,
        )
        _cmp_path = root / "evals" / "results_fair" / "comparison.md"
        if _code != 0 or not _cmp_path.is_file():
            _out = mo.callout(mo.md(f"Comparison failed:\n\n```\n{_tail}\n```"), kind="warn")
        else:
            _out = mo.md(_cmp_path.read_text(encoding="utf-8"))
    _out
    return


if __name__ == "__main__":
    app.run()
