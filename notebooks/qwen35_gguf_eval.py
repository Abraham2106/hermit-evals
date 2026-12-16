# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.26.1",
#     "torch>=2.8",
#     "transformers==5.27.1",
#     "kernels>=0.19.1,<0.20",
#     "accelerate>=1.1.0",
#     "huggingface-hub>=0.26",
#     "pillow>=10.0.1",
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

    def run_eval_cmd(
        mo,
        root,
        script,
        extra_args,
        summary_stem,
        dataset_value,
        limit_value,
        torch_mod,
        *,
        require_cuda=True,
    ):
        if require_cuda and not torch_mod.cuda.is_available():
            return mo.callout(
                mo.md("CUDA is not available in this kernel. Attach the GPU in Configure Resources and restart."),
                kind="warn",
            )
        env = os.environ.copy()
        env.setdefault("HERMIT_USE_KERNELS", "0")
        env["PYTHONUNBUFFERED"] = "1"
        cmd = [
            sys.executable,
            script,
            "--set",
            dataset_value,
            "--device",
            "cuda" if require_cuda else "cpu",
            "--results-dir",
            "evals/results",
            *extra_args,
        ]
        if int(limit_value) > 0:
            cmd.extend(["--limit", str(int(limit_value))])
        code, tail = run_logged(cmd, cwd=root, env=env)
        summary_path = root / "evals" / "results" / f"{summary_stem}.summary.md"
        if code != 0:
            return mo.callout(
                mo.md(f"`{script}` failed (exit {code}). Last lines:\n\n```\n{tail}\n```"),
                kind="danger",
            )
        if not summary_path.is_file():
            return mo.callout(
                mo.md(f"`{script}` finished but `{summary_path.name}` is missing.\n\n```\n{tail}\n```"),
                kind="warn",
            )
        return mo.md(summary_path.read_text(encoding="utf-8"))

    return run_eval_cmd, run_logged


@app.cell
def _(mo):
    mo.vstack(
        [
            mo.md(
                """
                # Hermit Evals on Molab: 5 Model Runs (Baselines + BotPsy-0.8B LoRA GGUF)

                Run any of the five configurations below independently against the same 140 Hermit cases (`core40` + `blind100`), then press **Compare all completed runs** to build the unified comparison table:

                1. **`Qwen/Qwen3.5-0.8B` (base menu)** — menu prompt + JSON reply, thinking off.
                2. **`qvac/BotPsy-0.8B` (QVAC menu)** — same menu prompt for a direct comparison against base Qwen3.5.
                3. **`qvac/BotPsy-0.8B` + Hermit skills (full harness)** — native tool calling with Hermit's `menu` prompt (13 examples), two-phase thinking (256-token budget + 512-token answer), BotPsy's official sampling (`T=0.3`, `top_p=0.95`, `top_k=20`, `presence_penalty=1.5`, `seed=7`), plus optional Hermit router + `skill.normalize`.
                4. **`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`** — bidirectional decision model (choice-only, no tool arguments).
                5. **`BotPsy-0.8B` LoRA GGUF (`Q4_K_M`, stripped)** — our fine-tuned on-device GGUF (`botpsy-0.8b-hermit-lora-q4_k_m.gguf`, `510 MB`) evaluated via `llama-server` with the stripped prompt (`enable_thinking=False`) and automatically included in `evals/compare.py`.
                """
            ),
            mo.callout(
                mo.md(
                    "**Nota de alcance del LoRA (Button 5 — GGUF `Q4_K_M`):** "
                    "Este GGUF fue entrenado explícitamente para rechazar (`respond`) pagos, transferencias, SINPE, Venmo, Zelle y apps externas "
                    "porque están fuera del menú actual de Hermit. Debe reentrenarse incluyendo esos casos cuando se agreguen esas herramientas."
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
        "kernels": "kernels>=0.19.1,<0.20",
        "accelerate": "accelerate>=1.1.0",
        "huggingface_hub": "huggingface-hub>=0.26",
        "PIL": "pillow>=10.0.1",
    }
    _missing = [spec for module, spec in _needed.items() if importlib.util.find_spec(module) is None]
    if "transformers==5.27.1" not in _missing:
        import transformers as _tf_check

        if not hasattr(_tf_check, "Qwen3_5ForConditionalGeneration"):
            _missing.append("transformers==5.27.1")

    _install_err = None
    if _missing:
        _uv = shutil.which("uv")
        if _uv:
            _cmd = [_uv, "pip", "install", "--python", sys.executable, *_missing]
        elif importlib.util.find_spec("pip") is not None:
            _cmd = [sys.executable, "-m", "pip", "install", "-q", *_missing]
        else:
            _cmd = None
        if _cmd is None:
            _install_err = mo.callout(
                mo.md(f"Neither `uv` nor `pip` is available. Add these in the Packages panel: `{' '.join(_missing)}`"),
                kind="danger",
            )
        else:
            _code, _tail = run_logged(_cmd)
            if _code != 0:
                _install_err = mo.callout(
                    mo.md(f"Package install failed (exit {_code}).\n\n```\n{_tail}\n```"),
                    kind="danger",
                )
            else:
                importlib.invalidate_caches()

    mo.stop(_install_err is not None, _install_err)

    import torch
    import transformers

    _cuda = torch.cuda.is_available()
    mo.md(
        f"torch `{torch.__version__}` (CUDA build `{torch.version.cuda}`), "
        f"transformers `{transformers.__version__}`, "
        f"CUDA available: `{_cuda}`, device: `{torch.cuda.get_device_name(0) if _cuda else 'cpu'}`"
    )
    return (torch,)


@app.cell
def _(Path, mo, run_logged, shutil):
    if (Path("evals/baseline.py")).is_file():
        root = Path(".").resolve()
        _msg = f"Using local workspace repository at `{root}`."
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
    use_hermit_router = mo.ui.checkbox(value=True, label="Use Hermit router + normalize (Button 3)")
    gguf_bucket = mo.ui.text(
        value="hf://buckets/ABE2323/botpsy-0.8b-LoRA",
        label="GGUF HF Bucket URI (Button 5)",
        full_width=True,
    )
    gguf_local_path = mo.ui.text(
        value="",
        placeholder="Optional local .gguf path (leave empty to auto-sync from HF Bucket)",
        label="Local GGUF path (optional)",
        full_width=True,
    )
    gguf_normalize = mo.ui.checkbox(value=True, label="Apply temporal skill.normalize (Button 5)")
    mo.vstack(
        [
            mo.hstack([dataset, limit, use_hermit_router], align="end"),
            mo.hstack([gguf_bucket, gguf_local_path, gguf_normalize], align="end"),
        ]
    )
    return dataset, gguf_bucket, gguf_local_path, gguf_normalize, limit, use_hermit_router


@app.cell
def _(mo):
    run_qwen = mo.ui.run_button(label="1. Run Qwen/Qwen3.5-0.8B (base menu)")
    run_qwen
    return (run_qwen,)


@app.cell
def _(dataset, limit, mo, root, run_eval_cmd, run_qwen, torch):
    if not run_qwen.value:
        _out = mo.md("Idle — press **1. Run Qwen/Qwen3.5-0.8B (base menu)** to run.")
    else:
        _out = run_eval_cmd(
            mo,
            root,
            "evals/baseline.py",
            ["--model", "Qwen/Qwen3.5-0.8B", "--mode", "menu", "--run-name", "qwen3.5-0.8b_menu"],
            "qwen3.5-0.8b_menu",
            dataset.value,
            limit.value,
            torch,
        )
    _out
    return


@app.cell
def _(mo):
    run_botpsy = mo.ui.run_button(label="2. Run qvac/BotPsy-0.8B (QVAC menu)")
    run_botpsy
    return (run_botpsy,)


@app.cell
def _(dataset, limit, mo, root, run_botpsy, run_eval_cmd, torch):
    if not run_botpsy.value:
        _out = mo.md("Idle — press **2. Run qvac/BotPsy-0.8B (QVAC menu)** to run.")
    else:
        _out = run_eval_cmd(
            mo,
            root,
            "evals/baseline.py",
            ["--model", "qvac/BotPsy-0.8B", "--mode", "menu", "--run-name", "botpsy-0.8b_menu"],
            "botpsy-0.8b_menu",
            dataset.value,
            limit.value,
            torch,
        )
    _out
    return


@app.cell
def _(mo):
    run_botpsy_skills = mo.ui.run_button(label="3. Run qvac/BotPsy-0.8B + Hermit skills (full harness)")
    run_botpsy_skills
    return (run_botpsy_skills,)


@app.cell
def _(dataset, limit, mo, root, run_botpsy_skills, run_eval_cmd, torch, use_hermit_router):
    if not run_botpsy_skills.value:
        _out = mo.md("Idle — press **3. Run qvac/BotPsy-0.8B + Hermit skills (full harness)** to run.")
    else:
        _run_stem = "botpsy-0.8b_hermit-full" if use_hermit_router.value else "botpsy-0.8b_hermit-skills"
        _extra = [
            "--model",
            "qvac/BotPsy-0.8B",
            "--mode",
            "hermit_skills",
            "--run-name",
            _run_stem,
        ]
        if use_hermit_router.value:
            _extra.extend(["--router", "evals/data/routes.json", "--normalize"])
        else:
            _extra.append("--no-normalize")
        _out = run_eval_cmd(
            mo,
            root,
            "evals/baseline.py",
            _extra,
            _run_stem,
            dataset.value,
            limit.value,
            torch,
        )
    _out
    return


@app.cell
def _(mo):
    run_nemotron = mo.ui.run_button(label="4. Run NVIDIA Nemotron-3.5-Decision-8B-BF16 (choice-only)")
    run_nemotron
    return (run_nemotron,)


@app.cell
def _(dataset, limit, mo, root, run_eval_cmd, run_nemotron, torch):
    if not run_nemotron.value:
        _out = mo.md("Idle — press **4. Run NVIDIA Nemotron-3.5-Decision-8B-BF16 (choice-only)** to run.")
    else:
        _out = run_eval_cmd(
            mo,
            root,
            "evals/nemotron_decision.py",
            [
                "--model",
                "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16",
                "--run-name",
                "nemotron-3.5-decision-8b",
            ],
            "nemotron-3.5-decision-8b",
            dataset.value,
            limit.value,
            torch,
        )
    _out
    return


@app.cell
def _(mo):
    run_botpsy_gguf = mo.ui.run_button(label="5. Run BotPsy-0.8B LoRA GGUF (Q4_K_M, stripped)")
    run_botpsy_gguf
    return (run_botpsy_gguf,)


@app.cell
def _(
    dataset,
    gguf_bucket,
    gguf_local_path,
    gguf_normalize,
    limit,
    mo,
    root,
    run_botpsy_gguf,
    run_eval_cmd,
    torch,
):
    if not run_botpsy_gguf.value:
        _out = mo.md("Idle — press **5. Run BotPsy-0.8B LoRA GGUF (Q4_K_M, stripped)** to evaluate the quantized GGUF.")
    else:
        _run_stem = "botpsy-0.8b-lora_gguf-q4km"
        _extra = [
            "--hf-bucket",
            gguf_bucket.value.strip(),
            "--run-name",
            _run_stem,
            "--normalize" if gguf_normalize.value else "--no-normalize",
        ]
        if gguf_local_path.value.strip():
            _extra.extend(["--gguf", gguf_local_path.value.strip()])
        _out = run_eval_cmd(
            mo,
            root,
            "evals/botpsy_gguf_eval.py",
            _extra,
            _run_stem,
            dataset.value,
            limit.value,
            torch,
            require_cuda=True,
        )
    _out
    return


@app.cell
def _(mo):
    run_all_btn = mo.ui.run_button(label="6. Run ALL 5 models in parallel + Compare (one click)")
    run_all_btn
    return (run_all_btn,)


@app.cell
def _(
    dataset,
    gguf_bucket,
    gguf_local_path,
    gguf_normalize,
    limit,
    mo,
    root,
    run_all_btn,
    run_eval_cmd,
    run_logged,
    sys,
    torch,
    use_hermit_router,
):
    from concurrent.futures import ThreadPoolExecutor

    if not run_all_btn.value:
        _out = mo.md(
            "Idle — press **6. Run ALL 5 models in parallel + Compare (one click)** to run all 5 models simultaneously on GPU and build the final table."
        )
    elif not torch.cuda.is_available():
        _out = mo.callout(mo.md("CUDA is not available in this kernel."), kind="warn")
    else:
        _vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        _workers = 5 if _vram_gb >= 32.0 else 1
        print(
            f"Launching 5 runs with max_workers={_workers} (GPU VRAM: {_vram_gb:.1f} GB)...",
            flush=True,
        )

        _hermit_stem = "botpsy-0.8b_hermit-full" if use_hermit_router.value else "botpsy-0.8b_hermit-skills"
        _hermit_args = ["--model", "qvac/BotPsy-0.8B", "--mode", "hermit_skills", "--run-name", _hermit_stem]
        if use_hermit_router.value:
            _hermit_args.extend(["--router", "evals/data/routes.json", "--normalize"])
        else:
            _hermit_args.append("--no-normalize")

        _gguf_args = [
            "--hf-bucket",
            gguf_bucket.value.strip(),
            "--run-name",
            "botpsy-0.8b-lora_gguf-q4km",
            "--normalize" if gguf_normalize.value else "--no-normalize",
        ]
        if gguf_local_path.value.strip():
            _gguf_args.extend(["--gguf", gguf_local_path.value.strip()])

        _jobs = [
            ("1/5 Qwen3.5-0.8B (menu)", "evals/baseline.py", ["--model", "Qwen/Qwen3.5-0.8B", "--mode", "menu", "--run-name", "qwen3.5-0.8b_menu"], "qwen3.5-0.8b_menu"),
            ("2/5 BotPsy-0.8B (menu)", "evals/baseline.py", ["--model", "qvac/BotPsy-0.8B", "--mode", "menu", "--run-name", "botpsy-0.8b_menu"], "botpsy-0.8b_menu"),
            ("3/5 BotPsy-0.8B + Hermit skills", "evals/baseline.py", _hermit_args, _hermit_stem),
            ("4/5 Nemotron-3.5-Decision-8B", "evals/nemotron_decision.py", ["--model", "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16", "--run-name", "nemotron-3.5-decision-8b"], "nemotron-3.5-decision-8b"),
            ("5/5 BotPsy-0.8B LoRA GGUF (Q4_K_M, CUDA)", "evals/botpsy_gguf_eval.py", _gguf_args, "botpsy-0.8b-lora_gguf-q4km"),
        ]

        def _exec_job(job):
            label, script, extra, stem = job
            print(f"[START] {label}", flush=True)
            res = run_eval_cmd(mo, root, script, extra, stem, dataset.value, limit.value, torch, require_cuda=True)
            print(f"[DONE]  {label}", flush=True)
            return label, res

        with ThreadPoolExecutor(max_workers=_workers) as _pool:
            _results = list(_pool.map(_exec_job, _jobs))

        _sections = []
        for _label, _res in _results:
            _sections.append(mo.md(f"### {_label}"))
            _sections.append(_res)

        print("\n========== Building comparison table ==========", flush=True)
        _code, _tail = run_logged([sys.executable, "evals/compare.py", "--results-dir", "evals/results"], cwd=root)
        _cmp_path = root / "evals" / "results" / "comparison.md"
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
    compare_btn = mo.ui.run_button(label="Compare all completed runs")
    compare_btn
    return (compare_btn,)


@app.cell
def _(compare_btn, mo, root, run_logged, sys):
    if not compare_btn.value:
        _out = mo.md("Press **Compare all completed runs** after running one or more models above.")
    else:
        _code, _tail = run_logged(
            [sys.executable, "evals/compare.py", "--results-dir", "evals/results"],
            cwd=root,
        )
        _cmp_path = root / "evals" / "results" / "comparison.md"
        if _code != 0 or not _cmp_path.is_file():
            _out = mo.callout(mo.md(f"Comparison failed:\n\n```\n{_tail}\n```"), kind="warn")
        else:
            _out = mo.md(_cmp_path.read_text(encoding="utf-8"))
    _out
    return


@app.cell
def _(mo):
    upload = mo.ui.run_button(label="Upload results to a private Hugging Face dataset")
    upload
    return (upload,)


@app.cell
def _(mo, os, root, upload):
    if not upload.value:
        _upload_out = mo.md(
            "Upload is optional. Without `HF_TOKEN` and `HERMIT_EVALS_HF_REPO`, download the files under `evals/results/` before the session ends."
        )
    else:
        _token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        _repo_id = os.environ.get("HERMIT_EVALS_HF_REPO")
        _results = root / "evals" / "results"
        if not _token or not _repo_id:
            _upload_out = mo.callout(
                mo.md(
                    "Set `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) and `HERMIT_EVALS_HF_REPO` in the environment. Do not paste a token into a cell."
                ),
                kind="warn",
            )
        elif not any(_results.glob("*.jsonl")):
            _upload_out = mo.md("There are no results yet. Run at least one model first.")
        else:
            from huggingface_hub import HfApi

            _api = HfApi(token=_token)
            _api.create_repo(_repo_id, repo_type="dataset", private=True, exist_ok=True)
            _api.upload_folder(
                repo_id=_repo_id,
                repo_type="dataset",
                folder_path=str(_results),
                ignore_patterns=[".gitkeep"],
            )
            _upload_out = mo.md(f"Uploaded results to private dataset `{_repo_id}`.")
    _upload_out
    return


if __name__ == "__main__":
    app.run()
