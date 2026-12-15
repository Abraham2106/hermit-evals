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

    return Path, deque, importlib, mo, os, shutil, subprocess, sys


@app.cell
def _(deque, subprocess):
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

    return (run_logged,)


@app.cell
def _(mo):
    mo.md("""
    # Hermit baseline: Qwen/Qwen3.5-0.8B

    Scores the base model (no LoRA) on the core 40 and the blind 100.

    Molab gives an RTX PRO 6000 Blackwell (96 GB), 4 CPU, 32 GB RAM, and a 12 hour session. The machine has no public IP. The notebook is public. Molab keeps only files you upload from the sidebar, so a result file left on the session disk disappears with the session.

    Molab installs the PEP 723 dependencies in this file's header with `uv`. The cell below only installs or upgrades packages that are still missing, clones or updates `Abraham2106/hermit-evals`, and runs `evals/baseline.py` in bf16 on CUDA. Set `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) and `HERMIT_EVALS_HF_REPO` in the environment to push results to a private Hugging Face dataset; never hardcode a token in the notebook.
    """)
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
    mo.md(f"Repository ready at `{root}`.")
    return (root,)


@app.cell
def _(mo):
    dataset = mo.ui.dropdown(options=["all", "core40", "blind100"], value="all", label="Set")
    limit = mo.ui.number(start=0, stop=140, step=1, value=0, label="Limit (0 = all)")
    run = mo.ui.run_button(label="Run baseline on GPU (bf16)")
    mo.hstack([dataset, limit, run], align="end")
    return dataset, limit, run


@app.cell
def _(dataset, limit, mo, os, root, run, run_logged, sys, torch):
    if not run.value:
        _run_out = mo.md("Choose a set and press **Run baseline on GPU (bf16)**. Nothing has been generated yet.")
    elif not torch.cuda.is_available():
        _run_out = mo.callout(
            mo.md("CUDA is not available in this kernel. Attach the GPU in Configure Resources and restart."),
            kind="warn",
        )
    else:
        _env = os.environ.copy()
        _env.setdefault("HERMIT_USE_KERNELS", "0")
        _env["PYTHONUNBUFFERED"] = "1"
        _cmd = [
            sys.executable,
            "evals/baseline.py",
            "--set",
            dataset.value,
            "--device",
            "cuda",
            "--results-dir",
            "evals/results",
        ]
        if int(limit.value) > 0:
            _cmd.extend(["--limit", str(int(limit.value))])
        _code, _tail = run_logged(_cmd, cwd=root, env=_env)
        _summary_path = root / "evals" / "results" / "Qwen_Qwen3.5-0.8B.summary.md"
        if _code != 0:
            _run_out = mo.callout(
                mo.md(f"`baseline.py` failed (exit {_code}). Last lines:\n\n```\n{_tail}\n```"),
                kind="danger",
            )
        elif not _summary_path.is_file():
            _run_out = mo.callout(
                mo.md(f"`baseline.py` finished but `{_summary_path.name}` is missing.\n\n```\n{_tail}\n```"),
                kind="warn",
            )
        else:
            _run_out = mo.md(_summary_path.read_text(encoding="utf-8"))
    _run_out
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
            "Upload is optional. Without `HF_TOKEN` and `HERMIT_EVALS_HF_REPO`, download the files under `/tmp/hermit-evals/evals/results/` before the session ends."
        )
    else:
        _token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        _repo_id = os.environ.get("HERMIT_EVALS_HF_REPO")
        _results = root / "evals" / "results"
        if not _token or not _repo_id:
            _upload_out = mo.callout(
                mo.md(
                    "Set `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) and `HERMIT_EVALS_HF_REPO` in the environment. Do not paste a token into a cell. This notebook is public."
                ),
                kind="warn",
            )
        elif not any(_results.glob("*.summary.md")):
            _upload_out = mo.md("There are no results yet. Run the baseline first.")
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
