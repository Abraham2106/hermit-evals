# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.26.1",
#     "torch>=2.8",
#     "transformers==5.27.1",
#     "kernels>=0.19.1,<0.20",
#     "accelerate>=1.1.0",
#     "huggingface_hub>=0.26",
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
        """Run a command, print every line in the cell console and return (code, tail).

        marimo does not show a subprocess's own stdout in the notebook, so a plain
        check_call fails with an empty error. This keeps the log visible.
        """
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
        for line in proc.stdout:
            print(line, end="")
            tail.append(line)
        return proc.wait(), "".join(tail)

    return (run_logged,)


@app.cell
def _(mo):
    mo.md("""
    # Hermit baseline: Qwen/Qwen3.5-0.8B

    Scores the base model (no LoRA) on the core 40 and the blind 100.

    Molab gives an RTX PRO 6000 Blackwell (96 GB), 4 CPU, 32 GB RAM, and a 12 hour session. The machine has no public IP. The notebook is public. Molab keeps only files you upload from the sidebar, so a result file left in the session disk disappears with the session.

    Molab installs the packages listed in the header of this file (PEP 723) with uv. `%pip` and `python -m pip` do not work there, so the cell below only installs what is still missing, with `uv pip`. The notebook then clones the public repo and runs `evals/baseline.py` in bf16 on CUDA. The Hugging Face token is read from the environment (`HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN`). It is never written into this notebook. Set `HERMIT_EVALS_HF_REPO` to a private dataset repo if you want the jsonl and the summary uploaded before the session ends.
    """)
    return


@app.cell
def _(importlib, mo, run_logged, shutil, sys):
    _needed = {
        "torch": "torch>=2.8",
        "transformers": "transformers==5.27.1",
        "kernels": "kernels>=0.19.1,<0.20",
        "accelerate": "accelerate>=1.1.0",
        "huggingface_hub": "huggingface_hub>=0.26",
        "PIL": "pillow>=10.0.1",
    }
    _missing = [spec for module, spec in _needed.items() if importlib.util.find_spec(module) is None]
    if _missing:
        _uv = shutil.which("uv")
        if _uv:
            _cmd = [_uv, "pip", "install", "--python", sys.executable, *_missing]
        elif importlib.util.find_spec("pip") is not None:
            _cmd = [sys.executable, "-m", "pip", "install", "-q", *_missing]
        else:
            _cmd = None
        if _cmd is None:
            mo.stop(
                True,
                mo.callout(
                    mo.md(f"Neither uv nor pip is available. Add these from the Packages panel: `{' '.join(_missing)}`"),
                    kind="danger",
                ),
            )
        _code, _tail = run_logged(_cmd)
        mo.stop(
            _code != 0,
            mo.callout(mo.md(f"Package install failed (exit {_code}).\n\n```\n{_tail}\n```"), kind="danger"),
        )
        importlib.invalidate_caches()

    import torch
    import transformers

    _cuda = torch.cuda.is_available()
    mo.md(
        f"torch {torch.__version__} (CUDA build {torch.version.cuda}), transformers {transformers.__version__}, "
        f"CUDA available {_cuda}, device {torch.cuda.get_device_name(0) if _cuda else 'cpu'}"
    )
    return (torch,)


@app.cell
def _(Path, mo, run_logged, shutil):
    root = Path("/tmp/hermit-evals")
    if not (root / "evals" / "data" / "core40.json").is_file():
        # A half-finished clone from an earlier run makes git clone fail.
        shutil.rmtree(root, ignore_errors=True)
        _code, _tail = run_logged(
            ["git", "clone", "--depth", "1", "https://github.com/Abraham2106/hermit-evals.git", root]
        )
        mo.stop(
            _code != 0,
            mo.callout(mo.md(f"git clone failed (exit {_code}).\n\n```\n{_tail}\n```"), kind="danger"),
        )
    return (root,)


@app.cell
def _(mo):
    run = mo.ui.run_button(label="Run baseline on GPU (bf16)")
    run
    return (run,)


@app.cell
def _(mo, os, root, run, run_logged, sys, torch):
    mo.stop(not run.value, mo.md("Press the button to score all 140 cases. Nothing has been generated yet."))
    mo.stop(
        not torch.cuda.is_available(),
        mo.callout(mo.md("CUDA is not available in this kernel. Attach the GPU in Configure Resources and restart."), kind="warn"),
    )
    _env = os.environ.copy()
    _env.setdefault("HERMIT_USE_KERNELS", "0")
    _env["PYTHONUNBUFFERED"] = "1"
    _code, _tail = run_logged(
        [sys.executable, "evals/baseline.py", "--set", "all", "--device", "cuda", "--results-dir", "evals/results"],
        cwd=root,
        env=_env,
    )
    _summary_path = root / "evals" / "results" / "Qwen_Qwen3.5-0.8B.summary.md"
    if _code != 0:
        _out = mo.callout(mo.md(f"baseline.py failed (exit {_code}). Last lines:\n\n```\n{_tail}\n```"), kind="danger")
    elif not _summary_path.is_file():
        _out = mo.callout(mo.md(f"baseline.py finished but `{_summary_path.name}` is missing.\n\n```\n{_tail}\n```"), kind="warn")
    else:
        _out = mo.md(_summary_path.read_text(encoding="utf-8"))
    _out
    return


@app.cell
def _(mo):
    upload = mo.ui.run_button(label="Upload results to a private Hugging Face dataset")
    upload
    return (upload,)


@app.cell
def _(mo, os, root, upload):
    mo.stop(
        not upload.value,
        mo.md(
            "Upload is optional. Without `HF_TOKEN` and `HERMIT_EVALS_HF_REPO`, download the files under `evals/results/` from the Molab sidebar before the session ends."
        ),
    )
    _token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    _repo_id = os.environ.get("HERMIT_EVALS_HF_REPO")
    mo.stop(
        not _token or not _repo_id,
        mo.md(
            "Set `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) and `HERMIT_EVALS_HF_REPO` in the environment. Do not paste the token into a cell. This notebook is public."
        ),
    )
    _results = root / "evals" / "results"
    mo.stop(
        not any(_results.glob("*.summary.md")),
        mo.md("There are no results yet. Run the baseline first."),
    )
    from huggingface_hub import HfApi

    _api = HfApi(token=_token)
    _api.create_repo(_repo_id, repo_type="dataset", private=True, exist_ok=True)
    _api.upload_folder(
        repo_id=_repo_id,
        repo_type="dataset",
        folder_path=str(_results),
        ignore_patterns=[".gitkeep"],
    )
    mo.md(f"Uploaded to private dataset `{_repo_id}`.")
    return


if __name__ == "__main__":
    app.run()
