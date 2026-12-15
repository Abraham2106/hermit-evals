import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(
        """
# Hermit baseline: Qwen/Qwen3.5-0.8B

Scores the base model (no LoRA) on the core 40 and the blind 100.

Molab gives an RTX PRO 6000 Blackwell (96 GB), 4 CPU, 32 GB RAM, and a 12 hour session. The machine has no public IP. The notebook is public. Molab keeps only files you upload from the sidebar, so a result file left in the session disk disappears with the session.

This notebook installs the Qwen3.5 dependencies, clones the public repo, and runs `evals/baseline.py` in bf16 on CUDA. The Hugging Face token is read from the environment (`HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN`). It is never written into this notebook. Set `HERMIT_EVALS_HF_REPO` to a private dataset repo if you want the jsonl and the summary uploaded before the session ends.
"""
    )
    return


@app.cell
def _(mo):
    import importlib.util
    import subprocess
    import sys

    packages = ["transformers==5.27.1", "kernels>=0.19.1,<0.20", "accelerate>=1.1.0", "huggingface_hub>=0.26", "pillow>=10.0.1"]
    missing_torch = importlib.util.find_spec("torch") is None
    if missing_torch:
        packages.insert(0, "torch")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])
    import torch

    status = mo.md(
        f"torch {torch.__version__}, CUDA {torch.cuda.is_available()}, device {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}"
    )
    return status, torch


@app.cell
def _():
    import subprocess
    from pathlib import Path

    root = Path("/tmp/hermit-evals")
    if not (root / "evals" / "data" / "core40.json").is_file():
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "https://github.com/Abraham2106/hermit-evals.git", str(root)]
        )
    root
    return (root,)


@app.cell
def _(mo):
    run = mo.ui.run_button(label="Run baseline on GPU (bf16)")
    run
    return (run,)


@app.cell
def _(mo, root, run, torch):
    import os
    import subprocess
    import sys

    if not run.value:
        output = mo.md("Press the button to score all 140 cases. Nothing has been generated yet.")
    elif not torch.cuda.is_available():
        output = mo.md("CUDA is not available in this kernel, so the GPU baseline did not start.")
    else:
        env = os.environ.copy()
        env["HERMIT_USE_KERNELS"] = env.get("HERMIT_USE_KERNELS", "0")
        subprocess.check_call(
            [sys.executable, "evals/baseline.py", "--set", "all", "--device", "cuda", "--results-dir", "evals/results"],
            cwd=root,
            env=env,
        )
        summary = (root / "evals" / "results" / "Qwen_Qwen3.5-0.8B.summary.md").read_text(encoding="utf-8")
        output = mo.md(summary)
    output
    return


@app.cell
def _(mo):
    upload = mo.ui.run_button(label="Upload results to a private Hugging Face dataset")
    upload
    return (upload,)


@app.cell
def _(mo, root, upload):
    import os

    if not upload.value:
        output = mo.md(
            "Upload is optional. Without `HF_TOKEN` and `HERMIT_EVALS_HF_REPO`, download the files under `evals/results/` from the Molab sidebar before the session ends."
        )
    else:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        repo_id = os.environ.get("HERMIT_EVALS_HF_REPO")
        if not token or not repo_id:
            output = mo.md(
                "Set `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) and `HERMIT_EVALS_HF_REPO` in the environment. Do not paste the token into a cell. This notebook is public."
            )
        else:
            from huggingface_hub import HfApi

            api = HfApi(token=token)
            api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
            api.upload_folder(
                repo_id=repo_id,
                repo_type="dataset",
                folder_path=str(root / "evals" / "results"),
                token=token,
                ignore_patterns=[".gitkeep"],
            )
            output = mo.md(f"Uploaded to private dataset `{repo_id}`.")
    output
    return


if __name__ == "__main__":
    app.run()
