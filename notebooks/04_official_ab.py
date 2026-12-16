# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.26.1", "gguf==0.19.0"]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import os
    import subprocess
    import sys
    import zipfile
    from pathlib import Path

    import marimo as mo

    return Path, json, mo, os, subprocess, sys, zipfile


@app.cell
def _(mo):
    mo.md("""
    # Hermit · Official desktop harness vs one-shot LoRA

    **140 first actions × two sequential Q4_K_M models.** Both use the same local
    llama-server CUDA binary, native chat/tools, seed, upstream clock and rubric.
    This is a system comparison, **not Android latency or a weight-only ablation**.

    1. Prepare the checkouts, Node 24, GGUFs and CUDA binary as described in
       `docs/official-ab.md`. On MoLab install `gguf==0.19.0` in Packages.
    2. Check sources on CPU. The preflight also verifies file hashes, quantization
       and the visible GPU. Neither step runs inference.
    3. Only **Run both** starts inference. Download the ZIP before closing MoLab.
       No files are uploaded, dependencies installed or models fetched by this notebook.
    """)
    return


@app.cell
def _(Path, mo, os):
    _candidates = [Path.cwd(), Path.cwd() / "hermit-evals", Path.cwd().parent]
    _repo = next((p for p in _candidates if (p / "evals/official_ab.py").is_file()), _candidates[1])
    repo = mo.ui.text(label="hermit-evals checkout", value=os.getenv("HERMIT_EVALS_ROOT", str(_repo)), full_width=True)
    hermit = mo.ui.text(label="Pinned upstream checkout", value=os.getenv("HERMIT_UPSTREAM", str(_repo.parent / "hermit")), full_width=True)
    binary = mo.ui.text(label="CUDA llama-server executable", value=os.getenv("LLAMA_SERVER", ""), full_width=True)
    base = mo.ui.text(label="Official BotPsy IMAT GGUF", value=os.getenv("HERMIT_BASE_GGUF", ""), full_width=True)
    lora = mo.ui.text(label="Merged LoRA GGUF", value=os.getenv("HERMIT_LORA_GGUF", ""), full_width=True)
    sha = mo.ui.text(label="Expected LoRA SHA-256", value=os.getenv("HERMIT_LORA_SHA256", ""), full_width=True)
    check = mo.ui.run_button(label="1 · Check 140 cases (CPU)")
    preflight = mo.ui.run_button(label="2 · Preflight")
    launch = mo.ui.run_button(label="3 · Run both (CUDA)")
    mo.vstack([repo, hermit, binary, base, lora, sha, mo.hstack([check, preflight, launch])])
    return base, binary, check, hermit, launch, lora, preflight, repo, sha


@app.cell
def _(Path, base, binary, check, hermit, launch, lora, mo, preflight, repo, sha, subprocess, sys):
    mo.stop(not (check.value or preflight.value or launch.value), mo.md("Idle. No GPU process started."))
    _mode = "--run" if launch.value else "--preflight" if preflight.value else "--dry-run"
    _root = Path(repo.value).expanduser().resolve()
    _script = _root / "evals" / "official_ab.py"
    mo.stop(not _script.is_file(), mo.md("Set the path to the checkout containing evals/official_ab.py."))
    _args = [sys.executable, "-u", str(_script), _mode, "--upstream", str(Path(hermit.value).expanduser().resolve())]
    if _mode != "--dry-run":
        for _flag, _field in [("--server", binary), ("--official", base), ("--lora", lora)]:
            _args.extend([_flag, str(Path(_field.value).expanduser().resolve())])
        _args.extend(["--lora-sha256", sha.value.strip()])
    _lines = []
    with subprocess.Popen(_args, cwd=_root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as _proc:
        for _line in _proc.stdout:
            _lines.append(_line)
            print(_line, end="", flush=True)
    _text = "".join(_lines)
    mo.stop(_proc.returncode != 0, mo.callout(mo.plain_text(_text[-3000:]), kind="danger"))
    archive = next((Path(s.removeprefix("EVIDENCE=")) for s in _text.splitlines() if s.startswith("EVIDENCE=")), None)
    mo.plain_text(_text) if archive is None else mo.md("Both arms finished. Review results below.")
    return (archive,)


@app.cell
def _(archive, json, mo, zipfile):
    mo.stop(archive is None)
    with zipfile.ZipFile(archive) as _z:
        _summary = json.loads(_z.read("summary.json"))
    _rows = []
    for _arm in ("official", "lora"):
        _t = _summary[_arm]["total"]
        _rows.append({
            "Arm": _arm, "N": _t["total"], "Choice": _t["choice_ok"], "Before normalize": _t["raw_full_ok"],
            "Full": _t["full_ok"], "Calls": _t["calls"],
            **{_key + " ms": round(_t[_key + "_latency_s"] * 1000, 1) for _key in ("mean", "p50", "p90", "p95", "p99")},
        })
    mo.vstack([
        mo.ui.table(_rows, selection=None),
        mo.md("**Paired case IDs** (normalized full action, official → LoRA)"),
        mo.plain_text(json.dumps(_summary["paired"], indent=2)),
        mo.download(data=archive.read_bytes(), filename=archive.name, label="Download evidence ZIP"),
    ])
    return


if __name__ == "__main__":
    app.run()
