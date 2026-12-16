# Molab Notebooks for BotPsy-0.8B LoRA Feasibility

These marimo notebooks implement the staged workflow in `docs/lora-plan.md` for Molab's RTX PRO 6000 Blackwell (96 GB VRAM) runtime.

**For the two-arm evaluation only:** [04_official_ab.py](04_official_ab.py) uses [separate setup instructions](../docs/official-ab.md). It does not require training, vLLM, or bucket credentials.

## Execution Order

1. **`01_env_and_teachers.py` — Environment & Teacher/Decision Smoke Test**
   - Requires **vLLM 0.36.0+ nightly** so all three models run natively in vLLM (`Qwen4MoeForConditionalGeneration`, `Gemma4ForConditionalGeneration`, `NemotronForDecision`); fails fast in the preflight cell if `vllm < 0.36` or an architecture is missing.
   - Loads `Qwen/Qwen4-35B-A3B-FP8` (39.7 GB GPU weights + 20.5 GB N-gram table offloaded to host RAM, native NVFP4 KV cache, FP8 QSA indexer KV, `VLLM_USE_DEEP_GEMM=0`, text-only), `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`, and `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` natively in vLLM (using `NemotronDecisionPrompt` + `logprob_token_ids`) with sequential clean VRAM unload between stages (`CO_RESIDENT = False` default).
   - Includes `FAST_SMOKE = True` (2 bilingual prompts, `max_tokens=256`, end-to-end through JSONL/manifest save) for quick validation; flip to `False` for the full 20-prompt run + 12-shift cyclic-order stability check.
   - Writes gitignored artifacts to `outputs/nb1/smoke_labeled.jsonl` and `outputs/nb1/manifest.json`.

2. **`02_mini_training.py` — Mini LoRA Training, Mask Verification & GGUF Smoke Test**
   - Loads kept rows from `outputs/nb1/smoke_labeled.jsonl` (or falls back to a 12-row bilingual sample).
   - Renders the **stripped, byte-stable** student prompt (`enable_thinking=False`) and prints the token-level label mask verifying that only assistant action + args + EOS receive loss (empty `<think>\n\n</think>` masked to `-100`).
   - Attaches BF16 LoRA (`r=32, alpha=64, lr=2e-4`) across all 12 text linear modules including all 5 GDN projections (`in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj`) on `qvac/BotPsy-0.8B`, trains 16 steps, saves & reloads the adapter, generates on 3 prompts, and optionally tests BF16 merge -> `Q4_K_M` GGUF export.
   - Writes gitignored artifacts to `outputs/nb2/`.

3. **`03_lora_training.py` — Full BF16 LoRA Training, Optional GGUF/HF Export & Non-Inferiority Eval**
   - Loads train/val splits from local Parquet/JSONL or a private HF dataset repo (`HF_TOKEN` from env/Molab Secrets).
   - Uses the exact same stripped, byte-stable student rendering and assistant-only loss masking as NB2 (`enable_thinking=False`, auto-measured `max_seq_len` with zero truncation).
   - Trains BF16 LoRA (`r=32, alpha=64, lr=2e-4`, all 12 text linear modules including all 5 GDN projections, cosine + 5% warmup, effective batch 16–32, 2–3 epochs with early stop on val loss) across seeds `7, 42, 123`, with optional rank/LR sweep (`r ∈ {16, 32, 64}`, `lr ∈ {1e-4, 2e-4, 4e-4}`).
   - Saves adapters to `outputs/nb3/`, optionally merges BF16 -> `Q4_K_M` GGUF and pushes to a private HF model repo.
   - Runs in-process evaluation via `evals/baseline.py` (`B-full` vs `L-stripped` required; `B-stripped` and `L-full` optional switches) with `extractWhen` ON by default in `L-stripped` and Wilson 95% CIs against the proposed `-2.0 pt` non-inferiority margin.
   - *Note: The full 7,500-prompt labeling run is not part of these notebooks.*

## Molab Setup Notes

- **vLLM Nightly (required for NB1):** Molab does **not** auto-install PEP 723 headers on open. Install via either:
  - **Molab Packages panel** (cube icon in left sidebar): paste `--extra-index-url=https://wheels.vllm.ai/nightly --prerelease=allow --index-strategy=unsafe-best-match --torch-backend=auto vllm>=0.36.0.dev0 nvidia-cutlass-dsl[cu13]==4.8.0`, click **Add**, then **Menu → Restart kernel**.
  - **One-click button inside NB1:** click **Install / Repair vLLM Nightly + cutlass-dsl 4.8.0 (uv pip)** in the Preflight cell, then **Menu → Restart kernel**.

  This upgrades `torch` to `2.14.0` + `flashinfer-python` to `0.7.7` while keeping `transformers` in `>=5.18.0,<5.28.0` (`5.27.1` works as-is).
- **Other packages:** Install remaining dependencies from Molab's Package Panel. Each notebook lists its exact package versions in the top PEP 723 header and intro cell.
- **Secrets & `.env`:** All three notebooks declare `[tool.marimo.runtime] dotenv = [".env"]` in their script metadata and also read a local `.env` if present (never commit `.env`; it is gitignored). Put your credentials in Molab Secrets or a local `.env` next to the notebook:

```bash
HF_TOKEN=hf_...
# Option A (hf sync)
HF_BUCKET_URI=hf://buckets/<namespace>/<bucket>
# Option B (boto3 S3-compatible)
# HF_S3_ENDPOINT=https://<namespace>.s3.hf.co
# HF_S3_BUCKET=<bucket>
# AWS_ACCESS_KEY_ID=...
# AWS_SECRET_ACCESS_KEY=...
```

- **HF Storage Bucket Sync (optional):** All three notebooks support automatic sync of `outputs/` to a private Hugging Face Storage Bucket so artifacts persist across Molab's 12 h / 90 min idle session resets:
  - **Option A (`hf sync`):** set `HF_BUCKET_URI=hf://buckets/<namespace>/<bucket>` + `HF_TOKEN` in Molab Secrets.
  - **Option B (`boto3` S3-compatible):** install `boto3` from the Package Panel and set `HF_S3_ENDPOINT=https://<namespace>.s3.hf.co`, `HF_S3_BUCKET=<bucket>`, `AWS_ACCESS_KEY_ID`, and `AWS_SECRET_ACCESS_KEY` in Molab Secrets.
- **Outputs:** All model artifacts, JSONLs, and manifests write to `outputs/`, which is gitignored.
