# Molab Notebooks for BotPsy-0.8B LoRA Feasibility

These marimo notebooks implement the staged workflow in `docs/lora-plan.md` for Molab's RTX PRO 6000 Blackwell (96 GB VRAM) runtime.

## Execution Order

1. **`01_env_and_teachers.py` — Environment & Teacher/Decision Smoke Test**
   - Verifies GPU, VRAM, CUDA, and installed packages (`torch`, `transformers`, `vllm`, `llama-cpp-python` / `llama.cpp`).
   - Loads `Qwen4-35B-A3B` (NVFP4, with FP8 and `llama-cpp-python` fallbacks), `NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` (vLLM, with `transformers` / `llama-cpp-python` fallbacks), and `NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` (`transformers` `pipeline("decision")`, accuracy mode), logging VRAM after each load.
   - Runs 20 fresh bilingual (`es-419` voseo + `en`) synthetic prompts covering all 12 Hermit actions with teacher thinking ON (traces discarded), Decision 12-way scoring, the `0.50`/`0.65` agreement rule, and a 12-shift cyclic-order stability check.
   - Writes gitignored artifacts to `outputs/nb1/smoke_labeled.jsonl` and `outputs/nb1/manifest.json`.

2. **`02_mini_training.py` — Mini LoRA Training, Mask Verification & GGUF Smoke Test**
   - Loads kept rows from `outputs/nb1/smoke_labeled.jsonl` (or falls back to a 12-row bilingual sample).
   - Renders the **stripped, byte-stable** student prompt (`enable_thinking=False`) and prints the token-level label mask verifying that only assistant action + args + EOS receive loss (empty `<think>\n\n</think>` masked to `-100`).
   - Attaches BF16 LoRA (`r=32, alpha=64, lr=2e-4`) across all 12 text linear modules including all 5 GDN projections (`in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj`) on `qvac/BotPsy-0.8B`, trains 16 steps, saves & reloads the adapter, generates on 3 prompts, and optionally tests BF16 merge -> `Q4_K_M` GGUF export.
   - Writes gitignored artifacts to `outputs/nb2/`.

3. **`03_lora_training.py` — Full LoRA Training & Evaluation *(Pending)***
   - Intentionally deferred until Notebooks 1 and 2 are validated on Molab's Blackwell GPU.

## Molab Setup Notes

- **Packages:** Install dependencies from Molab's Package Panel (do not use `pip install` inside cells). Each notebook lists its exact package versions in the top PEP 723 header and intro cell.
- **Secrets:** Set `HF_TOKEN` via Molab Secrets / environment variables only. Never paste tokens into notebook cells (Molab notebooks are public).
- **Outputs:** All model artifacts, JSONLs, and manifests write to `outputs/`, which is gitignored.
