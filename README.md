# hermit-evals

**On-device first-action routing evaluation suite and BF16 LoRA → `Q4_K_M` GGUF distillation report for Hermit (`qvac/BotPsy-0.8B`).**

## Abstract

Running an on-device personal assistant on mobile hardware requires low-latency, schema-valid tool calling without relying on large cloud routers or long chain-of-thought prompts. Hermit's shipped full harness (`botpsy-0.8b_hermit-full`) achieves `91.4%` full action accuracy on the 140-case bilingual benchmark (`core40` + `blind100`), but relies on a 13-example menu system prompt, an external intent router, and two-phase thinking (`256` + `512` tokens), resulting in **`4.37 s`** mean latency per turn.

We distill that full harness into a single-pass BF16 LoRA on **`qvac/BotPsy-0.8B`** (a `0.87B` hybrid **Gated DeltaNet + Attention** model, `Qwen3_5ForConditionalGeneration`), adapting all 12 text-decoder linear projections (including all 5 `linear_attn` GDN layers) on a synthetic bilingual dataset filtered exclusively via **Nemotron-3.5-Decision-8B** rejection sampling (`1,913 / 2,040` exact-agreement samples; `0%` overlap with `evals/data/`). Merged and quantized to **`Q4_K_M` GGUF (`509.94 MB`)**, the resulting single-pass model (`enable_thinking=False`, stripped 4-line system prompt) achieves:

- **`99.3%` choice accuracy** (`100.0%` `core40`, `99.0%` `blind100`) — outperforming even the `10×` larger discriminative judge `NVIDIA-Nemotron-3.5-Decision-8B-BF16` (`97.1%`).
- **`98.6%` full action + argument exact match** (`100.0%` `core40`, `98.0%` `blind100`, `100.0%` schema validity, `100.0%` restraint) — **`+7.2 pts`** over `botpsy-0.8b_hermit-full` with **`0.0%` quantization degradation** relative to BF16.
- **`0.34 s` mean latency** (`12.8×` faster than `botpsy-0.8b_hermit-full` on the same GPU; `268.3 t/s` prefill / `84.8 t/s` decode on CPU via `llama.cpp`).

---

## 1. Benchmark Results (5 Models, 140 Bilingual Cases)

All five configurations were evaluated in parallel on the same 140-case bank (`core40`: 20 ES / 20 EN; `blind100`: 50 ES / 50 EN; 12-way action space: 10 skills + `respond` + `ask_user`) on an **NVIDIA RTX PRO 6000 Blackwell** (96 GB VRAM) via `notebooks/qwen35_gguf_eval.py`.

### 1.1 Choice Accuracy (All Models)

| Run | Mode | `core40` | `blind100` | Total | `en` | `es` | Mean Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`botpsy-0.8b-lora_gguf-q4km`** | **`gguf_stripped`** | **100.0%** | **99.0%** | **99.3%** | **100.0%** | **98.6%** | **0.34s** |
| `botpsy-0.8b_hermit-full` | `hermit_skills` | 95.0% | 90.0% | 91.4% | 87.1% | 95.7% | 4.37s |
| `botpsy-0.8b_menu` | `menu` | 47.5% | 42.0% | 43.6% | 44.3% | 42.9% | 0.90s |
| `nemotron-3.5-decision-8b` | `decision` | 92.5% | 99.0% | 97.1% | 95.7% | 98.6% | 0.15s |
| `qwen3.5-0.8b_menu` | `menu` | 65.0% | 56.0% | 58.6% | 57.1% | 60.0% | 0.80s |

### 1.2 Full Action Accuracy (Choice + Arguments)

| Run | Mode | `core40` | `blind100` | Total | `en` | `es` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`botpsy-0.8b-lora_gguf-q4km`** | **`gguf_stripped`** | **100.0%** | **98.0%** | **98.6%** | **100.0%** | **97.1%** |
| `botpsy-0.8b_hermit-full` | `hermit_skills` | 95.0% | 90.0% | 91.4% | 87.1% | 95.7% |
| `botpsy-0.8b_menu` | `menu` | 22.5% | 15.0% | 17.1% | 17.1% | 17.1% |
| `nemotron-3.5-decision-8b` | `decision` | — | — | — | — | — |
| `qwen3.5-0.8b_menu` | `menu` | 60.0% | 37.0% | 43.6% | 47.1% | 40.0% |

### 1.3 Choice Accuracy by Task Family

| Family | `botpsy-0.8b-lora_gguf-q4km` | `botpsy-0.8b_hermit-full` | `botpsy-0.8b_menu` | `nemotron-3.5-decision-8b` | `qwen3.5-0.8b_menu` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ask` | **100.0%** | 83.3% | 0.0% | 100.0% | 8.3% |
| `calendar` | **95.5%** | 95.5% | 81.8% | 100.0% | 86.4% |
| `chat` | **100.0%** | 100.0% | 83.3% | 100.0% | 100.0% |
| `decline` | **100.0%** | 85.7% | 57.1% | 100.0% | 78.6% |
| `memory` | **100.0%** | 90.6% | 59.4% | 100.0% | 62.5% |
| `messaging` | **100.0%** | 80.0% | 15.0% | 85.0% | 35.0% |
| `time` | **100.0%** | 100.0% | 10.7% | 96.4% | 42.9% |

**Systems observations:**
1. **Latency vs. accuracy frontier:** Eliminating the 13-example menu prompt and two-phase `<think>` decoding reduces mean turn latency by **`12.8×`** (`4.37 s → 0.34 s`) while simultaneously raising full action accuracy by **`+7.2 pts`**.
2. **Quantization resilience on hybrid GDN layers:** Converting the merged BF16 model to `Q4_K_M` (`509.94 MB`) preserved exact BF16 accuracy (`138 / 140` exact matches; only 2 residual errors, both in `calendar`: one colloquial title extraction `"pichanga"` and one `calendar_read` → `reminders_list` boundary case).
3. **Why base `menu` lags:** Without task-specific SFT, `0.8B` models struggle to separate `ask_user` (`0%`–`8.3%`) and `messaging` (`15%`–`35%`) from direct tool execution; encoding the decision boundary in the LoRA weights resolves all 6 non-calendar families to `100.0%`.

---

## 2. Research Process & Controlled Iteration Log

Work progressed through three gated engineering phases:

1. **Phase 1 — Judge Calibration (`notebooks/01_env_and_teachers.py`):** Validated `NVIDIA-Nemotron-3.5-Decision-8B-BF16` as a deterministic 12-way action scorer. Cyclic label-order permutation checks (`36 / 36` shifts, `0%` decision flips) confirmed order invariance, justifying its use as a single-model rejection-sampling filter without needing multi-teacher ensembles.
2. **Phase 2 — Architecture & Export Verification (`notebooks/02_mini_training.py`):** Verified BF16 LoRA adaptation on `Qwen3_5ForConditionalGeneration` (confirming exact parameter registration across all 5 `linear_attn` GDN projections) and resolved Qwen3.5 `llama.cpp` export constraints (`--no-mtp` required for `BotPsy-0.8B`; `-st --reasoning-budget 0` required to suppress reasoning tokens).
3. **Phase 3 — Data Scaling, Error-Driven Coverage & Rejection Sampling (`notebooks/03_lora_training.py`):**

| Stage | Dataset (`train / val`) | Best Seed | Val `eval_loss` | `core40` Full | `blind100` Choice / Full | Diagnostic Finding |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Baseline (`B-full`) | None (zero-shot harness) | — | — | `95.0%` | `90.0% / 90.0%` | Non-inferiority target: `>= 88.0%` (`-2.0 pt` margin) |
| Round 1 (200) | `160 / 40` | `7` | `0.4425` | `90.0%` | `78.0% / 77.0%` | Data-starved in `time` (8), `messaging` (8), `decline` (4) |
| Round 2 (1,800) | `1,440 / 360` | `42` | `0.1942` | `92.5%` | `86.0% / 86.0%` | `time` reached `100%`; `11/14` errors isolated to missing `read_messages`-before-reply rule (`8`) and out-of-scope `decline` (`3`) |
| **Round 3 (1,913 filtered)** | **`1,530 / 383`** | **`123`** | **`0.1039`** | **`100.0%`** | **`99.0% / 98.0%`** | Added 240 synthetic `messaging` + `decline` rows; filtered strictly by Decision-8B (`1,913 / 2,040` = `93.8%` exact top-1 agreement) |

### Data Hygiene & Methodological Transparency
- **Zero prompt leakage:** Exact normalized string-overlap checks against `evals/data/{core40,blind100}.json` confirmed `0` shared prompts across all `2,040` synthetic training candidates.
- **Dev-set caveat:** Because Round 2's failure analysis on `blind100` informed the 240-row specification-coverage augmentation (closing two documented rules from `evals/data/skills_menu.json`), `blind100` should be treated as a **development/validation benchmark** rather than an untouched blind test (consistent with upstream Hermit's own caveat that the public `blind100` is dev data).

---

## 3. Training & Quantization Recipe

| Component | Specification |
| --- | --- |
| **Student Backbone** | `qvac/BotPsy-0.8B` (`Qwen3_5ForConditionalGeneration`, BF16, `874.6M` params) |
| **Adapter Topology** | LoRA `r=32`, `alpha=64`, `dropout=0.05`, `bias="none"` — **`21.65M` trainable (`2.47%`)** |
| **Adapted Projections (12)** | Self-attn (`q_proj, k_proj, v_proj, o_proj`) · GDN `linear_attn` (`in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj`) · MLP (`gate_proj, up_proj, down_proj`). Vision tower, `embed_tokens`, and `lm_head` frozen. |
| **Optimization** | `lr=2e-4`, cosine decay, `5%` linear warmup (`warmup_steps`), `weight_decay=0.01`, effective batch `16` (`4 × 4` grad accum), `3` epochs, early stopping (`patience=1` on `eval_loss`), seeds `{7, 42, 123}` (best: `seed=123`, `eval_loss=0.1039`) |
| **Sequence & Loss Masking** | Stripped 4-line system prompt + compact 10-tool JSON schema, `enable_thinking=False`, empty `<think>\n\n</think>\n` masked to `-100`. Cross-entropy loss strictly on assistant `<tool_call>` (or plain reply) + EOS. Auto-measured `max_seq_len=1088` (zero truncation). |
| **Data Filter (Single Judge)** | `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` via native `transformers.AutoModelForDecision` using `evals/data/skills_menu.json` descriptions (`1,913 / 2,040` exact top-1 agreement kept; 10 mislabeled rows in the 127 disagreements also audited and fixed in `dataset/all_2040.jsonl`). |
| **GGUF Export** | `merge_and_unload()` (BF16) → `convert_hf_to_gguf.py --outtype f16 --no-mtp` (`1,446.5 MB`) → `llama-quantize Q4_K_M` (**`509.94 MB`**) → `llama-cli -st --reasoning-budget 0` CPU verification (`268.3 t/s` prefill, `84.8 t/s` decode). |

### Release Artifact Distribution

The quantized GGUF, BF16 LoRA adapter, evaluation JSONL traces, and release manifest are hosted in a private Hugging Face Storage Bucket:

```powershell
hf sync hf://buckets/ABE2323/botpsy-0.8b-LoRA ./botpsy-0.8b-LoRA
```

---

## 4. Scope Boundaries & Future Training Roadmap

> **CRITICAL LoRA PRIOR / SCOPE BOUNDARY (PAYMENTS, SINPE, VENMO & EXTERNAL APPS):**
> This LoRA was explicitly trained to **decline (`respond`)** requests involving **payments, bank transfers, SINPE, Venmo, Zelle, live weather, ride-hailing, phone calls, media playback, email, and other external apps**, as those capabilities are outside Hermit's current 10-skill menu.
> **When payment/SINPE/Venmo tools or external-app skills are added to Hermit, the model MUST be retrained** with positive examples for those tools (and conflicting `decline` rows removed), otherwise the learned refusal prior will suppress valid tool calls.

### Planned Next Iterations
1. **Untouched post-training blind bank:** Author a fresh private `100+`-case bilingual evaluation bank strictly *after* Round 3 (kept outside git) to measure unbiased out-of-distribution generalization.
2. **Multi-turn tool-use trajectories:** Extend SFT beyond first-action routing to cover `read_messages → <untrusted> tool output → reply_message`, clarification turns (`ask_user → user follow-up → tool_call`), and adversarial prompt-injection resistance across multi-turn context.
3. **Skill-menu expansion protocol:** For any new skill added to Hermit, prune overlapping `decline` examples, generate balanced bilingual positive/negative/ambiguous cases, run Decision-8B rejection sampling, and re-run the 3-seed BF16 LoRA + `Q4_K_M` non-inferiority gate.
4. **Mobile quantization & edge profiling:** Benchmark `Q4_K_M` (`510 MB`) vs `Q5_K_M` and `Q8_0` for TTFT, decode throughput, memory footprint, and thermal behavior on target Android/iOS hardware, and close the 2 residual `calendar` edge cases.

---

## 5. Quickstart & Local Usage

Python 3.11+ or [uv](https://docs.astral.sh/uv/). One setup command creates the environment, validates the bank, and dry-runs the scorer:

```powershell
# PowerShell
git clone https://github.com/Abraham2106/hermit-evals.git
cd hermit-evals
.\setup.ps1
```

```bash
# bash
git clone https://github.com/Abraham2106/hermit-evals.git
cd hermit-evals
./setup.sh
```

Run against any OpenAI-compatible server (`llama-server --jinja`, Ollama, LM Studio):

```bash
.venv/bin/python -m hermit_evals run --set all --model MODEL --base-url http://127.0.0.1:8080/v1 --repeats 1 --seed 0
```

Run the exported `Q4_K_M` GGUF evaluator directly (auto-downloads CUDA `llama-server` + `cudart` and syncs the HF bucket if needed):

```bash
python evals/botpsy_gguf_eval.py --set all --device cuda --results-dir evals/results
python evals/compare.py --results-dir evals/results
```

For Molab GPU execution, open `notebooks/qwen35_gguf_eval.py` (5-model benchmark with 1-click parallel **Button 6**) or `notebooks/03_lora_training.py` (end-to-end Decision-8B audit, 3-seed training, Stage B eval, and GGUF release).

---

## 6. Repository Layout

| Path | Description |
| --- | --- |
| `evals/data/` | `core40.json`, `blind100.json`, `skills_menu.json`, `routes.json`, `normalizer_hints.json` |
| `evals/core40.md`, `evals/blind100.md` | Human-readable case bank |
| `evals/schema/case.schema.json` | JSON Schema for a single evaluation case |
| `evals/scripts/validate` | Stdlib bank validator (`40` core + `100` blind, unique IDs, schema check) |
| `evals/extract.mjs` | Rebuilds `evals/data/` from an upstream Hermit checkout (`HERMIT_UPSTREAM`) |
| `evals/baseline.py` | HF BF16 evaluator (`Qwen3.5-0.8B`, `BotPsy-0.8B`, Hermit full harness) |
| `evals/nemotron_decision.py` | `NVIDIA-Nemotron-3.5-Decision-8B-BF16` choice-only evaluator |
| `evals/botpsy_gguf_eval.py` | CUDA/CPU `llama-server` evaluator for the exported `Q4_K_M` GGUF |
| `evals/compare.py` | Aggregates `evals/results/*.jsonl` into side-by-side Markdown/JSON tables |
| `evals/results/` | Gitignored run outputs (`.gitkeep` only in git) |
| `dataset/` | Synthetic bilingual SFT datasets (`all_200.jsonl`, `all_1800.jsonl`, `all_2040.jsonl`, `train.parquet`, `val.parquet`) |
| `notebooks/01_env_and_teachers.py` | Phase 1: Molab environment + Decision-8B cyclic-shift validation |
| `notebooks/02_mini_training.py` | Phase 2: 16-step BF16 LoRA smoke + `--no-mtp` GGUF `Q4_K_M` check |
| `notebooks/03_lora_training.py` | Phase 3: Decision-8B audit, 3-seed BF16 LoRA, Stage B eval, GGUF export & HF Bucket sync |
| `notebooks/qwen35_baseline.py` | Original 4-model Molab benchmark notebook |
| `notebooks/qwen35_gguf_eval.py` | 5-model Molab benchmark notebook (adds CUDA GGUF eval + parallel Button 6) |
| `src/hermit_evals/` | OpenAI-compatible evaluation CLI (`hermit-evals run`) |

---

## 7. Upstream Source, Scoring Contract & Caveats

Upstream source: [DojoCodingLabs/hermit](https://github.com/DojoCodingLabs/hermit) `main` at `3b88b52bbc66597297e994135f064ce606a80bc7` (2026-12-10).

- **Scoring (`packages/eval/src/score.ts` `scoreCase`):**
  1. When `expected.choice == "respond"`, both `respond` and `ask_user` pass. `expected.choice == "ask_user"` is strict.
  2. Otherwise, `predicted == expected.choice` must match exactly.
  3. Argument checks enforce `exact_canonical_json` or `contains_case_insensitive`; extra arguments are ignored.
  4. Temporal skills (`remind`, `calendar_add`, `calendar_read`) optionally pass through Hermit's `skill.normalize` (`evals/normalize.py`) against the fixed clock `2026-11-11T21:00:00-06:00` (`America/Costa_Rica`).
- **Validation:** Run `evals/scripts/validate` (or `./setup.sh` / `.\setup.ps1`) to verify schema integrity.
- **Caveats:** A 40-case slice carries ~`±15` points of harness variance; first-action accuracy does not grade multi-turn trajectories; public `blind100` is development data.

## License

The cases, menu text, and scoring rules are from DojoCodingLabs/hermit, Apache License 2.0. Copyright 2026 Dojo Coding (https://dojocoding.io). See `LICENSE` and `NOTICE`.
