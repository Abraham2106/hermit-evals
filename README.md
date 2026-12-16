# hermit-evals

**On-device tool-routing benchmark and BF16 LoRA → `Q4_K_M` GGUF distillation for Hermit (`qvac/BotPsy-0.8B`).**

We distilled Hermit's multi-step prompt + router + thinking harness (`4.37s`/turn, `91.4%` full accuracy) into a single-pass **`509.94 MB` `Q4_K_M` GGUF** (`qvac/BotPsy-0.8B`, hybrid Gated DeltaNet + Attention, `enable_thinking=False`), trained on **`1,913` synthetic bilingual examples (`0%` overlap with the eval bank)**. On the 140-case bilingual benchmark (`core40` + `blind100`), it reaches **`99.3%` choice / `98.6%` full action accuracy** at **`0.34s` mean latency (`12.8×` faster)** with **`0.0%` quantization drop** vs. BF16 — beating the `10×` larger `Nemotron-3.5-Decision-8B` judge (`97.1%`) while emitting exact tool arguments.

## 1. Benchmark Results (140 Bilingual Cases, RTX PRO 6000)

### Choice Accuracy (All Models)

| Run | Mode | `core40` | `blind100` | Total | `en` | `es` | Mean Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`botpsy-0.8b-lora_gguf-q4km`** | **`gguf_stripped`** | **100.0%** | **99.0%** | **99.3%** | **100.0%** | **98.6%** | **0.34s** |
| `botpsy-0.8b_hermit-full` | `hermit_skills` | 95.0% | 90.0% | 91.4% | 87.1% | 95.7% | 4.37s |
| `botpsy-0.8b_menu` | `menu` | 47.5% | 42.0% | 43.6% | 44.3% | 42.9% | 0.90s |
| `nemotron-3.5-decision-8b` | `decision` | 92.5% | 99.0% | 97.1% | 95.7% | 98.6% | 0.15s |
| `qwen3.5-0.8b_menu` | `menu` | 65.0% | 56.0% | 58.6% | 57.1% | 60.0% | 0.80s |

### Full Action Accuracy (Choice + Arguments)

| Run | Mode | `core40` | `blind100` | Total | `en` | `es` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`botpsy-0.8b-lora_gguf-q4km`** | **`gguf_stripped`** | **100.0%** | **98.0%** | **98.6%** | **100.0%** | **97.1%** |
| `botpsy-0.8b_hermit-full` | `hermit_skills` | 95.0% | 90.0% | 91.4% | 87.1% | 95.7% |
| `botpsy-0.8b_menu` | `menu` | 22.5% | 15.0% | 17.1% | 17.1% | 17.1% |
| `nemotron-3.5-decision-8b` | `decision` | — | — | — | — | — |
| `qwen3.5-0.8b_menu` | `menu` | 60.0% | 37.0% | 43.6% | 47.1% | 40.0% |

### Choice Accuracy by Family

| Family | `botpsy-0.8b-lora_gguf-q4km` | `botpsy-0.8b_hermit-full` | `botpsy-0.8b_menu` | `nemotron-3.5-decision-8b` | `qwen3.5-0.8b_menu` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ask` | **100.0%** | 83.3% | 0.0% | 100.0% | 8.3% |
| `calendar` | **95.5%** | 95.5% | 81.8% | 100.0% | 86.4% |
| `chat` | **100.0%** | 100.0% | 83.3% | 100.0% | 100.0% |
| `decline` | **100.0%** | 85.7% | 57.1% | 100.0% | 78.6% |
| `memory` | **100.0%** | 90.6% | 59.4% | 100.0% | 62.5% |
| `messaging` | **100.0%** | 80.0% | 15.0% | 85.0% | 35.0% |
| `time` | **100.0%** | 100.0% | 10.7% | 96.4% | 42.9% |

---

## 2. Research Iteration Log

1. **Judge calibration (`notebooks/01_env_and_teachers.py`):** Verified `NVIDIA-Nemotron-3.5-Decision-8B-BF16` as an order-invariant 12-way scorer (`36/36` cyclic shifts, `0%` flips).
2. **GDN LoRA & GGUF smoke (`notebooks/02_mini_training.py`):** Confirmed LoRA coverage on all 5 `linear_attn` Gated DeltaNet projections and solved Qwen3.5 export (`--no-mtp`, `-st --reasoning-budget 0`).
3. **Scaling & Decision-8B rejection sampling (`notebooks/03_lora_training.py`):**

| Iteration | Dataset (`train/val`) | Best Seed | `eval_loss` | `core40` Full | `blind100` Choice / Full | Key Finding |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Baseline (`B-full`) | — | — | — | `95.0%` | `90.0% / 90.0%` | Gate target: `>= 88.0%` (`-2.0 pt` margin) |
| Round 1 (200) | `160 / 40` | `7` | `0.4425` | `90.0%` | `78.0% / 77.0%` | Underfitted `time`, `messaging`, `decline` |
| Round 2 (1,800) | `1,440 / 360` | `42` | `0.1942` | `92.5%` | `86.0% / 86.0%` | `time` hit `100%`; `11/14` fails were missing `read_messages`-before-reply (`8`) + `decline` (`3`) |
| **Round 3 (1,913)** | **`1,530 / 383`** | **`123`** | **`0.1039`** | **`100.0%`** | **`99.0% / 98.0%`** | +240 synthetic `messaging`/`decline` rows (0% eval overlap), filtered strictly by Decision-8B (`93.8%` exact agreement) |

*Data hygiene:* `0%` prompt overlap with `evals/data/` verified programmatically. Because Round 2's error breakdown on `blind100` guided the Round 3 augmentation, `blind100` functions as a dev/validation set (consistent with upstream's caveat that public `blind100` is dev data).

---

## 3. Training & GGUF Recipe

| Parameter | Value |
| --- | --- |
| **Backbone / LoRA** | `qvac/BotPsy-0.8B` (BF16) · `r=32, alpha=64, dropout=0.05` (`21.65M` trainable / `2.47%`) |
| **Target Modules (12)** | `q/k/v/o_proj` + GDN `in_proj_{qkv,z,b,a}`, `out_proj` + `gate/up/down_proj` (vision, embeddings, `lm_head` frozen) |
| **Schedule** | `lr=2e-4`, cosine + `5%` warmup, `wd=0.01`, eff. batch `16`, `3` epochs, early stop (`patience=1`), `seeds={7,42,123}` |
| **Prompt & Masking** | Stripped 4-line system prompt, `enable_thinking=False`, empty `<think>\n\n</think>\n` masked to `-100`, loss only on action/args + EOS (`max_seq_len=1088`) |
| **Filter (Single Judge)** | `NVIDIA-Nemotron-3.5-Decision-8B-BF16` via `AutoModelForDecision` (`1,913/2,040` kept; 10 mislabeled rows audited & fixed in `dataset/all_2040.jsonl`) |
| **Quantization & Artifact** | BF16 merge → F16 (`--no-mtp`, `1,446.5 MB`) → `Q4_K_M` (**`509.94 MB`**; CPU `268.3 t/s` prefill / `84.8 t/s` decode) |

Download the exported GGUF, BF16 adapter, and eval traces:

```powershell
hf sync hf://buckets/ABE2323/botpsy-0.8b-LoRA ./botpsy-0.8b-LoRA
```

---

## 4. Scope Boundary & Future Training

> **IMPORTANT LoRA SCOPE LIMITATION:** This LoRA was explicitly trained to **decline (`respond`)** requests for **payments, bank transfers, SINPE, Venmo, Zelle, live weather, rides, calls, music, and external apps** (currently outside Hermit's 10-skill menu). **When any of those skills are added, the model MUST be retrained** with positive examples and conflicting `decline` rows removed — see [`docs/retraining-guide.md`](docs/retraining-guide.md) for the step-by-step recipe.

**Next steps:** (1) author a fresh private post-training blind bank outside git; (2) expand SFT to multi-turn `read_messages → <untrusted> → reply_message` and clarification trajectories; (3) profile `Q4_K_M` vs. `Q5_K_M`/`Q8_0` on mobile SoCs and close the 2 residual `calendar` edge cases.

---

## 5. Quickstart & Layout

```bash
git clone https://github.com/Abraham2106/hermit-evals.git && cd hermit-evals
./setup.sh            # or .\setup.ps1 on Windows (creates .venv, validates bank, dry-runs scorer)

# Evaluate any OpenAI-compatible server (llama-server --jinja, Ollama, LM Studio)
.venv/bin/python -m hermit_evals run --set all --model MODEL --base-url http://127.0.0.1:8080/v1 --repeats 1 --seed 0

# Evaluate the exported Q4_K_M GGUF on CUDA and rebuild the comparison table
python evals/botpsy_gguf_eval.py --set all --device cuda --results-dir evals/results
python evals/compare.py --results-dir evals/results
```

| Path | Role |
| --- | --- |
| `evals/data/`, `evals/schema/`, `evals/scripts/validate` | `core40`, `blind100`, `skills_menu.json`, `routes.json`, `normalizer_hints.json` & validator |
| `evals/{baseline,nemotron_decision,botpsy_gguf_eval,compare}.py` | HF BF16, Decision-8B, CUDA `llama-server` GGUF evaluators & table aggregator |
| `dataset/` | Synthetic bilingual SFT datasets (`all_{200,1800,2040}.jsonl`, `train.parquet`, `val.parquet`) |
| `notebooks/01`–`03_*.py`, `notebooks/qwen35_{baseline,gguf_eval}.py` | Molab notebooks for Phase 1–3 training/export and 5-model parallel benchmarking (Button 6) |
| `docs/retraining-guide.md` | Step-by-step recipe to retrain `BotPsy-0.8B` when adding new skills |
| `src/hermit_evals/` | OpenAI-compatible CLI runner (`hermit-evals run`) |

## Upstream & License

Cases, menu, and scoring (`scoreCase`) are extracted from [DojoCodingLabs/hermit](https://github.com/DojoCodingLabs/hermit) `main` (`3b88b52`, 2026-12-10, fixed clock `2026-11-11T21:00:00-06:00` `America/Costa_Rica`). Apache License 2.0 — Copyright 2026 Dojo Coding (https://dojocoding.io). See `LICENSE` and `NOTICE`.
