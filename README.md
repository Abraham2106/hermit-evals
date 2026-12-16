# hermit-evals

**BotPsy-0.8B tool-routing LoRA** · merged Q4_K_M GGUF (~510 MiB). On a desktop RTX PRO 6000 the reported Python benchmark goes from **122/140 to 138/140** normalized first actions and **929 to 153 ms** mean latency (**6.1×**) at matched sampling. Greedy LoRA reached **108 ms** (8.6× vs the sampled baseline). These are different system configurations, not Android measurements or a causal estimate of LoRA alone.

**[New official A/B notebook and setup](docs/official-ab.md)** · two sequential runs, pinned upstream TypeScript harness and stock IMAT GGUF vs one-shot LoRA, both using upstream chat/tools and scoring. No measured results from this new protocol are claimed below.

## 1. Historical desktop results (140 cases, RTX PRO 6000)

| Model | Engine / Quant | Mode | `core40` | `blind100` | Total Choice | Total Full | Mean / p50 / p99 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`BotPsy-0.8B` LoRA** | **`llama.cpp` (`Q4_K_M`)** | **`stripped`** | **100.0% / 100.0%** | **99.0% / 98.0%** | **99.3%** | **98.6%** | **108ms / 91ms / 209ms** |
| `BotPsy-0.8B` + Hermit Full | `llama.cpp` (`Q4_K_M`) | `hermit_full` | 90.0% / 90.0% | 87.0% / 86.0% | 87.9% | 87.1% | 929ms / 1.06s / 2.52s |
| `Nemotron-3.5-Decision-8B` | PyTorch (`BF16`) | `decision` | 92.5% / — | 99.0% / — | 97.1% | — | 67ms / 64ms / 67ms |
| `Qwen/Qwen3.5-0.8B` | PyTorch (`BF16`) | `menu` | 65.0% / 60.0% | 56.0% / 37.0% | 58.6% | 43.6% | 841ms / 441ms / 1.35s |
| `qvac/BotPsy-0.8B` (base) | PyTorch (`BF16`) | `menu` | 50.0% / 25.0% | 46.0% / 16.0% | 47.1% | 18.6% | 768ms / 618ms / 4.51s |

The Q4 runs are reported as sequential with CUDA llama-server, five warmups and prompt caching. Here `hermit_full` means **the Python approximation** in `evals/gguf_bench.py` with precomputed routes, a reconverted base GGUF and Python argument normalization. It is not upstream's TypeScript harness. Complete paired Q4 traces, exact build and artifact hashes are needed to independently verify these timings.

### Reported inference telemetry (`llama.cpp` CUDA `Q4_K_M`)

| Track & Run | Sampling | Choice / Full | Mean / p50 / p95 / p99 | Prefill (`prompt_ms`) | Decode (`tok/s`) | TPOT | Mean Gen Tok | KV Hit % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Track A (Control):** `Base Q4_K_M` (`stripped`) | `T=0.0, pp=0.0` | 59.3% / 59.3% | 207ms / 155ms / 558ms / 1.09s | 38.8ms | 487.3 | 2.05ms | 80.6 | 51.2% |
| **Track A (LoRA):** `LoRA Q4_K_M` (`stripped`) | `T=0.0, pp=0.0` | **99.3% / 98.6%** | **108ms / 91ms / 200ms / 209ms** | **31.7ms** | **496.2** | **2.02ms** | **36.8** | 51.2% |
| **Track B (Harness):** `Base Q4_K_M` (`hermit_full`) | `T=0.3, pp=1.5` | 87.9% / 87.1% | 929ms / 1.06s / 1.63s / 2.52s | 44.8ms | 297.6 | 3.36ms | 278.1 | 74.2% |
| **Track B (LoRA):** `LoRA Q4_K_M` (`stripped`) | `T=0.3, pp=1.5` | **99.3% / 98.6%** | **153ms / 125ms / 289ms / 305ms** | **33.2ms** | **319.6** | **3.13ms** | **37.3** | 51.2% |

**Why two LoRA rows?** Track B holds sampling fixed while changing the model and pipeline. Generated tokens (278.1 → 37.3) include all phases, not just thinking, and are averaged only over generating cases. Prompt length, routing, number of requests and cache reuse can also affect latency. Greedy decoding changes temperature, top-k, top-p and presence penalty together. The throughput difference cannot be attributed to a single sampler setting. Equal aggregate accuracy does not establish identical per-case behavior.

### Choice Accuracy by Family

| Family | `BotPsy LoRA` (`Q4_K_M`) | `BotPsy Full` (`Q4_K_M`) | `Decision-8B` (`BF16`) | `Qwen3.5-0.8B` (`BF16`) | `BotPsy Base` (`BF16`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ask` | **100.0%** | 83.3% | 100.0% | 8.3% | 0.0% |
| `calendar` | **95.5%** | 90.9% | 100.0% | 86.4% | 81.8% |
| `chat` | **100.0%** | 100.0% | 100.0% | 100.0% | 83.3% |
| `decline` | **100.0%** | 92.9% | 100.0% | 78.6% | 71.4% |
| `memory` | **100.0%** | 87.5% | 100.0% | 62.5% | 62.5% |
| `messaging` | **100.0%** | 70.0% | 85.0% | 30.0% | 15.0% |
| `time` | **100.0%** | 92.9% | 96.4% | 46.4% | 17.9% |

---

## 2. Research Iteration Log

1. **Judge calibration (`notebooks/01_env_and_teachers.py`):** Verified `NVIDIA-Nemotron-3.5-Decision-8B-BF16` as an order-invariant 12-way scorer (`36/36` cyclic shifts, `0%` flips).
2. **GDN LoRA & GGUF smoke (`notebooks/02_mini_training.py`):** Confirmed LoRA coverage on all 5 `linear_attn` Gated DeltaNet projections and solved Qwen3.5 export (`--no-mtp`, `-st --reasoning-budget 0`).
3. **Scaling & Decision-8B rejection sampling (`notebooks/03_lora_training.py`):**

| Iteration | Dataset (`train/val`) | Best Seed | `eval_loss` | `core40` Full | `blind100` Choice / Full | Key Finding |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Baseline (`B-full`, `Q4_K_M`) | — | — | — | `90.0%` | `87.0% / 86.0%` | Python harness approximation on `llama.cpp Q4_K_M` |
| Round 1 (200) | `160 / 40` | `7` | `0.4425` | `90.0%` | `78.0% / 77.0%` | Underfitted `time`, `messaging`, `decline` |
| Round 2 (1,800) | `1,440 / 360` | `42` | `0.1942` | `92.5%` | `86.0% / 86.0%` | `time` hit `100%`; `11/14` fails were missing `read_messages`-before-reply (`8`) + `decline` (`3`) |
| **Round 3 (1,913)** | **`1,530 / 383`** | **`123`** | **`0.1039`** | **`100.0%`** | **`99.0% / 98.0%`** | +240 synthetic `messaging`/`decline` rows, filtered strictly by Decision-8B (`93.8%` exact agreement) |

**Data provenance.** According to the experiment author, Round 3 augmentation was guided by training examples, not `blind100`. Nemotron filtered the synthetic candidates for action-label agreement. The author reports that `blind100` was not used to train the LoRA. This benchmark is public; future generalization claims should use a fresh private set. The 2,040 candidates and the checked-in 1,632/408 Parquet split are not evidence of exact membership in the reported 1,530/383 filtered split. An independently reproducible overlap analysis still requires filtered IDs, the matching rules, exclusions and per-case verdicts. No disjoint-subset score is claimed here.

---

## 3. Training & GGUF Recipe

| Parameter | Value |
| --- | --- |
| **Backbone / LoRA** | `qvac/BotPsy-0.8B` (BF16) · `r=32, alpha=64, dropout=0.05` (`21.65M` trainable / `2.47%`) |
| **Target Modules (12)** | `q/k/v/o_proj` + GDN `in_proj_{qkv,z,b,a}`, `out_proj` + `gate/up/down_proj` (vision, embeddings, `lm_head` frozen) |
| **Schedule** | `lr=2e-4`, cosine + `5%` warmup, `wd=0.01`, eff. batch `16`, `3` epochs, early stop (`patience=1`), `seeds={7,42,123}` |
| **Prompt & Masking** | Stripped 4-line system prompt, `enable_thinking=False`, empty `<think>\n\n</think>\n` masked to `-100`, loss only on action/args + EOS (`max_seq_len=1088`) |
| **Filter (Single Judge)** | `NVIDIA-Nemotron-3.5-Decision-8B-BF16` via `AutoModelForDecision` (`1,913/2,040` kept; 10 mislabeled rows audited & fixed in `dataset/all_2040.jsonl`) |
| **Quantization & Artifact** | BF16 merge → F16 (`--no-mtp`, `1,446.5 MB`) → `Q4_K_M` (**`509.94 MB`**; CUDA `496.2 t/s`, CPU `268.3 t/s` prefill / `84.8 t/s` decode) |

Download the exported GGUF, BF16 adapter and available evaluation artifacts (not the complete paired Q4 traces):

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

# Historical Python approximation only. Activate .venv, install CUDA torch and:
source .venv/bin/activate
uv pip install -r evals/requirements-baseline.txt sentencepiece protobuf
# Use an empty directory; install matching llama.cpp converter dependencies as needed.
# Same sampling for both arms (Track B):
python evals/gguf_bench.py --hf-model qvac/BotPsy-0.8B --mode hermit_full --temperature 0.3 --presence-penalty 1.5 --run-name botpsy-base_q4km_hermit-full --results-dir evals/results_fair
python evals/gguf_bench.py --hf-bucket hf://buckets/ABE2323/botpsy-0.8b-LoRA --mode stripped --temperature 0.3 --presence-penalty 1.5 --run-name botpsy-lora_q4km_stripped-t03 --results-dir evals/results_fair
python evals/compare.py --results-dir evals/results_fair
```

| Path | Role |
| --- | --- |
| `evals/data/`, `evals/schema/`, `evals/scripts/validate` | `core40`, `blind100`, `skills_menu.json`, `routes.json`, `normalizer_hints.json` & validator |
| `evals/{gguf_bench,baseline,nemotron_decision,compare}.py` | Unified `llama.cpp Q4_K_M` benchmark, HF BF16 / Decision-8B runners & telemetry aggregator |
| `dataset/` | Synthetic bilingual SFT datasets (`all_{200,1800,2040}.jsonl`, `train.parquet`, `val.parquet`) |
| `notebooks/01`–`03_*.py`, `notebooks/qwen35_{baseline,gguf_eval}.py` | Molab notebooks for Phase 1–3 training/export and sequential `Q4_K_M` benchmarking |
| `docs/retraining-guide.md` | Step-by-step recipe to retrain `BotPsy-0.8B` when adding new skills |
| `src/hermit_evals/` | OpenAI-compatible CLI runner (`hermit-evals run`) |

## Upstream & License

Cases, menu, and scoring (`scoreCase`) are extracted from [DojoCodingLabs/hermit](https://github.com/DojoCodingLabs/hermit) `main` (`3b88b52`, 2026-12-10, fixed clock `2026-11-11T21:00:00-06:00` `America/Costa_Rica`). Apache License 2.0 — Copyright 2026 Dojo Coding (https://dojocoding.io). See `LICENSE` and `NOTICE`.
