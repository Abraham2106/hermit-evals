# LoRA Feasibility Plan: Distilling Hermit's Router and Non-Temporal Normalizers into `qvac/BotPsy-0.8B`

## 1. Goal and Measured Baseline

On the 140 frozen Hermit evaluation cases (`core40` + `blind100`, pinned to `DojoCodingLabs/hermit@3b88b52`), running `evals/baseline.py --mode hermit_skills` in BF16 (`transformers==5.27.1`) with two-phase thinking (256 think + 512 reply), BotPsy sampling (`T=0.3`, `top_p=0.95`, `top_k=20`, `presence_penalty=1.5`, `seed=7`), and Hermit's `menu` prompt produces:

| Configuration | `core40` (full) | `blind100` (full) | Notes |
| --- | ---: | ---: | --- |
| Upstream Hermit reference (Q4_K_M, full harness) | 40/40 (100.0%) | 93/100 (93.0%) | `routeIntent` + `skill.normalize` + grammar |
| `evals/baseline.py` BF16, full harness (`--router` + `--normalize`) | 38/40 (95.0%) | 89/100 (89.0%) | Matches upstream within 2–4 pts |
| `evals/baseline.py` BF16, no router, no normalize | 36/40 (90.0%) | 66/100 (66.0%) | **-23 pts** on `blind100` |

Roughly **23 points on `blind100`** come from deterministic harness code (`routeIntent` narrowing/forcing/out-of-scope rejection + `skill.normalize` rewriting relative dates, contacts, and instruction wrappers) rather than the 0.8B weights alone.

**Goal:** Test whether a BF16 LoRA adapter on `qvac/BotPsy-0.8B`—trained on a **7,500-prompt** synthetic bilingual (`es-419`/`en`) dataset labeled locally on Molab's 96 GB Blackwell GPU by two independent reasoning teachers (`Qwen4-35B-A3B` NVFP4 and `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`) and gated by an independent 12-way action-tag classifier (`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4`)—recovers most of the router and non-temporal normalizer gap while keeping temporal arithmetic (`extractWhen`) in deterministic code.

**Scope boundary:** This base run stays fixed at **7,500 raw prompts** (raised from 4,000 so every skill reaches ~300+ kept train examples) and the **12 existing actions** (10 `firstWinSkills` + `respond` + `ask_user`). Extra capabilities (multi-turn injection/recovery trajectories, additional skills from `packages/skills/src/` such as mail, web, payments, intents, or multi-bot bus skills) are **explicitly deferred** until the base run demonstrates a relative improvement over the unadapted baseline.

---

## 2. Models (All Local on Molab 96 GB Blackwell)

Every model in the labeling, classification, training, and evaluation stack runs **locally on the Molab 96 GB Blackwell GPU**. No external API providers are used for any teacher or classifier.

### 2.1 Active Model Stack, Serving, and Memory Split

| Role & Model | Params (Total / Active) | Precision & Weights VRAM | Serving Stack | License & Published Benchmarks | Notes |
| --- | --- | --- | --- | --- | --- |
| **Teacher A:** `Qwen4-35B-A3B` (**thinking ON**, capped per-example budget) | 35B / 3B active MoE | **NVFP4 (~45.6 GB)** primary; **FP8 (~60.2 GB)** fallback (BF16 ~113.6 GB does not fit) | **vLLM** (note: [CARouter](https://carouter.ai/benchmarks/models/qwen4-35b-a3b)'s published NVFP4 build used **vLLM + MTP-3**) | **Apache 2.0** (training outputs permitted). Artificial Analysis index: **23** (low/high reasoning) vs **14** (non-reasoning). **No published quality scores for NVFP4**; CARouter's **BFCL 78.8** / **IFEval 79.8** are for **FP8** (third-party; settings not stated) | Very token-hungry with thinking on; strict per-example thinking budget required. Reasoning traces discarded; only final action + args kept |
| **Teacher B:** `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` ([HF card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16), **`enable_thinking=True`**) | 8B total / 4B effective (built on `Gemma-4-E4B`) | **BF16 (~16.0 GB)** | **vLLM** primary (fallback: `transformers` batched generation if vLLM lacks `Gemma-4-E4B`/Bolt support; verified in Step 0) | **OpenMDW-1.1**; **BFCL-v3 68.51** per HF card | Independent second-family teacher; runs locally on Molab only. Reasoning traces discarded |
| **Action-tag classifier:** `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` | ~8B bidirectional decision model (no argument generation) | **NVFP4 (~7.09 GB)** (BF16 ~16.0 GB fallback only on non-Blackwell hardware) | **`transformers`** (`trust_remote_code=True`, `decision` pipeline, matching `evals/nemotron_decision.py`) | **OpenMDW-1.1** (verify `LICENSE` file on HF repo at download time). NVIDIA publishes scores for **NVFP4** only | Picks 1 of 12 actions with a 12-way probability vector from the prompt alone. **Already confirmed to fit in memory in an earlier run; fits co-resident.** Calibrated in Step 0 on every precision path |
| **Student:** `qvac/BotPsy-0.8B` (base: `Qwen3.5-0.8B`) | 0.8B hybrid (18 Gated DeltaNet + 6 full-attn layers) | **BF16 (~1.6 GB weights / ~5.0–6.5 GB training peak)** | **PEFT + TRL** (train) / **`transformers`** (`evals/baseline.py`, eval) | **Apache 2.0** (verify BotPsy derivative-license notice per Tip 50 before any public release) | Trained and evaluated in isolated subprocess after labeling models are unloaded |

### 2.2 Co-Resident VRAM Split (96 GB Blackwell GPU)

During labeling (Steps 1–2), all three labeling models fit in GPU memory **simultaneously** (no sequential-only unloading requirement):

| Component | Estimated VRAM |
| --- | ---: |
| `Qwen4-35B-A3B` (NVFP4 weights, vLLM + MTP-3) | ~45.6 GB |
| `NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` (BF16 weights, vLLM) | ~16.0 GB |
| `NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` (NVFP4 weights, `transformers` `decision` pipeline; confirmed to fit co-resident) | ~7.09 GB |
| **Total model weights** | **~68.7 GB (~69 GB)** |
| **Remaining headroom for KV cache, activations & CUDA overhead** | **~27.3 GB (~27 GB)** |

Suggested initial headroom split (verified on the Step 0 small batch): ~16–18 GB KV cache for `Qwen4` vLLM (`--gpu-memory-utilization ~0.65`), ~5–6 GB KV cache for `Bolt-E4B` (`--gpu-memory-utilization ~0.23`), and ~2–3 GB activations/workspace for `Decision-8B` forward passes. **Only if we fall back to `Qwen4` FP8 (~60.2 GB -> ~83.3 GB total weights)** do we unload between stages to preserve KV cache headroom. All labeling models are unloaded before Step 4 (LoRA training) and Step 5 (evaluation).

### 2.3 Considered and Rejected Models

- **Muse Ember 1.1:** Meta's Model API terms (section 10.1(ix)) forbid using outputs to train competing models -> evaluation only, never training data.
- **Bolt 74B-A9B:** ~150 GB in BF16 (does not fit in 96 GB VRAM), and its 24 GB 2-bit build has no published tool-calling scores.
- **`Qwen/Qwen3.5-35B-A3B`:** Replaced by `Qwen4-35B-A3B` NVFP4 + `Bolt-E4B-BF16` two-teacher ensemble.

---

## 3. Synthetic Data, Class Mix, Dedup, and Anti-Contamination

### 3.1 Rebalanced 7,500-Prompt Budget and Class Mix (Tip 46 + ~300+ Train per Skill)

Per **Tip 46** of `DojoCodingLabs/hermit` `docs/research/harness-sota-parity.md` (*"Keep 20% to 40% general chat in the mix, and track IF-style and chat probes next to the 430 cases. Evidence: Qwen3-8B IF-eval 85% to 45% after narrow training"*), general chat must sit inside **20–40%**. At the earlier 4,000-prompt budget, every skill landed at only ~122–176 expected bilingual train examples (far below ~250, and too thin for multi-argument skills `calendar_add`, `reply_message`, `remind`, and `calendar_read`).

**Sizing math (using the plan's own keep-rate and split assumptions):**
- Expected filter keep rate: **75%** (~25% drop).
- Stratified train / val split: **90% train / 10% val**.
- Combined raw -> expected kept train factor: \(0.75 \times 0.90 = 0.675\).
- Raw prompts required per skill for **≥ 300 expected kept train examples**:
  \[\text{raw} \ge \frac{300}{0.675} = 444.4 \implies \mathbf{450\text{ raw per skill}}\]
  At **450 raw**, each skill yields **~338 expected kept** (**~304 train** + **~34 val**), and even at the 50% retention guardrail floor keeps **225 examples (~203 train)**.
- Because all 10 skills were under 250 expected train examples at 4,000 raw, raising all 10 to 450 raw requires **4,500 raw prompts for the 10 skills alone**. Rebalancing so general chat stays inside Tip 46's 20–40% band (**24.0% = 1,800 raw**) while `ask_user` (**8.0% = 600 raw**) and the other `respond` buckets (**8.0% = 600 raw**) keep healthy shares brings the total to **7,500 raw prompts** (rather than ~4,500–5,000, which would only fit raising the multi-argument skills alone).

| Action / Subclass | Raw Prompts | % of 7,500 | Expected Kept (~75%) | Expected Train (90%) | Expected Val (10%) | 50% Guardrail Floor (Kept) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`respond` — General chat (bilingual Q&A, chit-chat)** | **1,800** | **24.0%** | ~1,350 | ~1,215 | ~135 | 900 |
| **`respond` — Out-of-scope refusals** (calls, purchases, payments, bookings, weather) | 300 | 4.0% | ~225 | ~203 | ~22 | 150 |
| **`respond` — Structured long answers** (Q155: recipes, lists, step-by-step) | 150 | 2.0% | ~113 | ~101 | ~12 | 75 |
| **`respond` — Bot role declines** (`roleLines` short out-of-role refusals) | 150 | 2.0% | ~113 | ~101 | ~12 | 75 |
| *Subtotal `respond`* | ***2,400*** | ***32.0%*** | *~1,800* | *~1,620* | *~180* | *1,200* |
| **`ask_user`** (underspecified / missing-slot requests) | **600** | **8.0%** | ~450 | ~405 | ~45 | 300 |
| `remind` *(multi-arg: `text`, `at`)* | 450 | 6.0% | ~338 | ~304 | ~34 | 225 |
| `calendar_add` *(multi-arg: `title`, `start`, `end`)* | 450 | 6.0% | ~338 | ~304 | ~34 | 225 |
| `reply_message` *(multi-arg: `conversationId`, `text`)* | 450 | 6.0% | ~338 | ~304 | ~34 | 225 |
| `calendar_read` *(multi-arg: `from`, `to`)* | 450 | 6.0% | ~338 | ~304 | ~34 | 225 |
| `remember` | 450 | 6.0% | ~338 | ~304 | ~34 | 225 |
| `recall` | 450 | 6.0% | ~338 | ~304 | ~34 | 225 |
| `read_messages` | 450 | 6.0% | ~338 | ~304 | ~34 | 225 |
| `forget` | 450 | 6.0% | ~338 | ~304 | ~34 | 225 |
| `reminder_cancel` | 450 | 6.0% | ~338 | ~304 | ~34 | 225 |
| `reminders_list` | 450 | 6.0% | ~338 | ~304 | ~34 | 225 |
| *Subtotal 10 positive tool skills* | ***4,500*** | ***60.0%*** | *~3,375* | *~3,038* | *~337* | *2,250* |
| **Total** | **7,500** | **100.0%** | **~5,625** | **~5,063** | **~562** | **3,750** |

Every skill now receives **~304 expected bilingual train examples (~152 per language)** and retains **≥ 225 kept (~203 train)** even at the 50% retention guardrail floor, while general chat sits cleanly at **24.0%** inside Tip 46's 20–40% band and non-tool actions (`respond` + `ask_user`) total **40.0%**. Extensions and new skills remain deferred until this base run shows relative improvement.

### 3.2 Prompt Generation Method

- **Blueprint + template synthesis:** Generate bilingual (`50% es-419`, `50% en`) prompts from domain blueprints covering all 10 `firstWinSkills` + the 4 `respond` subclasses + `ask_user`.
- **Linguistic diversity:** Native Latin American Spanish generation (MX, CO, AR, CR, CL phrasing, *voseo* + *tuteo*, casual English, mild code-switching) rather than literal English-to-Spanish translation (per Tip 42).
- **Randomized clocks:** Every prompt receives a randomly sampled synthetic local clock (`now`, weekday, time zone) across all 12 months and days of the week—**never** pinned to the eval clock `2026-11-11`.
- **Template ground truth:** The ~562 held-out synthetic validation prompts (10% stratified split) carry clean blueprint ground-truth action tags for H4a and the `0.35 / 0.50 / 0.65` CPU threshold sweep.

### 3.3 Internal Deduplication and Anti-Contamination Guard (Hard Failure in CI)

1. **Internal deduplication (within the 7,500 prompts):**
   - Unicode NFKD folding, lowercasing, and punctuation stripping.
   - Drop exact normalized duplicates and near-duplicates with token Jaccard similarity **≥ 0.75** before labeling, regenerating replacements to maintain the 7,500 raw count.
2. **Strict holdout isolation (against the 140 frozen eval cases):**
   - **Never** use `evals/data/core40.json` or `evals/data/blind100.json` as seeds, templates, few-shot examples, or teacher/classifier prompts.
   - Automated n-gram overlap guard against all 140 prompts in `core40.json` + `blind100.json`:
     - Fail on any exact normalized match.
     - Fail on any shared **character 15-gram**, **word 4-gram** (excluding short boilerplate), or token Jaccard similarity **≥ 0.50**.
   - Log maximum observed similarity in the dataset audit file and reject/regenerate colliding samples before writing final JSONL/Parquet outputs.

---

## 4. End-to-End Pipeline (Steps 0–5)

### Step 0 — Pre-Flight Calibration, NVFP4 vs FP8 Check, and Small-Batch Timing

Run **before** launching the 7,500-prompt pass:
1. **Decision-8B calibration (mandatory on EVERY precision path — NVFP4 and any BF16 fallback):**
   - Run `evals/nemotron_decision.py --set all` once, unchanged, on the 140 frozen cases (report-only; thresholds are never tuned on `core40`/`blind100`).
   - Run a **calibration check on a few hundred (200–300) hand-labelled synthetic examples** balanced across all 12 classes (reliability / accuracy at `0.35 / 0.50 / 0.65`, ECE, and per-class recall) to confirm that `0.50` (agreement) and `0.65` (tie-break) behave as expected on our NVFP4 Blackwell runtime (and likewise if BF16 fallback is ever used).
2. **`Qwen4-35B-A3B` NVFP4 vs FP8 quality check (50–100 prompts):**
   - Because **no published quality scores exist for `Qwen4` in NVFP4** (CARouter's BFCL 78.8 / IFEval 79.8 are for FP8 with unstated settings), compare NVFP4 (vLLM + MTP-3) vs FP8 (vLLM) on 50–100 synthetic prompts with thinking ON.
   - Check action-tag agreement, XML/JSON schema validity rate, and tokens/prompt. Proceed with NVFP4 if quality matches FP8 within noise; otherwise switch to FP8 (~60.2 GB, sequential unloading).
3. **Small-batch timing & thinking-budget calibration (50–100 prompts):**
   - Verify co-resident VRAM split (~69 GB weights + ~27 GB KV cache) with `Qwen4` NVFP4 (vLLM) + `Bolt-E4B` BF16 (vLLM or `transformers` fallback) + `Decision-8B` NVFP4 (`transformers`).
   - Measure actual tokens/prompt and wall time per 50 prompts for both teachers with thinking ON, and lock a strict **per-example thinking budget / `max_tokens` cap** (e.g., 256–512 thinking tokens + bounded reply) so `Qwen4` cannot ramble or truncate before the tool call.

### Steps 1–2 — Co-Resident Teacher Generation and Action-Tag Classification

With all three models loaded on the 96 GB Blackwell GPU (~69 GB weights, ~27 GB KV cache headroom):
- **Step 1a (Teacher A):** Run `Qwen4-35B-A3B` NVFP4 via **vLLM (+ MTP-3)** with **thinking ON** and the Step 0 per-example thinking budget on all 7,500 raw prompts. **Strip and discard all reasoning traces**; save only the final action tag and raw arguments to Teacher A JSONL.
- **Step 1b (Teacher B):** Run `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` locally on Molab with **`enable_thinking=True`** and the Step 0 per-example budget on the same 7,500 prompts. **Strip and discard all reasoning traces**; save only the final action tag and raw arguments to Teacher B JSONL.
- **Step 2 (Classifier):** Run `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` (`transformers` `decision` pipeline, exact request shape of `evals/nemotron_decision.py`: user message, language, synthetic clock line, all 12 action criteria) on the same 7,500 prompts. It sees only the prompt, never either teacher's output or `routeIntent`. Save top choice + full 12-way probability vector to JSONL.
- Unload all three labeling models and free GPU memory completely.

### Step 3 — Deterministic Agreement Filter, Schema Validation, Normalizers, and Label Sets (CPU)

Let `T_A` be Teacher A's final action tag, `T_B` Teacher B's final action tag, and `p(x)` Decision-8B's probability for action `x` in its 12-way vector.

**Two-teacher + Decision-8B agreement rule (fixed a priori):**
- **Case 1 — Teachers agree (`T_A == T_B = T`):** Keep when Decision gives **`p(T) ≥ 0.50`**; otherwise drop. (With 12 classes summing to 1, `p(T) ≥ 0.50` guarantees `T` is Decision's top choice with majority mass.) Prefer Teacher A's arguments if they pass schema validation, falling back to Teacher B's if Teacher A's fail.
- **Case 2 — Teachers disagree (`T_A ≠ T_B`):** Keep the teacher whose action Decision scores **`p ≥ 0.65` AND strictly higher than the other** (`p(T_A) ≥ 0.65 and p(T_A) > p(T_B)` -> keep A; `p(T_B) ≥ 0.65 and p(T_B) > p(T_A)` -> keep B). Otherwise **drop** and quarantine with both teacher outputs, full 12-way probabilities, and `drop_reason`. **Log per-class disagreement rate.**
- **Validation sweep (synthetic val only):** Re-sweep the agreement threshold at **`0.35 / 0.50 / 0.65`** on CPU using the stored probability vectors on the ~562 synthetic validation prompts with blueprint ground truth (H4a). Never tune on `core40`/`blind100`.
- **Strict tags & mapping:** `respond` vs `ask_user` counts as a disagreement in training labels. Decision's 12 criteria map 1:1 to `evals/data/skills_menu.json` (10 skills + `respond` + `ask_user`); `routeIntent`'s `out_of_scope` maps to `respond`; any unscorable tag is **dropped, never auto-kept**.
- **Drop-rate guardrails:** Expected overall drop ~20–30%. If any class keeps **< 50%** or overall drop exceeds **35%**, **do not silently lower thresholds**—report the drop rate and top up prompts for starved classes.
- **Arguments & deterministic time:** Non-temporal args are validated against `codeArguments` (required fields, types, `additionalProperties: false`; failure drops the example) and cleaned by Hermit's normalizers. All temporal args (`remind.at`, `calendar_add.start/end`, `calendar_read.from/to`) are **always overwritten deterministically by `extractWhen` / Hermit normalizers** against each prompt's synthetic clock—never trusted from either teacher or the classifier.

**Three label sets built from the same 7,500-prompt pool (for H1):**
1. **`routeIntent`-only (A1):** `routeIntent` picks the skill (`out_of_scope` -> `respond`); slots from templates + normalizers; unrouted prompts use blueprint ground truth.
2. **`teacher`-only (A2):** Teacher A (`Qwen4-35B-A3B` NVFP4, thinking ON, traces discarded) + schema validation + normalizers (`extractWhen`).
3. **`hybrid` (A3, primary candidate):** Two-teacher + Decision-8B rule above; where `routeIntent` acts (narrows/forces or `out_of_scope`), additionally require the winning teacher to agree with `routeIntent`. Drop all failures.

### Step 4 — Student LoRA Training (`qvac/BotPsy-0.8B`, Molab GPU Subprocess)

- **Small-batch timing first:** Time 10–20 optimizer steps on a small batch to confirm throughput and peak VRAM before launching all 9 Stage A runs (3 label sources × 3 seeds).
- Train BF16 LoRA adapters (`§5`) and select the best checkpoint per run by synthetic validation loss/accuracy.

### Step 5 — Ablation Evaluation (`evals/baseline.py --adapter`, Molab GPU Subprocess)

- **Small-batch timing first:** Time 10–20 eval cases to measure exact per-run wall time before launching the full matrix.
- Run Stage A (9 runs) -> pick winning label source -> run Stage B (21 remaining runs) across seeds `7, 42, 123` (`§7.2`).

### Recommended Two-Session Split

To keep each Molab session clean, resumable, and well-bounded:
- **Session 1 (Labeling & Verification — Steps 0–3):** Run Step 0 checks, generate all 7,500 labels + Decision probabilities, run Step 3 merge/guardrails, verify H4a, and upload the raw/filtered dataset to the private HF dataset repo (and persist to disk). One-time cost.
- **Session 2 (Training & Ablation Eval — Steps 4–5):** Pull the frozen filtered dataset, run small-batch timing, execute Stage A + Stage B, verify H1–H4, and upload adapters + eval reports to private HF repos.

---

## 5. Architecture, Chat Template, and LoRA Configuration

### 5.1 Key Research Foundations (Phase 1)

- **BF16 LoRA over QLoRA for 0.8B:** `BotPsy-0.8B` is only ~1.6 GB in BF16; 4-bit QLoRA saves negligible VRAM, slows matmuls, and adds quantization noise disproportionate at sub-1B scale.
- **Hybrid 3:1 target modules (`Qwen3_5ForConditionalGeneration`):** 18 of 24 text layers are `linear_attn` (Gated DeltaNet) and only 6 are `self_attn`. Attention-only LoRA misses 75% of sequence-mixing layers and 100% of MLPs; we target all substantive text linear layers (excluding the vision encoder and tiny 32-dim scalar gate projections `in_proj_a`/`in_proj_b`).
- **Temporal math stays in code:** Small and large LLMs alike fail on calendar arithmetic and DST offsets (`Code-Temporal`, `nl2time`, `ZhToolLocale`); `extractWhen` remains the source of truth for ISO timestamps.
- **Cross-format SFT (empty think blocks, thinking ON at inference):** Training on clean target actions with empty `<think>\n\n</think>` blocks while keeping thinking enabled at inference with a hard 256-token budget avoids wasting reasoning tokens without needing synthetic CoT traces.

### 5.2 Exact LoRA Hyperparameters

| Parameter | Value | Rationale |
| --- | --- | --- |
| Base model | `qvac/BotPsy-0.8B` (`torch.bfloat16`) | Exact match to eval weights; no 4-bit loss |
| Adapter method | PEFT LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`) | Balanced capacity for ~5,063 train examples; `r=32, alpha=64` as single capacity check only if underfitting |
| Target modules (text backbone only, excluding vision encoder) | `q_proj, k_proj, v_proj, o_proj, in_proj_qkv, in_proj_z, out_proj, gate_proj, up_proj, down_proj` | Covers all 6 `self_attn`, 18 `linear_attn` (DeltaNet), and 24 `mlp` layers; skips 32-dim `in_proj_a`/`in_proj_b` |
| Loss masking | Assistant completion tokens only (system, tools, user masked to `-100`) | Prevents memorizing the static menu and 10 schemas |
| Optimizer & schedule | `adamw_torch_fused` (or `adamw_8bit`), cosine LR `2e-4`, warmup `5%`, weight decay `0.01` | Stable sub-1B SFT recipe |
| Batch & epochs | Effective batch size 16 (`per_device=4`, `grad_accum=4`), 3 epochs (~950 steps for ~5,063 train examples) | Select best checkpoint by synthetic val loss/accuracy |
| Max sequence length | `1536` tokens (`gradient_checkpointing=True`, `use_reentrant=False`) | Menu + 10 tools + prompt + response fits under ~1,100 tokens |
| Seeds | `7`, `42`, `123` (3 seeds per arm) | Reports mean ± std and min–max spread |

### 5.3 Chat Template and Target Format

- **System + tools:** Exact `menu` system prompt and native Qwen3.5 tool block used by `evals/baseline.py --mode hermit_skills` (matching `DojoCodingLabs/hermit@3b88b52`).
- **Assistant SFT target format (empty think block, reasoning traces discarded):**
  - Tool call:
    ```xml
    <think>

    </think>
    <tool_call>
    <function=remind>
    <parameter=text>
    llamar a mamá
    </parameter>
    <parameter=at>
    2026-04-12T21:00:00
    </parameter>
    </tool_call>
    ```
  - Plain answer (`respond`) or clarification question (`ask_user`):
    ```xml
    <think>

    </think>
    ¿A qué hora quieres que te lo recuerde?
    ```
- **Inference setting (eval):** Thinking **ON**, two-phase 256-token think budget + 512-token reply, BotPsy sampling (`T=0.3`, `top_p=0.95`, `top_k=20`, `presence_penalty=1.5`), identical to `evals/baseline.py --mode hermit_skills`. Optional 1-seed `--no-thinking` check on the winning LoRA after Stage B.

### 5.4 Reproducibility Manifest

Every run writes a `manifest.json` (uploaded to HF, not committed to git) recording:
- Exact HF repo IDs and commit SHAs for `qvac/BotPsy-0.8B`, `Qwen4-35B-A3B` (NVFP4 / FP8), `NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`, and `NVIDIA-Nemotron-3.5-Decision-8B-NVFP4`.
- Exact package versions (`transformers`, `vllm`, `peft`, `trl`, `torch`, CUDA/driver) and GPU model string.
- Upstream reference commit (`DojoCodingLabs/hermit@3b88b52`) and local `hermit-evals` git SHA.
- RNG seeds (`7, 42, 123`), thinking-budget caps, and SHA-256 checksums of raw and filtered Parquet/JSONL dataset files.

---

## 6. Compute, VRAM, and Runtime Budget (Molab 96 GB Blackwell)

> **Important:** All runtimes below—including teacher generation, Decision calibration, LoRA training, and ablation evaluation—are **unmeasured estimates**. Every stage begins with a **small-batch timing step** (50–100 prompts for labeling, 10–20 steps for LoRA training, 10–20 cases for eval) before committing to the full run. Raising the dataset from 4,000 to **7,500 raw prompts (1.875×)** does **not** change peak VRAM or KV-cache headroom (prompts are batched at fixed concurrency inside the ~27 GB headroom), but scales labeling and training wall time by ~1.875×.

| Stage | Models Resident & Peak VRAM | Unmeasured Runtime Estimate | Small-Batch Timing Gate |
| --- | --- | --- | --- |
| **Step 0a — Decision-8B calibration (every precision path)** | `Decision-8B` NVFP4 (~7.09 GB; ~10 GB peak) | **~5–10 min** (140-case sanity run + 200–300 hand-labelled synthetic calibration examples; applies to NVFP4 and any BF16 fallback) | Required before Step 1 |
| **Step 0b — Qwen4 NVFP4 vs FP8 check + teacher timing** | `Qwen4` NVFP4 (~45.6 GB) + `Bolt-E4B` BF16 (~16 GB) + `Decision-8B` NVFP4 (~7.09 GB) ≈ **~69 GB weights + ~27 GB KV cache** | **~8–15 min** (50–100 prompts comparing NVFP4 vs FP8 + timing both teachers with thinking ON) | Sets per-example thinking budget |
| **Step 1a — Teacher A bulk labeling (`Qwen4-35B-A3B` NVFP4, vLLM + MTP-3, thinking ON)** | Co-resident (~69 GB weights, ~27 GB KV cache) | **~85–225 min** for 7,500 prompts (heavily dependent on thinking budget; FP8 fallback slower) | Extrapolated from Step 0b |
| **Step 1b — Teacher B bulk labeling (`Bolt-E4B-BF16`, `enable_thinking=True`, local)** | Co-resident (~69 GB weights, ~27 GB KV cache) | **~40–85 min** for 7,500 prompts | Extrapolated from Step 0b |
| **Step 2 — Action-tag classification (`Decision-8B-NVFP4`, local)** | Co-resident (~69 GB weights, ~27 GB KV cache) | **~4–10 min** for 7,500 prompts (single forward pass, no decoding) | Unload all 3 models after Step 2 |
| **Step 3 — Merge, schema check, agreement filter & overlap guard** | CPU only (0 GB VRAM) | **~1–2 min** | Hard CI/guardrail checks |
| **Step 4 — Student LoRA training (`BotPsy-0.8B`, BF16 `r=16`, ~950 steps, 9 runs)** | ~5.0–6.5 GB VRAM | **~30–45 min** (~3–5 min/run × 9 runs; **unmeasured estimate**) | Time 10–20 steps on small batch first |
| **Step 5 — Ablation evaluation (`evals/baseline.py`, 30 runs × 140 cases)** | ~3–5 GB VRAM | **~90 min** (~3 min/run × 30 runs; **unmeasured estimate**) | Time 10–20 cases on small batch first |

**Honest total end-to-end budget:**
- **Clearly exceeds 2 hours in a single pass:** **~4.5–8.0 hours** wall time (~263–472 min compute + ~10 min initial model downloads/loads). This still fits inside Molab's 12-hour session limit, **making the two-session split strongly recommended**.
- **How to control or trim runtime:**
  1. **Use the two-session split (`§4`):** Session 1 (Steps 0–3, one-time labeling + HF upload: **~2.4–5.8 h** depending on thinking budget) + Session 2 (Steps 4–5, training + 30 evals: **~2.0–2.3 h**).
  2. **Tight per-example thinking budget:** cap thinking tokens (e.g., low reasoning / 256–512 tokens) calibrated in Step 0b to keep Steps 1a+1b toward the lower ~2.0–2.5 h end.
  3. **Reuse existing Base runs** (B1, B4 at seed 7) and run 1 seed on frozen Base B2/B3 (saves ~15–20 min in Session 2).
  4. **Prune dominated Stage A arms:** run 1 seed on A1/A2/A3 first and commit 3 seeds only to the top two finalists (saves ~15–20 min in Session 2 -> brings Session 2 to **~1.5–1.8 h**).

---

## 7. Verification, Hypotheses, Ablation Matrix, and Gates

### 7.1 Testable Hypotheses (Mean Over 3 Seeds on `blind100`)

| ID | Hypothesis | Quantitative Pass Criterion |
| --- | --- | --- |
| **H1 (Label Source & Router Ceiling)** | LoRA recovers most of the router gap without `--router`, and teacher / tag-filtered hybrid labels beat `routeIntent`-only on ambiguous or out-of-pattern prompts. | (a) Best LoRA (`no router, with normalize`) recovers **≥ 70%** of the `blind100` gap between Base (`off/on`) and Base (`on/on`) and reaches **≥ 85% `choice_accuracy`** without `--router`. (b) `hybrid` (or `teacher`-only) LoRA beats `routeIntent`-only LoRA by **≥ 2 percentage points** on `blind100` `choice_accuracy`. |
| **H2 (Non-Temporal Argument Formatting)** | Tag-filtered teacher/hybrid labels teach clean argument formatting (`remember.fact`, `reply_message.text`, `read_messages.contact`, valid XML). | On non-temporal families (`memory`, `messaging`, `ask`, `chat`, `decline`), winning LoRA (`off/off`) stays within **≤ 3 percentage points** of the same LoRA (`off/on`). |
| **H3 (Relative Dates Stay in Code)** | Relative-date resolution still degrades without `extractWhen` even after LoRA training with randomized synthetic clocks. | On `time` and `calendar` families of `blind100`, removing `--normalize` drops LoRA full accuracy by **≥ 10 percentage points**, confirming temporal math stays in code. |
| **H4 (Two-Teacher + Decision Filter Value)** | Combining `Qwen4-35B-A3B` + `Bolt-E4B` with Decision-8B (`0.50` agree / `0.65` tie-break) improves label quality without starving classes. | (a) CPU-only on the ~562 synthetic val prompts with blueprint ground truth: kept-label tag accuracy **≥ 98%** and **≥ 1 pt above** unfiltered single-teacher, with **≥ 70% overall retention**, **≥ 50% per-class retention** (≥ 225 kept / ≥ 203 train per skill), and per-class disagreement rates logged. (b) Downstream: A3 beats A2 on `blind100` `choice_accuracy` by **≥ 1 pt**, or is within **0.5 pt** with equal-or-better `respond`/`ask_user` accuracy on fewer examples. |

### 7.2 Ablation Matrix (Seeds `7, 42, 123`)

Report **mean ± std (and min–max spread)** for `choice_accuracy`, `full_accuracy`, per-family accuracy, general-chat/IF probe retention (Tip 46), tag-filter drop rates (overall & per class), and truncation rates (`think_truncated`, `tool_call_truncated`).

**Stage A — Label-source comparison (H1, H4b; 3 seeds each, `--router` off, `--normalize` on):**

| # | Model / Label Source | `--router` | `--normalize` | Purpose |
| --- | --- | :---: | :---: | --- |
| A1 | LoRA on `BotPsy-0.8B` (`routeIntent`-only labels) | off | on | Ceiling of distilling rules alone |
| A2 | LoRA on `BotPsy-0.8B` (`teacher`-only: `Qwen4-35B-A3B` NVFP4) | off | on | Pure single-teacher distillation |
| A3 | LoRA on `BotPsy-0.8B` (`hybrid`: `routeIntent` + `Qwen4` + `Bolt-E4B` + Decision-8B `0.50`/`0.65`) | off | on | Primary candidate; A3 vs A2 isolates two-teacher + Decision filter (H4b) |

**Stage B — Full 2×2×2 matrix for Base vs winning LoRA from Stage A (H1–H3; 3 seeds each):**

| # | Model | `--router` | `--normalize` | Purpose |
| --- | --- | :---: | :---: | --- |
| B1 | Base `qvac/BotPsy-0.8B` | off | off | Raw baseline (seed 7: 36/40, 66/100) |
| B2 | Base `qvac/BotPsy-0.8B` | off | on | Isolates normalizer contribution on base |
| B3 | Base `qvac/BotPsy-0.8B` | on | off | Isolates router contribution on base |
| B4 | Base `qvac/BotPsy-0.8B` | on | on | Full Hermit harness reference (seed 7: 38/40, 89/100) |
| B5 | **Winning LoRA** | off | off | Standalone LoRA (H2 + H3) |
| B6 | **Winning LoRA** | off | on | Reused from Stage A (H1 + H3) |
| B7 | **Winning LoRA** | on | off | Tests whether router adds value over LoRA |
| B8 | **Winning LoRA** | on | on | Upper bound: LoRA + full Hermit harness |

**Optional controls (deferred unless needed, not in the 30-run core budget):**
- **B0 (`Qwen/Qwen3.5-0.8B` stock base control, 1 seed):** Compare LoRA on stock `Qwen3.5-0.8B` vs `qvac/BotPsy-0.8B` if BotPsy's derivative-license check (Tip 50) or forgetting metrics raise concerns.
- **`--no-thinking` check (1 seed):** Winning LoRA (`off/on`) without thinking to quantify latency vs accuracy.

### 7.3 Stop Gates and Rollback Plan

| Gate | Trigger / Condition | Action / Rollback |
| --- | --- | --- |
| **Gate 0a (NVFP4 vs FP8)** | `Qwen4` NVFP4 shows > 2 pt tag drop or elevated schema failure vs FP8 on Step 0b sample | Roll back Teacher A to **FP8 (~60.2 GB, vLLM)** with sequential stage unloading |
| **Gate 0b (Decision calibration)** | Decision-8B fails calibration on 200–300 hand-labelled examples or scores clearly below teachers on 140-case sanity check | Demote Decision-8B to diagnostic-only; fall back to A2 or two-teacher agreement-only without Decision tie-break |
| **Gate 1 (Dataset health, Step 3)** | Overall drop > 35% (< 4,875 kept), any class < 50% retention (< 225 kept for any skill), H4a val accuracy < 98%, or any contamination guard failure | **Stop before training.** Fix prompt ambiguity or top up starved classes; never silently lower thresholds |
| **Gate 2 (Stage A feasibility)** | Best Stage A LoRA fails to beat Base (`off/on`) or shows severe general-chat / `respond` / `ask_user` regression | **Stop before Stage B.** Do not ship adapter; diagnose data mix/hyperparameters or keep stock `BotPsy-0.8B` + Hermit harness |
| **Rollback (Production / Eval)** | Any adapter that regresses `blind100` full accuracy, `ask_user`/`decline` safety, or general chat | Revert to unadapted `qvac/BotPsy-0.8B` + `routeIntent` + `skill.normalize` (zero harness changes were made) |

---

## 8. Publishing and Artifacts (Private Hugging Face Hub)

Per repository rules, **real model weights, generated datasets, and real eval outputs are never committed to git**. All artifacts are published to **private Hugging Face Hub repositories** under the owner's account:

1. **Private Model Repo (`<owner>/hermit-botpsy-0.8b-lora`):**
   - PEFT LoRA adapter in `safetensors` format (`adapter_model.safetensors`, `adapter_config.json`, tokenizer/template metadata, `manifest.json`).
   - **Optional merged build:** Merged BF16 checkpoint + quantized **`Q4_K_M` GGUF** for on-device / `llama-server` testing, following **Tip 49** of `DojoCodingLabs/hermit` `docs/research/harness-sota-parity.md` (*"Ship one merged GGUF, not per-skill LoRAs"*).
2. **Private Dataset Repo (`<owner>/hermit-lora-synth-7.5k`):**
   - Filtered `train` (~5,063 expected) and `val` (~562 expected) splits plus the full 7,500-row `all_labeled` / `quarantine` audit table in **both Parquet and JSONL** formats.
   - Required columns: `id`, `language`, `clock`, `prompt`, `route_intent`, `teacher_a_tag`, `teacher_a_args_raw`, `teacher_b_tag`, `teacher_b_args_raw`, `decision_top`, `decision_probs_12way`, `selected_teacher`, `final_tag`, `final_args_normalized`, `status` (`kept`/`dropped`), `drop_reason`.
3. **Eval Reports (Private HF Repo or `evals/` folder in the private model repo):**
   - Per-run JSON/JSONL metrics, Stage A/B summary tables, per-family breakdowns, and contamination/calibration audit logs uploaded as files (never committed to git).

### 8.1 Model Card & Dataset Card Checklists

**Model Card Checklist:**
- [ ] Base model (`qvac/BotPsy-0.8B`, pinned SHA) and exact PEFT LoRA config (`r=16, alpha=32`, 10 text target modules).
- [ ] Exact training dataset link, version/SHA-256, and class counts.
- [ ] Evaluation summary (mean ± std over 3 seeds on `core40` and `blind100` across Stage A/B, plus general-chat probe).
- [ ] Intended use & explicit limits (closed 12-action menu; temporal math still requires `extractWhen`; not a general agent).
- [ ] License & attribution block (Apache 2.0 base/Teacher A; OpenMDW-1.1 notices for Bolt-E4B and Decision-8B).

**Dataset Card Checklist:**
- [ ] Generation method (synthetic bilingual blueprints, randomized clocks, no `core40`/`blind100` leakage).
- [ ] Exact labeling stack (`Qwen4-35B-A3B` NVFP4 + `Bolt-E4B-BF16` thinking ON with traces discarded + `Decision-8B-NVFP4`), agreement/tie-break rule (`0.50`/`0.65`), and Step 0 calibration results.
- [ ] Per-class raw counts, kept counts, disagreement rates, and drop reasons.
- [ ] Deduplication and n-gram anti-contamination audit results (max observed similarity vs 140 eval cases).
- [ ] License & attribution block (Apache 2.0 + OpenMDW-1.1; private repo, synthetic data only, no user PII).

### 8.2 License Notes

- **Base student (`qvac/BotPsy-0.8B`) & Teacher A (`Qwen4-35B-A3B`):** **Apache 2.0** (training outputs permitted; verify BotPsy derivative-license notice per Tip 50 before any public release).
- **Teacher B (`NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`) & Classifier (`NVIDIA-Nemotron-3.5-Decision-8B-NVFP4`):** **OpenMDW-1.1** (permits derivative/training use with attribution and notice preservation; verify Decision-8B's `LICENSE` file on HF at download time).

---

## 9. Risks and Mitigations

| Risk | Why it matters | Mitigation |
| --- | --- | --- |
| **NVFP4 quantization effects on Teacher A (`Qwen4-35B-A3B`)** | No published quality scores exist for `Qwen4` in NVFP4; CARouter's BFCL 78.8 / IFEval 79.8 are FP8-only (third-party, settings unstated). | Run Step 0b NVFP4 vs FP8 comparison on 50–100 prompts; fall back to FP8 (~60.2 GB, sequential unloading) if NVFP4 degrades (Gate 0a). |
| **`Qwen4-35B-A3B` being very token-hungry (thinking ON)** | With thinking enabled across 7,500 prompts, long reasoning traces can blow up runtime or truncate before the tool call. | Enforce a strict per-example thinking budget / `max_tokens` cap calibrated in Step 0b; strip and discard all reasoning traces; run Session 1 with disk/HF checkpointing. |
| **Correlated teacher errors** | Both teachers can fail identically on ambiguous phrasing or subtle Hermit rules, passing `T_A == T_B` with wrong labels. | Decision-8B independently gates agreed examples (`p(T) ≥ 0.50`); audit on ~562 synthetic val prompts (H4a); enforce `routeIntent` agreement where it acts. |
| **Disagreement rate too high** | Heavy disagreement on `ask_user`, `decline`, or `messaging` could push drops > 35% or class retention < 50%. | Log per-class disagreement and retention; never silently lower thresholds—top up prompts for starved classes or fix prompt ambiguity (Gate 1). |
| **Longer labeling pass at 7,500 prompts** | Raising from 4,000 to 7,500 raw prompts (1.875×) stretches Session 1 labeling to ~2.4–5.8 h depending on the thinking budget. | Calibrate thinking budget tightly on the Step 0b small batch, stream outputs to disk incrementally so work is resumable, and keep Session 1 (labeling) separate from Session 2 (train + eval). |
| **Decision-8B calibration or runtime drift** | Even in NVIDIA's published NVFP4 precision on Blackwell, domain shift on bilingual Hermit prompts can miscalibrate `0.50`/`0.65`. | Step 0a calibrates Decision-8B on 200–300 hand-labelled synthetic examples on every precision path (NVFP4 and BF16 fallback) plus the 140-case sanity check (Gate 0b). |
| **Filter removes hard boundary examples** | Disagreements cluster on `respond` / `ask_user` / skill boundaries; over-dropping causes confident-but-wrong calls. | Preserve quarantine table in HF dataset; enforce ≥ 50% per-class retention and compare A3 vs A2 on `ask_user`/`decline` (H4b). |
| **Arguments unchecked by Decision-8B** | Classifier only scores the 12-way action tag, not `contact` or `text` quality. | Strict `codeArguments` schema validation + Hermit normalizers; H2 measures raw arg quality; `extractWhen` owns all dates (H3). |
| **Co-resident KV cache OOM or vLLM incompatibility** | `Bolt-E4B` (`Gemma-4-E4B`) or `Decision-8B` (`trust_remote_code`) could hit version conflicts or tighter KV headroom under batching. | Verify exact serving stack and `gpu_memory_utilization` split in Step 0b; fall back to `transformers` for Bolt or sequential subprocesses if needed. |
| **Contamination** | Any tuning on `core40`/`blind100` breaks holdout integrity. | Thresholds fixed a priori; sweeps use synthetic val only; automated dedup + n-gram overlap guard fails CI on any collision. |

---

## 10. Decisions Log

| Date | Decision |
| --- | --- |
| 2026-12-15 | Switch from single teacher (`Qwen3.5-35B-A3B`) to two-teacher ensemble (`Qwen4-35B-A3B` + `NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`) with `NVIDIA-Nemotron-3.5-Decision-8B` as 12-way tag classifier and tie-breaker (`p ≥ 0.50` on agree, `p ≥ 0.65` and strictly higher on disagree). |
| 2026-12-15 | Reject Muse Ember 1.1 (Meta Model API terms §10.1(ix) prohibit training competing models) and Bolt 74B-A9B (~150 GB BF16, no 2-bit tool-calling scores). |
| 2026-12-15 | Run **all models locally** on Molab's confirmed **96 GB Blackwell GPU** (no external API providers for Qwen4 or Bolt): `Qwen4-35B-A3B` NVFP4 (~45.6 GB, vLLM + MTP-3; FP8 ~60.2 GB fallback), `Bolt-E4B` BF16 (~16 GB, local), `Decision-8B` NVFP4 (~7.09 GB, confirmed to fit co-resident) -> ~69 GB weights, ~27 GB KV cache headroom. |
| 2026-12-15 | Enable **thinking ON** for both teachers across all 4,000 prompts (dropping the thinking-low-on-disagreements proposal), enforce a per-example thinking budget, and **discard all reasoning traces** (keep only final action + args as SFT targets). |
| 2026-12-15 | Include Decision-8B calibration on 200–300 hand-labelled examples in the budget for **every precision path** (NVFP4 and BF16 fallback). |
| 2026-12-15 | Raise general chat to 25% (within Tip 46's 20–40% band) inside the base run; defer extra capabilities and new skills until the base run shows relative improvement. |
| 2026-12-15 | **4,000 base raised to 7,500 raw prompts** (~5,625 kept / ~5,063 train / ~562 val) to give multi-argument skills (`calendar_add`, `reply_message`, `remind`, `calendar_read`) and all remaining skills ~300+ kept train examples each (450 raw -> ~338 kept -> ~304 train) while keeping general chat at 24.0% (Tip 46). |
| 2026-12-15 | Publish adapters (PEFT safetensors + optional merged BF16 / Q4_K_M GGUF per Tip 49), datasets (Parquet + JSONL with full audit columns), and eval reports to **private Hugging Face Hub repos** under the owner's account (never commit real model results to git). |

---

## 11. Open Questions and Planned Phase 3 Deliverables

### Open Questions (Resolve in Step 0 Before Full 7,500-Prompt Run)
1. **Exact `Qwen4` NVFP4 thinking-token budget:** What cap (256 vs 384 vs 512 thinking tokens) maximizes tag/schema quality on the 50–100 prompt Step 0b batch while keeping Step 1a near ~85–140 min?
2. **`Bolt-E4B` serving backend on Molab:** Does the installed `vllm` build serve `NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` (`Gemma-4-E4B`) natively alongside `Qwen4` NVFP4, or does it fall back to batched `transformers`?
3. **Exact `Decision-8B` HF license file & `BotPsy-0.8B` derivative notice:** Confirm both files at download time before creating cards (Tip 50).
4. **Whether to run optional `B0` (`Qwen/Qwen3.5-0.8B` stock base control):** Decide after Stage A results.

### Planned Phase 3 Deliverables (Not Yet Implemented)
Once this plan is approved, Phase 3 will add:
1. `training/data_gen.py` — bilingual blueprint prompt generator (7,500 prompts, Tip 46 class mix, 450 raw/skill), internal dedup + anti-contamination guard against `core40.json`/`blind100.json`, Step 0 calibration/NVFP4-vs-FP8/timing runner, co-resident local labeling (`Qwen4-35B-A3B` NVFP4 vLLM + `Bolt-E4B-BF16` + `Decision-8B-NVFP4`), trace stripping, `routeIntent` + `extractWhen` normalization, `0.50`/`0.65` agreement filter, and Parquet + JSONL export.
2. `training/train_lora.py` — BF16 PEFT/TRL SFT trainer targeting `Qwen3_5ForConditionalGeneration` text layers with assistant-only loss masking and manifest logging.
3. `evals/baseline.py` `--adapter` flag — loads a PEFT LoRA adapter on top of `--model` for Stage A/B evaluation.
4. `notebooks/lora_train.py` — Molab-runnable marimo notebook (passing `marimo check`) structured for the two-session split (Session 1: Steps 0–3; Session 2: Steps 4–5 + private HF upload).
5. Unit tests covering prompt mix/dedup, overlap guard rejection, two-teacher agreement/tie-break edge cases, schema validation, trace stripping, and adapter loading.
