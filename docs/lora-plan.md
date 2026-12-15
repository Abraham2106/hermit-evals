# LoRA Feasibility Plan: Matching or Beating Hermit's Full Harness with a Stripped-Harness LoRA on `qvac/BotPsy-0.8B`

## 1. Goal, Primary Acceptance Gate, and Scaffolding Inventory

### 1.1 Primary Goal and Measured Baseline

On the 140 frozen Hermit evaluation cases (`core40` + `blind100`, pinned to `DojoCodingLabs/hermit@3b88b52`), running `evals/baseline.py --mode hermit_skills` in BF16 (`transformers==5.27.1`) with two-phase thinking (256 think + 512 reply), BotPsy sampling (`T=0.3`, `top_p=0.95`, `top_k=20`, `presence_penalty=1.5`, `seed=7`), and Hermit's `menu` prompt produces:

| Configuration | `core40` (full) | `blind100` (full) | Notes |
| --- | ---: | ---: | --- |
| Upstream Hermit reference (Q4_K_M, full harness) | 40/40 (100.0%) | 93/100 (93.0%) | `routeIntent` + `skill.normalize` + grammar |
| **`B-full` (Primary Baseline):** `evals/baseline.py` BF16, full harness (`--router` + `--normalize` + full `menu`) | 38/40 (95.0%) | 89/100 (89.0%) | Current production path (`3b88b52`); matches upstream within 2–4 pts |
| **`B-stripped` reference:** `evals/baseline.py` BF16, no router, no normalize | 36/40 (90.0%) | 66/100 (66.0%) | **-23 pts** on `blind100` without router/normalizers |

Roughly **23 points on `blind100`** come from the harness scaffolding—the parametrization and formalization layers (`routeIntent`, long prompt rules + worked examples, verbose trigger-phrase tool descriptions, normalizers, and repair/fallback loops)—rather than the 0.8B weights alone.

- **Primary Baseline (`B-full`):** Base `qvac/BotPsy-0.8B` + **full Hermit harness** (current production path at `DojoCodingLabs/hermit@3b88b52`).
- **Primary Target (`L-stripped`):** `qvac/BotPsy-0.8B` + **BF16 LoRA** + **stripped harness** (removing all scaffolding pieces classified below as movable into weights or droppable; keeping only hard safety/I/O/deterministic-clock code, with **`extractWhen` ON by default in code** and the `+/-extractWhen` toggle as an optional ablation).
- **Student inference mode:** Both training and evaluation of the LoRA student (`L-stripped`, optional `L-full`, and `B-stripped` control) run in **non-thinking mode (`enable_thinking=false`, empty `<think>\n\n</think>`)** so train and eval match byte-for-byte. **Thinking ON applies only to the two teachers** (`Qwen4-35B-A3B` and `Bolt-E4B`).
- **Primary Acceptance Gate (Non-inferiority or better on `hermit-evals` 140, `blind100` for headline reporting):**
  - **Non-inferiority margin *(Proposed)*:** **`Δ = -2.0 percentage points`** on `blind100` (`L-stripped ≥ B-full - 2.0 pts`, with point-estimate parity or superiority `L-stripped ≥ B-full` as the stretch target).
  - **Confidence interval method:** Existing **95% confidence intervals** (paired 3-seed evaluation across seeds `7, 42, 123` on `blind100` with 95% CIs; `L-stripped` must meet `L-stripped - B-full ≥ -2.0 pts` on the 3-seed mean with non-inferior 95% CI, and report `core40` alongside).
  - **Required metrics (all reported for `B-full`, `B-stripped`, `L-stripped`, and optional `L-full`):**
    1. **Action accuracy** (`choice_accuracy`),
    2. **Argument exact-match** (`full_accuracy`),
    3. **Schema-valid rate** (valid Qwen3.5 XML `<tool_call>` + `codeArguments` compliance on first try, zero repair retries),
    4. **Restraint** (no tool call when it shouldn't: `respond` out-of-scope refusals and `ask_user` missing-slot abstention, each within **≤ 2.0 pts** of `B-full` *(Proposed)*),
    5. **General-chat check** (Tip 46: 100-prompt bilingual general-chat + IF probe within **≤ 3.0 pts** of `B-full` *(Proposed)*).

**Scope boundary:** This base run stays fixed at **7,500 raw prompts** (raised from 4,000 so every skill reaches ~300+ kept train examples) and the **12 existing actions** (10 `firstWinSkills` + `respond` + `ask_user`). Extra capabilities (multi-turn injection/recovery trajectories, additional skills from `packages/skills/src/` such as mail, web, payments, intents, or multi-bot bus skills) are **explicitly deferred** until `L-stripped` demonstrates non-inferiority or relative improvement on the base run.

### 1.2 Harness Scaffolding Inventory (`DojoCodingLabs/hermit@3b88b52`)

Every scaffolding piece the model currently relies on, classified as **(a) Move into weights**, **(b) Must stay in code**, or **(c) Drop**, with justification against `PDR-009` (`docs/prd/hermit-prd.md:2103`) and `docs/research/harness-sota-parity.md`:

| Scaffolding Piece (Repo Evidence) | Class | Rationale & Justification vs `PDR-009` |
| --- | :---: | --- |
| **Phrase router (`routeIntent`, `HINTS`, `OUT_OF_SCOPE`, `tool_choice="required"`)** (`packages/model/src/intent-hints.ts`) | **(a) Move into weights** | Regex narrowing/forcing adds +11–15 pts today but is brittle across paraphrases and languages. *Goes further than `PDR-009`:* `PDR-009` / Tip 38 envisioned keeping the router/harness as runtime guardrails initially and ablating rules later (Tip 65); `L-stripped` removes `routeIntent` at inference directly. |
| **Learned n-gram router (`guessIntent`, `EXAMPLE_BANK`)** (`packages/model/src/router.ts`) | **(c) Drop** | 60–83% precision character n-gram fallback (`harness-diagnosis.md`); redundant once routing is in weights. |
| **Long system-prompt rules + 13 bilingual worked examples (`systemPrompt`, `EXAMPLES`)** (`packages/model/src/prompt.ts:53-112`) | **(a) Move into weights** | Costs prompt tokens and prefill latency on every phone. Replaced in `L-stripped` by a **compact, byte-stable stripped system prompt** (short persona, untrusted-data rule, clock line, compact tool list, zero worked examples). *Goes further than `PDR-009` / Tip 45*, which kept the full static block first. |
| **Verbose BFCL-style tool descriptions & trigger-phrase lists (`menuLine`)** (`packages/skills/src/catalog.ts`) | **(a) Move into weights** | Bilingual trigger lists (`"remember that...", "recuerda que..."`) cost ~560+ prompt tokens (`prompt.ts:95`). Compressed in `L-stripped` to minimal tool signatures (name + lean parameter names/types). *Goes further than `PDR-009`.* |
| **Non-temporal argument normalizers (`normalizeRemember`, `normalizeReply`, `normalizeReadMessages`, non-time `normalizeReminderCancel`)** (`packages/skills/src/normalize.ts`) | **(a) Move into weights** | Strips instruction wrappers (`"dile que..."`, `"anota que..."`) and fixes contact extraction. Aligns with `PDR-009` / Tip 38 (train on post-normalizer canonical targets) and goes further by removing them at `L-stripped` inference. |
| **Constrained JSON-schema fallback (`choiceSchema` in `port.ts:710`) & 3-strike repair loop (`repairSkillName`, `strikes` in `loop.ts:268-297`)** | **(a) Move into weights / (c) Drop fallback** | Forces valid tool calls when the model misfires, but breaks the DeltaNet KV cache (`harness-sota-parity.md:38`). `L-stripped` targets 0-retry valid native XML directly (keeping a single boundary schema validator so invalid calls never execute). |
| **Visible-reasoning & bare-action-name strippers (`stripVisibleReasoning`, `isBareActionName`, `claimsSuccess`)** (`prompt.ts:336-352`, `loop.ts:465-471`) | **(a) Move into weights** | Model is trained with masked empty think and clean replies; keeping cheap zero-latency defensive checks in production does not count as model scaffolding. |
| **Deterministic temporal math (`extractWhen`, `normalizeRemind`, `normalizeCalendarAdd`, `normalizeCalendarRead`)** (`packages/core`, `packages/skills/src/normalize.ts`) | **(b) Must stay in code *(ON by default in `L-stripped`)*** | Calendar arithmetic, relative weekdays, and DST boundaries are documented failure modes for small LLMs (`§5.1`, H3). **Stays ON in code by default** in `L-stripped`; testing `L-stripped` with `extractWhen` OFF is an optional per-piece ablation. |
| **Safety cage, biometric/signed approvals, `<untrusted>` sealing, signed hash-chained log, contact/conversationId lookup & I/O** (`packages/cage/src/policy.ts`, `packages/agent/src/loop.ts`, `resolvePeople`) | **(b) Must stay in code** | Non-negotiable security boundary (`VISION.md`: *"The model proposes. Code decides"*). Never moved into weights under `PDR-009` or this plan. |
| **Multi-intent clause planner & loop guards (`planIntents`, `maxSteps=4`, `doneThisTurn`)** (`intent-hints.ts:255`, `loop.ts:227, 318`) | **(b) Must stay in code** | Sub-1B multi-turn state machines belong in code (`harness-sota-parity.md:9`). |

---

## 2. Models (All Local on Molab 96 GB Blackwell)

Every model in the labeling, classification, training, and evaluation stack runs **locally on the Molab 96 GB Blackwell GPU**. No external API providers are used for any teacher or classifier.

### 2.1 Active Model Stack, Serving, and Memory Split

| Role & Model | Params (Total / Active) | Precision & Weights VRAM | Serving Stack | License & Published Benchmarks | Notes |
| --- | --- | --- | --- | --- | --- |
| **Teacher A:** `Qwen4-35B-A3B` (**thinking ON**, capped per-example budget) | 35B / 3B active MoE *(check in Step 0b whether hybrid)* | **NVFP4 (~45.6 GB)** primary; **FP8 (~60.2 GB)** fallback (BF16 ~113.6 GB does not fit) | **vLLM** (note: [CARouter](https://carouter.ai/benchmarks/models/qwen4-35b-a3b)'s published NVFP4 build used **vLLM + MTP-3**) | **Apache 2.0** (training outputs permitted). Artificial Analysis index: **23** (low/high reasoning) vs **14** (non-reasoning). **No published quality scores for NVFP4**; CARouter's **BFCL 78.8** / **IFEval 79.8** are for **FP8** (third-party; settings not stated) | Very token-hungry with thinking on; strict per-example thinking budget required. Labels with canonical menu order; disagreements re-asked with reversed menu. Reasoning traces discarded |
| **Teacher B:** `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` ([HF card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16), **`enable_thinking=True`**) | 8B total / 4B effective (built on `Gemma-4-E4B`) | **BF16 (~16.0 GB)** | **vLLM** primary (fallback: `transformers` batched generation if vLLM lacks `Gemma-4-E4B`/Bolt support; verified in Step 0) | **OpenMDW-1.1**; **BFCL-v3 68.51** per HF card | Independent second-family teacher; runs locally on Molab only. Labels with canonical menu order; disagreements re-asked with reversed menu. Reasoning traces discarded |
| **Action-tag classifier:** `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` | ~8B bidirectional decision model (no argument generation) | **NVFP4 (~7.09 GB)** primary; **BF16 (~16.0 GB)** tested head-to-head in Step 0a | **`transformers`** v5 (`trust_remote_code=True`, `decision` pipeline in **accuracy mode**, canonical tag order with **descriptive keys, not letters**) | **OpenMDW-1.1** (verify `LICENSE` file on HF repo at download time). NVIDIA publishes scores for **NVFP4** only; card reports **AA-Symmetry 48%** all-pass permutation rate (NVFP4 throughput mode) | Picks 1 of 12 actions with a 12-way probability vector from the prompt alone. **Not proven order-safe** ([arXiv 2612.17970](https://arxiv.org/abs/2612.17970)); **confirmed to fit co-resident**. Calibrated + 12-shift cyclic-shift checked (NVFP4 vs BF16) in Step 0a |
| **Student:** `qvac/BotPsy-0.8B` (base: `Qwen3.5-0.8B`) | 0.8B hybrid (18 Gated DeltaNet + 6 full-attn layers) | **BF16 (~1.6 GB weights / ~5.0–6.5 GB training peak)** | **PEFT + TRL** on `transformers` v5 (train) / **`transformers`** + `llama.cpp` GGUF (`evals/baseline.py`, eval) | **Apache 2.0** (verify BotPsy derivative-license notice per Tip 50 before any public release) | Trained and evaluated in isolated subprocess after labeling models are unloaded; final quant (`Q4_K_M` GGUF) evaluated end-to-end |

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
- **Menu-position balance (position-bias mitigation, [arXiv 2612.17970](https://arxiv.org/abs/2612.17970)):**
  - Keep a **byte-stable canonical menu** (exact harness order) in production and primary training so Qwen3.5's DeltaNet KV prefix cache stays valid.
  - Because every skill receives an equal **450 raw** prompts, the gold tool is **balanced across all 10 menu positions** (no positional skew toward the top or bottom of the menu).
  - Shuffling does not cure order sensitivity (the paper's Kev baseline still showed ~20% flips); if any menu-order augmentation is ever tested, cap it at **10–20% of training rows *(inference)*** and verify it does not regress canonical-menu accuracy.
- **Template ground truth:** The ~562 held-out synthetic validation prompts (10% stratified split) carry clean blueprint ground-truth action tags for H4a, the `0.35 / 0.50 / 0.65` CPU threshold sweep, the 300-item Decision cyclic-shift check, and the student menu-order robustness eval.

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

### Step 0 — Pre-Flight Calibration, Position-Bias Checks, NVFP4 vs FP8 Check, and Small-Batch Timing

Run **before** launching the 7,500-prompt pass:
1. **Decision-8B accuracy-mode calibration & 12-shift position-bias check (NVFP4 vs BF16, mandatory on every precision path):**
   - Configure `Decision-8B` in **accuracy mode** with a **fixed canonical tag order** (exact harness order) and **descriptive keys, not letter symbols** (`A/B/...`). Accurate vs fast mode does not isolate options, and NVIDIA's card reports only **48% AA-Symmetry** all-pass permutation rate (NVFP4 throughput mode; [arXiv 2612.17970](https://arxiv.org/abs/2612.17970)).
   - Run `evals/nemotron_decision.py --set all` once, unchanged, on the 140 frozen cases (report-only; thresholds are never tuned on `core40`/`blind100`).
   - **Hand-labelled calibration set (*Proposed*):** The **owner** (or one designated bilingual `es-419`/`en` annotator familiar with Hermit's 12 actions) hand-labels **240 stratified synthetic prompts** (20 per class across all 12 actions: 10 `es-419` + 10 `en`, never touching `core40`/`blind100`) in a plain CSV/JSONL sheet before Session 1 (~1.5–2.5 h of offline human annotation time at ~25–35 s/prompt). Compare **NVFP4 vs BF16** in accuracy mode on this set (ECE, accuracy at `0.35 / 0.50 / 0.65`, per-class recall).
   - **Cyclic-shift position-bias check (300 synthetic val items × 12 cyclic shifts, NVFP4 vs BF16):** Report:
     1. share of items with a **stable top tag** across all 12 shifts,
     2. share of items with a **stable keep decision at `p ≥ 0.50`**, and
     3. **per-tag flip rate**.
     If the keep decision flips often (Gate 0b: proposed **> 5% flip rate**), switch to **averaging probabilities over the 12 shifts** or **12 independent yes/no (`noul`) queries**, and re-sweep `0.35 / 0.50 / 0.65` on the adopted score. If NVFP4 trails BF16 beyond Gate 0b, use BF16 for Decision-8B.
2. **`Qwen4-35B-A3B` NVFP4 vs FP8 quality, menu-order stability & architecture check (50–100 prompts):**
   - Inspect `Qwen4-35B-A3B`'s `config.json` to confirm whether it is a **hybrid architecture** (affecting KV-cache prefix stability and position sensitivity).
   - Because **no published quality scores exist for `Qwen4` in NVFP4** (CARouter's BFCL 78.8 / IFEval 79.8 are for FP8 with unstated settings), compare NVFP4 (vLLM + MTP-3) vs FP8 (vLLM) on 50–100 synthetic prompts with thinking ON under both **canonical and reversed menu orders**.
   - Check action-tag agreement, XML/JSON schema validity rate, **menu-order flip rate**, and tokens/prompt. Proceed with NVFP4 if quality and order stability match FP8 within Gate 0a; otherwise switch to FP8 (~60.2 GB, sequential unloading).
3. **Small-batch timing & thinking-budget calibration (50–100 prompts):**
   - Verify co-resident VRAM split (~69 GB weights + ~27 GB KV cache) with `Qwen4` NVFP4 (vLLM) + `Bolt-E4B` BF16 (vLLM or `transformers` fallback) + `Decision-8B` NVFP4 (`transformers` v5, accuracy mode).
   - Measure actual tokens/prompt and wall time per 50 prompts for both teachers with thinking ON, and lock a strict **per-example thinking budget / `max_tokens` cap** (e.g., 256–512 thinking tokens + bounded reply) so `Qwen4` cannot ramble or truncate before the tool call.

### Steps 1–2 — Co-Resident Teacher Generation and Action-Tag Classification

With all three models loaded on the 96 GB Blackwell GPU (~69 GB weights, ~27 GB KV cache headroom):
- **Step 1a (Teacher A):** Run `Qwen4-35B-A3B` NVFP4 via **vLLM (+ MTP-3)** with **thinking ON**, **full harness context** (full `menu` prompt, rich bilingual `menuLine` descriptions, worked examples, canonical menu order), and the Step 0 per-example thinking budget on all 7,500 raw prompts. **Strip and discard all reasoning traces**; save only the final action tag and raw arguments to Teacher A JSONL.
- **Step 1b (Teacher B):** Run `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` locally on Molab with **`enable_thinking=True`**, **full harness context** (canonical menu order), and the Step 0 per-example budget on the same 7,500 prompts. **Strip and discard all reasoning traces**; save only the final action tag and raw arguments to Teacher B JSONL.
- **Step 1c (Reversed-menu disagreement check):** Re-ask **teacher disagreements (`T_A ≠ T_B`)**—or a stratified sample if disagreements are large—with a **reversed menu order** on both teachers. Treat order-dependent teacher answers (those whose tag flips when the menu is reversed) as **unreliable / dropped**, and **log the order-flip rate per class**.
- **Step 2 (Classifier):** Run `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` (or BF16 if Gate 0b selects it) in **accuracy mode** with **canonical descriptive-key tag order** (using single-pass or 12-shift average / 12 yes-no queries per Step 0a) on the same 7,500 prompts. It sees only the prompt, never either teacher's output or `routeIntent`. Save top choice + full 12-way probability vector to JSONL.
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

### 5.1 Key Research Foundations (Phase 1 + Official LoRA Guides)

- **BF16 LoRA over QLoRA for 0.8B:** `BotPsy-0.8B` is only ~1.6 GB in BF16; Unsloth explicitly warns against 4-bit QLoRA on Qwen3.5, and 4-bit quantization slows matmuls while adding noise disproportionate at sub-1B scale.
- **All linear layers across all 24 blocks (`Qwen3_5ForConditionalGeneration`):** 18 of 24 text layers are `linear_attn` (Gated DeltaNet) and 6 are `self_attn`. Following *LoRA Without Regret* (Thinking Machines / TRL) and Qwen3.5 guides (Unsloth, ms-swift), we target **every** text linear layer—including all 5 GDN projections (`in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj`), all 4 attention projections, and all 3 MLP projections—while excluding the vision encoder, embeddings, and `lm_head`. We include a **GDN-on vs attention+MLP-only** ablation arm to measure GDN's exact contribution.
- **Temporal math stays in code:** Small and large LLMs alike fail on calendar arithmetic and DST offsets (`Code-Temporal`, `nl2time`, `ZhToolLocale`); `extractWhen` remains the source of truth for ISO timestamps.
- **Non-thinking student SFT & eval (masked empty think block, `enable_thinking=false`):** Render student training rows with the exact stripped chat template (`enable_thinking=false`, byte-diffed against `L-stripped` inference) and mask the empty `<think>\n\n</think>` prefix so loss is computed **only** on assistant action + args + EOS. Student evaluation uses the **same non-thinking mode** (`enable_thinking=false`, empty think); thinking ON applies **only to the teachers**.

### 5.2 Exact LoRA Hyperparameters (with Sources; Inferences Marked)

| Parameter | Adopted Value | Source / Basis |
| --- | --- | --- |
| Base model & precision | `qvac/BotPsy-0.8B`, **BF16 LoRA (no QLoRA)** | Unsloth Qwen3.5 guide (warns against 4-bit on Qwen3.5); Gemma LoRA & NeMo AutoModel guides |
| Library stack | **`transformers` v5** + HF PEFT + TRL `SFTTrainer` | HF PEFT / TRL SFT docs; matches `evals/baseline.py` (`transformers==5.27.1`) |
| Target modules (all 24 text blocks, excluding vision encoder) | Attention (`self_attn`, 6 blocks): `q_proj, k_proj, v_proj, o_proj`<br>GDN (`linear_attn`, 18 blocks): `in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj`<br>MLP (24 blocks): `gate_proj, up_proj, down_proj` | Thinking Machines *LoRA Without Regret* (all linear layers); Unsloth & ms-swift Qwen3.5 guides; Bolt E2B PEFT recipe. *Note:* if ever served unmerged in vLLM, adapt `in_proj_qkv` and `in_proj_z` together (vLLM issue #47639). Ablate **GDN-on vs attention+MLP-only** |
| Embeddings & `lm_head` | **Frozen (not trained)** | Tied embeddings on `Qwen3.5-0.8B` ***(inference)*** |
| Rank & alpha convention | **`r = 32`, `lora_alpha = 64`** (**`alpha = 2r`** convention adopted consistently over TML's fixed `alpha = 32`); sweep `r ∈ {16, 32, 64}` with `alpha = 2r` | HF PEFT / Unsloth / NeMo AutoModel conventions; TML *LoRA Without Regret* (`r` capacity scaling) |
| Dropout | `lora_dropout = 0.05` | Standard PEFT regularization for ~5k narrow SFT rows ***(inference)*** |
| Learning rate & schedule | **`2e-4`** (sweep `{1e-4, 2e-4, 4e-4}`), **5% warmup then cosine decay** | TML *LoRA Without Regret* (higher LR for LoRA than full FT); Meta Muse / TRL SFT |
| Optimizer & weight decay | `adamw_torch_fused` (or `adamw_8bit`), `weight_decay = 0.01` | Standard PEFT/TRL SFT recipe |
| Epochs & early stopping | **2–3 epochs** with **early stop on synthetic val loss** | Biderman et al. (*LoRA Learns Less and Forgets Less*) + TRL SFT |
| Effective batch size | **`16` (range `16–32`)** (`per_device=4`, `grad_accum=4`) — **do not grow just because VRAM is free** | TML *LoRA Without Regret* (LoRA tolerates large batches poorly) |
| Max sequence length | **Measure longest rendered prompt first** (menu + turn + target) and set `max_seq_len` with **zero truncation** (expected ~1,536–2,048) | Unsloth / TRL SFT (`gradient_checkpointing=True`, `use_reentrant=False`) |
| Loss masking | **Assistant action + args + EOS only**; system, tools, user, **and the empty `<think>\n\n</think>` prefix are masked (`-100`)** | TRL SFT assistant-only completion masking; avoids wasting gradient on boilerplate think tags |
| Chat template | **Stripped, byte-stable target prompt/format** (what `L-stripped` sees at inference) with **`enable_thinking=false`**, **byte-diffed** against the `L-stripped` eval harness (while teachers generate labels with full harness context) | Exact train/inference parity (`L-stripped`); DeltaNet KV-cache stability (`harness-sota-parity.md` Priority 0) |
| Merge & export | **Merge in BF16 -> convert to GGUF -> quantize (`Q4_K_M`)**; run full eval on the **exact shipped quant**; verify `llama.cpp` Qwen3.5 GDN support | `llama.cpp` `convert_lora_to_gguf.py` / `convert_hf_to_gguf.py`; Hermit Tip 49 |
| Seeds | `7`, `42`, `123` (3 seeds per core arm) | Reports mean ± std and min–max spread |

### 5.3 Chat Template and Stripped SFT Format (Byte-Stable)

- **Teacher vs student prompt asymmetry:** Both teachers (`Qwen4-35B-A3B` and `Bolt-E4B`) generate labels with **full harness context** (full `menu` prompt, rich bilingual `menuLine` descriptions, and worked examples) so label accuracy is maximized. **Student SFT training rows are rendered with the exact STRIPPED prompt/format** that `L-stripped` will see at inference:
  - Short static persona + untrusted-text rule (no 13 worked examples, no verbose trigger-phrase lists),
  - Compact canonical tool signatures in fixed order (tool name + lean parameter names/types),
  - **Byte-stable prefix** across turns and routes (matching `stableSystemPrompt` / Qwen3.5 DeltaNet KV-cache rules), rendered with `enable_thinking=false` and **byte-diffed** against the `L-stripped` inference path before training.
- **Assistant SFT target format (empty think prefix masked to `-100`; loss on action + args + EOS only; reasoning traces discarded):**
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
- **Student inference setting (eval):** **Non-thinking mode (`enable_thinking=false`, empty `<think>\n\n</think>`)**, matching training exactly, with BotPsy sampling (`T=0.3`, `top_p=0.95`, `top_k=20`, `presence_penalty=1.5`) and a 512-token reply budget. **Thinking ON applies only to the two teachers** (`Qwen4-35B-A3B` and `Bolt-E4B` in Steps 1a–1b), never to the LoRA student.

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
| **Offline prep — Hand-labelled Decision calibration set *(Proposed)*** | Human annotator (owner / bilingual reviewer; 0 GPU) | **~1.5–2.5 h** human time offline (240 prompts = 20/class, ~25–35 s/prompt; **unmeasured estimate**) | Completed before Session 1 |
| **Step 0a — Decision-8B accuracy-mode calibration + 12-shift cyclic-shift check (NVFP4 vs BF16)** | `Decision-8B` NVFP4 (~7.09 GB) then BF16 (~16.0 GB) | **~15–25 min** (140-case sanity + 240 hand-labelled calibration + 300 val × 12 shifts = 3,600 forward passes × 2 precisions; **unmeasured estimate**) | Required before Step 1 (Gate 0b) |
| **Step 0b — Qwen4 NVFP4 vs FP8 + menu-order stability + hybrid check + teacher timing** | `Qwen4` NVFP4 (~45.6 GB) + `Bolt-E4B` BF16 (~16 GB) + `Decision-8B` NVFP4 (~7.09 GB) ≈ **~69 GB weights + ~27 GB KV cache** | **~12–20 min** (50–100 prompts × canonical/reversed menu for NVFP4 vs FP8 + timing both teachers with thinking ON; **unmeasured estimate**) | Sets per-example thinking budget (Gate 0a) |
| **Step 1a — Teacher A bulk labeling (`Qwen4-35B-A3B` NVFP4, vLLM + MTP-3, thinking ON)** | Co-resident (~69 GB weights, ~27 GB KV cache) | **~85–225 min** for 7,500 prompts (heavily dependent on thinking budget; FP8 fallback slower; **unmeasured estimate**) | Extrapolated from Step 0b |
| **Step 1b — Teacher B bulk labeling (`Bolt-E4B-BF16`, `enable_thinking=True`, local)** | Co-resident (~69 GB weights, ~27 GB KV cache) | **~40–85 min** for 7,500 prompts (**unmeasured estimate**) | Extrapolated from Step 0b |
| **Step 1c — Reversed-menu re-ask on teacher disagreements (or sample)** | Co-resident (~69 GB weights, ~27 GB KV cache) | **~10–25 min** (proportional to disagreement rate; **unmeasured estimate**) | Logs per-class order-flip rate |
| **Step 2 — Action-tag classification (`Decision-8B-NVFP4`, accuracy mode, local)** | Co-resident (~69 GB weights, ~27 GB KV cache) | **~4–10 min** single-pass (or **~30–60 min** if 12-shift averaging / 12 yes-no queries triggered by Gate 0b; **unmeasured estimate**) | Unload all 3 models after Step 2 |
| **Step 3 — Merge, schema check, agreement filter & overlap guard** | CPU only (0 GB VRAM) | **~1–2 min** (**unmeasured estimate**) | Hard CI/guardrail checks (Gate 1) |
| **Step 4 — Student LoRA training (`BotPsy-0.8B`, BF16 `r=32`, ~950 steps, 9 core runs)** | ~5.0–6.5 GB VRAM | **~30–45 min** (~3–5 min/run × 9 runs; add ~15–25 min for optional rank/LR/GDN-ablation runs; **unmeasured estimate**) | Time 10–20 steps on small batch first |
| **Step 5 — Ablation eval (`B-full`, `B-stripped`, `L-stripped`, optional `L-full`/per-piece) + menu-order + shipped GGUF quant eval** | ~3–5 GB VRAM | **~65–120 min** (Stage A 9 runs ≈ ~27 min + core Stage B `B-full`/`B-stripped`/`L-stripped`/`L-full` 9 new runs ≈ ~27 min + menu-order robustness on val ≈ ~5–10 min + `Q4_K_M` GGUF eval ≈ ~5–10 min + optional per-piece scaffolding ablations ≈ ~15–30 min; **unmeasured estimate**) | Time 10–20 cases on small batch first |

**Honest total end-to-end GPU budget:**
- **Clearly exceeds 2 hours in a single pass:** **~4.5–9.0 hours** GPU wall time (~262–557 min compute + ~10 min initial model downloads/loads; add ~30–50 min if Gate 0b triggers 12-shift Decision averaging). This still fits inside Molab's 12-hour session limit, **making the two-session split strongly recommended**.
- **How to control or trim runtime:**
  1. **Use the two-session split (`§4`):** Session 1 (Steps 0–3, one-time labeling + HF upload: **~2.9–6.5 h** depending on thinking budget and Decision mode) + Session 2 (Steps 4–5, training + Stage A/B + order/GGUF checks: **~1.7–2.8 h**).
  2. **Tight per-example thinking budget:** cap thinking tokens (e.g., low reasoning / 256–512 tokens) calibrated in Step 0b to keep Steps 1a+1b toward the lower ~2.0–2.5 h end.
  3. **Reuse existing `B-full` / `B-stripped` seed-7 runs** and skip optional `L-full` or per-piece ablations if `L-stripped` already clears Gate 2 cleanly (saves ~15–35 min in Session 2).
  4. **Prune dominated Stage A arms:** run 1 seed on A1/A2/A3 first and commit 3 seeds only to the top two finalists (saves ~15–20 min in Session 2 -> brings Session 2 to **~1.7–2.0 h**).

---

## 7. Verification, Hypotheses, Ablation Matrix, and Gates

### 7.1 Testable Hypotheses (Mean Over 3 Seeds on `blind100`)

| ID | Hypothesis | Quantitative Pass Criterion |
| --- | --- | --- |
| **H1 (Primary Non-Inferiority & Label Source)** | `L-stripped` (LoRA + stripped harness, `extractWhen` ON in code) matches or beats `B-full` (base + full harness) without the router, few-shots, verbose tool descriptions, or non-temporal normalizers, and teacher/hybrid labels beat `routeIntent`-only labels. | (a) Best `L-stripped` meets the primary non-inferiority gate vs `B-full` on `blind100`: **`L-stripped ≥ B-full - 2.0 pts`** *(Proposed)* on action accuracy (`choice_accuracy`) and arg exact-match (`full_accuracy`, 3-seed mean with 95% CIs), while beating `B-stripped` by **≥ +10.0 pts** on `choice_accuracy`. (b) `hybrid` (or `teacher`-only) `L-stripped` beats `routeIntent`-only `L-stripped` by **≥ 2 percentage points** on `blind100` `choice_accuracy`. |
| **H2 (Non-Temporal Argument Formatting)** | Tag-filtered teacher/hybrid labels teach clean non-temporal argument formatting (`remember.fact`, `reply_message.text`, `read_messages.contact`, valid XML) directly in weights without non-temporal normalizers. | On non-temporal families (`memory`, `messaging`, `ask`, `chat`, `decline`), `L-stripped` stays within **≤ 2.0 percentage points** of `B-full` (and within **≤ 3.0 percentage points** of optional `L-full`). |
| **H3 (Deterministic Temporal Math `extractWhen` Stays in Code)** | Relative-date and calendar arithmetic still degrades without `extractWhen` even after LoRA training with randomized synthetic clocks. | In the optional `-extractWhen` ablation on `L-stripped`, turning `extractWhen` OFF drops `blind100` `time` and `calendar` full accuracy by **≥ 10 percentage points** vs default `L-stripped` (`extractWhen` ON), confirming temporal math stays in code. |
| **H4 (Two-Teacher + Decision Filter Value)** | Combining `Qwen4-35B-A3B` + `Bolt-E4B` with Decision-8B (`0.50` agree / `0.65` tie-break) improves label quality without starving classes. | (a) CPU-only on the ~562 synthetic val prompts with blueprint ground truth: kept-label tag accuracy **≥ 98%** and **≥ 1 pt above** unfiltered single-teacher, with **≥ 70% overall retention**, **≥ 50% per-class retention** (≥ 225 kept / ≥ 203 train per skill), and per-class disagreement rates logged. (b) Downstream: A3 beats A2 on `blind100` `choice_accuracy` by **≥ 1 pt**, or is within **0.5 pt** with equal-or-better `respond`/`ask_user` accuracy on fewer examples. |

### 7.2 Ablation Matrix (Seeds `7, 42, 123`)

Report **mean ± std (and min–max spread)** for `choice_accuracy`, `full_accuracy`, per-family accuracy, general-chat/IF probe retention (Tip 46), tag-filter drop rates (overall & per class), and truncation rates (`tool_call_truncated`; plus `think_truncated` on the production `B-full` baseline). All student arms (`B-stripped`, `L-stripped`, optional `L-full`) run in **non-thinking mode (`enable_thinking=false`)** matching training, with **`extractWhen` ON by default** in `L-stripped` and `B-stripped`.

**Stage A — Label-source comparison (H1, H4b; 3 seeds each, stripped harness with `extractWhen` ON, `enable_thinking=false`):**

| # | Model / Label Source | Harness Mode | Purpose |
| --- | --- | --- | --- |
| A1 | LoRA on `BotPsy-0.8B` (`routeIntent`-only labels) | Stripped (`extractWhen` ON) | Ceiling of distilling rules alone |
| A2 | LoRA on `BotPsy-0.8B` (`teacher`-only: `Qwen4-35B-A3B` NVFP4) | Stripped (`extractWhen` ON) | Pure single-teacher distillation |
| A3 | LoRA on `BotPsy-0.8B` (`hybrid`: `routeIntent` + `Qwen4` + `Bolt-E4B` + Decision-8B `0.50`/`0.65`) | Stripped (`extractWhen` ON) | Primary candidate; A3 vs A2 isolates two-teacher + Decision filter (H4b) |

**Stage B — Primary Non-Inferiority Matrix (`B-full` vs `B-stripped` vs `L-stripped` vs optional `L-full`, 3 seeds each):**

| Arm | Model | Harness Mode | Role & Purpose |
| --- | --- | --- | --- |
| **`B-full`** | Base `qvac/BotPsy-0.8B` | **Full harness** (`--router`, `--normalize`, full `menu`, production `3b88b52` path) | **Primary baseline** (seed 7: 38/40, 89/100) |
| **`B-stripped`** | Base `qvac/BotPsy-0.8B` | **Stripped harness** (`extractWhen` ON, no router, no non-temporal normalizers, compact prompt/tools, `enable_thinking=false`) | **Scaffold control** — proves the scaffolding matters on the base model |
| **`L-stripped`** | **Winning LoRA** (from Stage A) | **Stripped harness** (`extractWhen` ON by default, `enable_thinking=false`) | **Primary target** — must meet non-inferiority (`≥ B-full - 2.0 pts` proposed margin, 95% CI) across action accuracy, arg exact-match, schema-valid rate, restraint, and general chat |
| **`L-full`** *(optional)* | **Winning LoRA** | **Full harness** (`enable_thinking=false`) | Checks zero regression when scaffolding is left enabled |
| **Per-piece ablation** *(optional, if time allows)* | **Winning LoRA** | Stripped + toggle one piece at a time (`-extractWhen`, `+routeIntent`, `+rich menuLine`) | Optional H3 check (`+/-extractWhen`) and per-piece attribution for any scaffolding piece 0.8B cannot absorb |

**Required post-Stage-B verification checks (on the winning LoRA):**
1. **Menu-order robustness eval on synthetic val ([arXiv 2612.17970](https://arxiv.org/abs/2612.17970)):** Evaluate the winning LoRA on synthetic val under (a) canonical menu order, (b) reversed menu order, (c) 12 cyclic shifts, and (d) random permutations. Report accuracy **by gold menu position**. *Proposed acceptance gap (set a priori):* mean drop from canonical to reversed/shifted **≤ 3.0 percentage points**, and max–min accuracy spread across gold positions **≤ 5.0 percentage points**.
2. **Full eval on the exact shipped `Q4_K_M` GGUF quant:** Merge winning LoRA in BF16 -> convert to GGUF (`llama.cpp`, verifying Qwen3.5 GDN layer support first) -> quantize to `Q4_K_M` -> run full `core40` + `blind100` eval via `llama-server`. *Proposed acceptance bar:* `Q4_K_M` stays within **≤ 2.0 percentage points** of BF16 LoRA on `blind100`.
3. **General-chat / IF probe (Tip 46):** Run a 100-prompt bilingual (`50 es-419 / 50 en`) general-chat + instruction-following probe outside Hermit's tools before and after LoRA. *Proposed acceptance bar:* pass rate within **≤ 3.0 percentage points** of unadapted `qvac/BotPsy-0.8B`.

**Optional controls & ablations (outside the core Stage A/B budget):**
- **GDN target-module ablation (1 seed on winning label source):** All 12 modules (**GDN-on**: attention + GDN + MLP) vs **attention+MLP only** (7 modules) to verify GDN LoRA's gain on `Qwen3.5-0.8B`.
- **Rank / LR sweep (1 seed on winning label source):** `r ∈ {16, 32, 64}` (`alpha = 2r`) and `lr ∈ {1e-4, 2e-4, 4e-4}` if default `r=32, lr=2e-4` underfits or overfits.
- **B0 (`Qwen/Qwen3.5-0.8B` stock base control, 1 seed):** Compare LoRA on stock `Qwen3.5-0.8B` vs `qvac/BotPsy-0.8B` if BotPsy's derivative-license check (Tip 50) or forgetting metrics raise concerns.
- **`B-full` non-thinking reference (1 seed):** Base `qvac/BotPsy-0.8B` + full harness with `enable_thinking=false` to isolate the thinking-vs-non-thinking delta on `B-full`.

### 7.3 Stop Gates and Rollback Plan

| Gate | Trigger / Condition *(numeric thresholds marked Proposed)* | Action / Rollback |
| --- | --- | --- |
| **Gate 0a (NVFP4 vs FP8)** | `Qwen4` NVFP4 shows **> 2.0 pt** tag drop, elevated schema failure, or **> 3.0 pt** higher reversed-menu flip rate vs FP8 on Step 0b sample *(Proposed)* | Roll back Teacher A to **FP8 (~60.2 GB, vLLM)** with sequential stage unloading |
| **Gate 0b (Decision calibration & position bias)** | *(Proposed):* (a) 140-case sanity choice accuracy **< 85%** (or > 5 pts below Teacher A on Step 0b sample); (b) on 240 hand-labelled examples, **ECE > 0.08** or kept-label accuracy at `p ≥ 0.50` **< 95%**; (c) on 300-item 12-shift cyclic check, keep-decision flip rate at `p ≥ 0.50` **> 5%**; (d) NVFP4 trails BF16 by **> 2.0 pts** on stability or calibration accuracy | On (c): switch Decision to **12-shift probability averaging** or **12 yes/no queries** and re-sweep `0.35/0.50/0.65`. On (d): run Decision in **BF16**. On (a)/(b) failure: demote Decision to diagnostic-only and fall back to A2 or two-teacher agreement-only |
| **Gate 1 (Dataset health, Step 3)** | Overall drop > 35% (< 4,875 kept), any class < 50% retention (< 225 kept for any skill), H4a val accuracy < 98%, or any contamination guard failure | **Stop before training.** Fix prompt ambiguity or top up starved classes; never silently lower thresholds |
| **Gate 2 (Stage A & Primary Non-Inferiority Gate)** | *(Proposed):* (a) Stage A: Best `L-stripped` beats `B-stripped` by **≥ +10.0 pts** on `blind100` `choice_accuracy`. (b) Primary Gate: `L-stripped` achieves **non-inferiority vs `B-full`** within **`Δ = -2.0 pts`** (95% CI, 3 seeds) on `blind100` action accuracy and arg exact-match, schema-valid rate **≥ `B-full` - 1.0 pt**, restraint (`respond`/`ask_user`) within **≤ 2.0 pts** of `B-full`, and general-chat/IF probe within **≤ 3.0 pts** of `B-full` | If Stage A fails: stop before Stage B and diagnose. If `L-stripped` misses `B-full` solely on a specific unlearnable piece (e.g., `time`/`calendar` date math in H3), keep that piece in deterministic code, re-verify, and record it in the Decisions Log; otherwise keep `B-full` |
| **Rollback (Production / Eval)** | Any adapter (BF16 or `Q4_K_M` GGUF) that regresses `blind100` full accuracy, `ask_user`/`decline` safety, menu-order stability, or general chat | Revert to unadapted `qvac/BotPsy-0.8B` + `routeIntent` + `skill.normalize` (zero harness changes were made) |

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
- [ ] Base model (`qvac/BotPsy-0.8B`, pinned SHA) and exact PEFT LoRA config (`r=32, alpha=64`, all 12 text target modules across 24 blocks).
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
| **Scaffolding pieces unlearnable at 0.8B (e.g., exact calendar/date arithmetic, DST)** | Even with 7,500 prompts and randomized clocks, a 0.8B model may fail exact ISO timestamp arithmetic (`time` and `calendar` families, H3) or complex contact/ID resolution without code support. | `extractWhen` stays ON in code by default in `L-stripped` (optional `-extractWhen` ablation tests H3). **Fallback:** keep any other proven unlearnable piece in deterministic code and record the boundary in the Decisions Log rather than accepting silent accuracy loss. |
| **Position bias in Decision-8B, teachers, and student ([arXiv 2612.17970](https://arxiv.org/abs/2612.17970))** | Decision-8B's card reports only 48% AA-Symmetry all-pass permutation rate (NVFP4 throughput mode); accurate vs fast mode does not isolate options. Hybrid/small students and teachers can also prefer top/bottom menu slots. | Run Decision in **accuracy mode** with canonical descriptive keys; run the **12-shift cyclic check** (NVFP4 vs BF16) in Step 0a and fall back to 12-shift averaging or 12 yes/no queries if keep flips > 5%; re-ask teacher disagreements with reversed menu (Step 1c); balance gold tools equally across all 10 positions; run the student menu-order robustness eval. |
| **GGUF / `llama.cpp` Qwen3.5 GDN conversion or quant drift** | Merging BF16 LoRA and quantizing to `Q4_K_M` GGUF can lose accuracy or hit unsupported GDN tensor rules in `llama.cpp`; serving unmerged in vLLM has issue #47639 if `in_proj_qkv`/`in_proj_z` are split. | Merge in BF16 before GGUF conversion, verify `llama.cpp` Qwen3.5 GDN support before export, always adapt `in_proj_qkv` + `in_proj_z` together, and run the full 140-case eval on the exact shipped `Q4_K_M` quant. |
| **Contamination** | Any tuning on `core40`/`blind100` breaks holdout integrity. | Thresholds fixed a priori; sweeps use synthetic val only; automated dedup + n-gram overlap guard fails CI on any collision. |

---

## 10. Decisions Log

| Date | Decision |
| --- | --- |
| 2026-12-15 | Switch from single teacher (`Qwen3.5-35B-A3B`) to two-teacher ensemble (`Qwen4-35B-A3B` + `NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`) with `NVIDIA-Nemotron-3.5-Decision-8B` as 12-way tag classifier and tie-breaker (`p ≥ 0.50` on agree, `p ≥ 0.65` and strictly higher on disagree). |
| 2026-12-15 | Reject Muse Ember 1.1 (Meta Model API terms §10.1(ix) prohibit training competing models) and Bolt 74B-A9B (~150 GB BF16, no 2-bit tool-calling scores). |
| 2026-12-15 | Run **all models locally** on Molab's confirmed **96 GB Blackwell GPU** (no external API providers for Qwen4 or Bolt): `Qwen4-35B-A3B` NVFP4 (~45.6 GB, vLLM + MTP-3; FP8 ~60.2 GB fallback), `Bolt-E4B` BF16 (~16 GB, local), `Decision-8B` NVFP4 (~7.09 GB, confirmed to fit co-resident) -> ~69 GB weights, ~27 GB KV cache headroom. |
| 2026-12-15 | Enable **thinking ON** for both teachers across the full dataset (originally 4,000 raw prompts; carried over when the base pool was raised to 7,500 on 2026-12-15; student stays non-thinking `enable_thinking=false` in both train and eval), enforce a per-example thinking budget, and **discard all reasoning traces** (keep only final action + args as SFT targets). |
| 2026-12-15 | Include Decision-8B calibration on 200–300 hand-labelled examples in the budget for **every precision path** (NVFP4 and BF16 fallback). |
| 2026-12-15 | Raise general chat into Tip 46's 20–40% band inside the base run (initially 25.0% = 1,000/4,000 raw; rebalanced to 24.0% = 1,800/7,500 raw on 2026-12-15 when scaling every skill to 450 raw); defer extra capabilities and new skills until the base run shows relative improvement. |
| 2026-12-15 | **4,000 base raised to 7,500 raw prompts** (~5,625 kept / ~5,063 train / ~562 val) to give multi-argument skills (`calendar_add`, `reply_message`, `remind`, `calendar_read`) and all remaining skills ~300+ kept train examples each (450 raw -> ~338 kept -> ~304 train) while keeping general chat at 24.0% (Tip 46). |
| 2026-12-15 | **LoRA guides & position-bias updates (superseding prior defaults):** (1) Include all 5 GDN projections (`in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj`) across all 24 text blocks (previously skipped `in_proj_a`/`in_proj_b`), freeze embeddings/`lm_head`, and add a GDN-on vs attention+MLP-only ablation. (2) Raise default rank from `r=16, alpha=32` to **`r=32, alpha=64`** (`alpha = 2r` convention; sweep `r ∈ {16,32,64}`, `lr ∈ {1e-4,2e-4,4e-4}`, 2–3 epochs with early stop, effective batch 16–32). (3) Mask the empty `<think>\n\n</think>` prefix so loss applies only to action + args + EOS; byte-diff template with `enable_thinking=false`; measure `max_seq_len` for zero truncation; require full eval on shipped `Q4_K_M` GGUF. (4) Run Decision-8B in **accuracy mode** with canonical descriptive keys, add the 300-item **12-shift cyclic-shift check** (NVFP4 vs BF16), reversed-menu re-ask on teacher disagreements, and student menu-order robustness eval ([arXiv 2612.17970](https://arxiv.org/abs/2612.17970)). (5) Propose concrete owner-annotated 240-example calibration plan and numeric thresholds for Gate 0b, Gate 2, and the general-chat probe. |
| 2026-12-15 | **Primary goal & acceptance gate:** `L-stripped` (BotPsy + LoRA + stripped harness) must be **equal to or better than `B-full`** (base BotPsy + full harness at `3b88b52`) on `hermit-evals` 140 (`blind100` headline, proposed non-inferiority margin **`Δ = -2.0 pts`** with existing 95% CIs across action accuracy, arg exact-match, schema-valid rate, restraint, and general chat). Student SFT is rendered with the **stripped, byte-stable prompt/format** while teachers label with full harness context. Added full scaffolding inventory (`§1.2`) and fallback rule: any piece proven unlearnable at 0.8B (e.g., exact date arithmetic via `extractWhen`) stays in code and is recorded here. |
| 2026-12-15 | Publish adapters (PEFT safetensors + optional merged BF16 / Q4_K_M GGUF per Tip 49), datasets (Parquet + JSONL with full audit columns), and eval reports to **private Hugging Face Hub repos** under the owner's account (never commit real model results to git). |

---

## 11. Open Questions and Planned Phase 3 Deliverables

### Open Questions & Owner Dependencies (Resolve Before Session 1)
1. **Owner annotation before Session 1 (~1.5–2.5 h):** Hand-label **~240 synthetic bilingual prompts** (20 per class across the 12 actions) for Step 0a `Decision-8B` calibration before launching the full 7,500-prompt labeling run.
2. **Owner approval of proposed thresholds:** Confirm or adjust all thresholds marked *(Proposed)* before Session 1/2—specifically the primary non-inferiority margin (**`Δ = -2.0 pts`** on `blind100`), restraint (**`≤ 2.0 pts`**) and general-chat/IF (**`≤ 3.0 pts`**) tolerances, Gate 0a/0b calibration & position-bias cutoffs, Gate 2 Stage A floor (**`≥ +10.0 pts`** over `B-stripped`), menu-order gap (**`≤ 3.0 pts`**), and `Q4_K_M` quant gap (**`≤ 2.0 pts`**).
3. **Exact `Qwen4` NVFP4 thinking-token budget:** What cap (256 vs 384 vs 512 thinking tokens) maximizes tag/schema quality on the 50–100 prompt Step 0b batch while keeping Step 1a near ~85–140 min?
4. **`Bolt-E4B` serving backend on Molab:** Does the installed `vllm` build serve `NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` (`Gemma-4-E4B`) natively alongside `Qwen4` NVFP4, or does it fall back to batched `transformers`?
5. **Exact `Decision-8B` HF license file & `BotPsy-0.8B` derivative notice:** Confirm both files at download time before creating cards (Tip 50).
6. **Whether to run optional `B0` (`Qwen/Qwen3.5-0.8B` stock base control):** Decide after Stage A results.

### Planned Phase 3 Deliverables (Not Yet Implemented)
Once this plan is approved, Phase 3 will add:
1. `training/data_gen.py` — bilingual blueprint prompt generator (7,500 prompts, Tip 46 class mix, 450 raw/skill), internal dedup + anti-contamination guard against `core40.json`/`blind100.json`, Step 0 calibration/NVFP4-vs-FP8/timing runner, co-resident local labeling (`Qwen4-35B-A3B` NVFP4 vLLM + `Bolt-E4B-BF16` + `Decision-8B-NVFP4`), trace stripping, `routeIntent` + `extractWhen` normalization, `0.50`/`0.65` agreement filter, and Parquet + JSONL export.
2. `training/train_lora.py` — BF16 PEFT/TRL SFT trainer targeting `Qwen3_5ForConditionalGeneration` text layers with assistant-only loss masking and manifest logging.
3. `evals/baseline.py` `--adapter` flag — loads a PEFT LoRA adapter on top of `--model` for Stage A/B evaluation.
4. `notebooks/lora_train.py` — Molab-runnable marimo notebook (passing `marimo check`) structured for the two-session split (Session 1: Steps 0–3; Session 2: Steps 4–5 + private HF upload).
5. Unit tests covering prompt mix/dedup, overlap guard rejection, two-teacher agreement/tie-break edge cases, schema validation, trace stripping, and adapter loading.

---

## 12. References

### Official LoRA & Fine-Tuning Guides
- Thinking Machines, *LoRA Without Regret*: [thinkingmachines.ai/blog/lora/](https://thinkingmachines.ai/blog/lora/) (TRL port: [huggingface.co/docs/trl/lora_without_regret](https://huggingface.co/docs/trl/lora_without_regret))
- NVIDIA NeMo AutoModel SFT/PEFT: [docs.nvidia.com/nemo/automodel/recipes-e2e-examples/sft-peft](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/sft-peft)
- NVIDIA Nemotron 3.5 Bolt E2B PEFT recipe: [github.com/NVIDIA-NeMo/Automodel/.../nemotron_3_5_bolt_e2b_peft.yaml](https://github.com/NVIDIA-NeMo/Automodel/blob/main/examples/vlm_finetune/nemotron_3_5_bolt/nemotron_3_5_bolt_e2b_peft.yaml)
- Meta Muse post-training: [dev.meta.ai/docs/muse-spark-open/post-training](https://dev.meta.ai/docs/muse-spark-open/post-training)
- Google Gemma LoRA tuning guide: [ai.google.dev/gemma/docs/core/lora_tuning](https://ai.google.dev/gemma/docs/core/lora_tuning)
- Hugging Face PEFT LoRA guide: [huggingface.co/docs/peft/developer_guides/lora](https://huggingface.co/docs/peft/developer_guides/lora)
- Hugging Face TRL `SFTTrainer`: [huggingface.co/docs/trl/sft_trainer](https://huggingface.co/docs/trl/sft_trainer)
- Unsloth Qwen3.5 fine-tuning guide: [unsloth.ai/docs/models/qwen3.5/fine-tune](https://unsloth.ai/docs/models/qwen3.5/fine-tune)
- ms-swift Qwen3.5 best practices: [swift.readthedocs.io/en/v4.4/BestPractices/Qwen3_5-Best-Practice.html](https://swift.readthedocs.io/en/v4.4/BestPractices/Qwen3_5-Best-Practice.html)
- Biderman et al., *LoRA Learns Less and Forgets Less*: [arxiv.org/abs/2405.09673](https://arxiv.org/abs/2405.09673)
- `llama.cpp` LoRA-to-GGUF converter: [github.com/ggml-org/llama.cpp/blob/master/convert_lora_to_gguf.py](https://github.com/ggml-org/llama.cpp/blob/master/convert_lora_to_gguf.py)
- *Excluded / not usable:* OpenAI fine-tuning (platform closing), Anthropic (no fine-tuning), Muse Ember (no fine-tuning guide found).

### Position Bias & Model Cards
- Rao & Callison-Burch, position-bias study: [arxiv.org/abs/2612.17970](https://arxiv.org/abs/2612.17970)
- `Qwen4-35B-A3B` CARouter FP8/NVFP4 benchmark: [carouter.ai/benchmarks/models/qwen4-35b-a3b](https://carouter.ai/benchmarks/models/qwen4-35b-a3b)
- `NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` model card: [huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16)

