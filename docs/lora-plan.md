# LoRA Feasibility Plan: Replacing Hermit's Router and Normalizers on `qvac/BotPsy-0.8B`

## 1. Problem Statement and Measured Baseline

On the 140 frozen Hermit evaluation cases (`core40` + `blind100`, pinned to `DojoCodingLabs/hermit@3b88b52`), running `evals/baseline.py --mode hermit_skills` in BF16 (`transformers==5.27.1`) with two-phase thinking (256 think + 512 reply), BotPsy sampling (`T=0.3`, `top_p=0.95`, `top_k=20`, `presence_penalty=1.5`, `seed=7`), and Hermit's `menu` prompt produces:

| Configuration | `core40` (full) | `blind100` (full) | Notes |
| --- | ---: | ---: | --- |
| Upstream Hermit reference (Q4_K_M, full harness) | 40/40 (100.0%) | 93/100 (93.0%) | `routeIntent` + `skill.normalize` + grammar |
| `evals/baseline.py` BF16, full harness (`--router` + `--normalize`) | 38/40 (95.0%) | 89/100 (89.0%) | Matches upstream within 2–4 pts |
| `evals/baseline.py` BF16, no router, no normalize | 36/40 (90.0%) | 66/100 (66.0%) | **-23 pts** on `blind100` |

Roughly **23 points on `blind100`** come from deterministic code (`routeIntent` narrowing/forcing/out-of-scope rejection + `skill.normalize` rewriting relative dates, contacts, and instruction wrappers) rather than the 0.8B weights alone. The goal of this study is to test whether a LoRA adapter on `qvac/BotPsy-0.8B`—trained with `routeIntent`, two independent generative teachers (`Qwen4-35B-A3B` in NVFP4 and `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`), or a consensus hybrid whose action tags are checked by a purpose-built decision classifier (`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4`)—can recover or exceed that gap while keeping the student model self-contained.

---

## 2. Phase 1: Research Findings

### 2.1 Distilling Rule-Based Routers and Tool Selection into Small Models

- **TinyAgent** ([arxiv.org/abs/2409.00608](https://arxiv.org/abs/2409.00608)) fine-tuned a 1.1B model (`TinyLlama-1.1B`) with LoRA on curated function-calling plans including negative/irrelevant tools in the prompt, lifting plan success from **12.71% to 78.89%**. Even after fine-tuning, TinyAgent still benefited from a lightweight tool retriever (DeBERTa-v3-small) to trim the candidate tool set and cut prompt length.
- **Hammer** ([arxiv.org/abs/2410.04587](https://arxiv.org/abs/2410.04587)) showed a key failure mode when fine-tuning small function-calling models: improving tool-call accuracy degrades **irrelevance detection** (knowing when *not* to call a tool, corresponding to Hermit's `respond` / `decline` and `ask_user` families). Adding ~12% explicit irrelevance/abstention examples recovered abstention without losing tool accuracy.
- **Qwen3.5-0.8B tool-calling distillation** ([jayyu.dev/blog/qwen-tool-calling-distillation](https://jayyu.dev/blog/qwen-tool-calling-distillation/)) distilled `Qwen3.5-4B` into `Qwen3.5-0.8B` on single-turn BFCL-V4 tool calls. With only ~10% no-call examples, no-call accuracy collapsed from 79.1% to 38.2%. Rebalancing the dataset to **~29% no-call examples** lifted overall accuracy from **57.8% to 71.1%** (outscoring stock `Qwen3.5-2B`) and recovered no-call accuracy to **81.1%**, with plain SFT matching on-policy distillation (71.7% vs 71.1%).
- **Takeaway for Hermit:** Distilling routing decisions into a LoRA on `BotPsy-0.8B` is well supported, *provided* the training mix includes **25–35%** `respond` (plain chat + out-of-scope declines) and `ask_user` (missing-detail clarifications) examples alongside positive tool calls.

### 2.2 Function-Calling LoRA vs QLoRA on Sub-1B Models

- **BF16 LoRA over QLoRA for 0.8B:** A 0.8B model occupies only **~1.6 GB in BF16**. As documented in the LoRA hyperparameter literature ([brewslm.com/academy/sft-fundamentals/lora-knobs](https://brewslm.com/academy/sft-fundamentals/lora-knobs.html)), QLoRA's 4-bit quantization saves little memory at sub-1B scale (embeddings, norms, and `lm_head` stay in 16-bit), slows training due to per-matmul dequantization, and introduces quantization noise that disproportionately affects small models. **Recommendation: standard BF16 LoRA (no 4-bit quantization).**
- **Target modules for `Qwen3_5ForConditionalGeneration`:**
  - *LoRA Without Regret* ([huggingface.co/docs/trl/lora_without_regret](https://huggingface.co/docs/trl/lora_without_regret)) and PEFT ablations ([github.com/huggingface/peft/pull/2845](https://github.com/huggingface/peft/pull/2845)) show that attention-only LoRA (`q_proj`, `v_proj`) underfits even at higher rank; targeting MLP and all linear layers consistently wins.
  - Inspecting `Qwen3_5ForConditionalGeneration` in `transformers==5.27.1` confirms a **3:1 hybrid architecture**: out of 24 text layers, **18 layers use `linear_attn` (Gated DeltaNet)** and only **6 layers use `self_attn` (full attention)**. Targeting only `q_proj/k_proj/v_proj/o_proj` would miss 75% of the sequence-mixing layers and 100% of the MLPs.
  - Consistent with TuFT's `qwen3_5` target-module mapping ([agentscope-ai.github.io/TuFT/en/latest/user-guide/lora-target-modules](https://agentscope-ai.github.io/TuFT/en/latest/user-guide/lora-target-modules.html)) and known packed-projection caveats in distributed/resumed runs ([github.com/modelscope/ms-swift/issues/9810](https://github.com/modelscope/ms-swift/issues/9810)), the recommended target set for single-GPU PEFT is all substantive text linear layers, scoped to the language model (excluding the vision encoder):
    - Full attention (`self_attn`): `q_proj`, `k_proj`, `v_proj`, `o_proj`
    - Gated DeltaNet (`linear_attn`): `in_proj_qkv`, `in_proj_z`, `out_proj` (skip the tiny 32-dim scalar gate projections `in_proj_a`, `in_proj_b`, where `r=16` would approach full rank)
    - MLP (`mlp`): `gate_proj`, `up_proj`, `down_proj`
- **Rank and alpha:** For a 2,500–4,000 example narrow tool-calling SFT dataset on a 0.8B model, start with **`r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05`** (with `r = 32, alpha = 64` as the single capacity check if training loss underfits). Empirical studies of small-model function calling ([arxiv.org/abs/2504.19277](https://arxiv.org/abs/2504.19277)) confirm `r = 8–16` with `dropout = 0.05` avoids overfitting on focused tool schemas.

### 2.3 Relative-Date and Temporal Extraction vs Deterministic Code

- Published temporal-reasoning evaluations consistently find that LLMs—especially small models—fail at calendar arithmetic, relative weekday offsets, DST boundaries, and locale-specific date math, while excelling at extracting structured intent from natural language:
  - **Code-Temporal** ([arxiv.org/abs/2305.15014](https://arxiv.org/abs/2305.15014)) showed that chain-of-thought alone degrades or stalls on temporal reasoning, whereas splitting extraction (LLM) from date computation (Python `datetime` solver) dramatically outperforms end-to-end generation.
  - **nl2time** ([github.com/AndyFooBlah/nl2time](https://github.com/AndyFooBlah/nl2time), [docs/agents.md](https://github.com/AndyFooBlah/nl2time/blob/main/docs/agents.md)) and timezone/commitment benchmarks ([medium.com/@alex.spivakovsky_82733/where-chain-of-thought-is-free-magic-and-where-it-backfires](https://medium.com/@alex.spivakovsky_82733/where-chain-of-thought-is-free-magic-and-where-it-backfires-a1cc7a4c61ba)) report 0% basic timezone/date-arithmetic reliability on a 7B local model and severe failure on commitment extraction even for frontier models, concluding that the model should never be the source of truth for concrete ISO timestamps.
  - **ZhToolLocale** ([doi.org/10.18653/2026.realm-1.3](https://doi.org/10.18653/2026.realm-1.3)) similarly documents silent locale corruption in LLM tool-call arguments and recommends deterministic parsers for calendar/unit resolution.
- **Takeaway for Hermit:** Neither the 0.8B student, either generative teacher (`Qwen4-35B-A3B` or `Bolt-E4B`), nor the 8B Nemotron Decision classifier (which generates no arguments at all) should be trusted for date arithmetic. All temporal arguments (`remind.at`, `calendar_add.start/end`, `calendar_read.from/to`) in training labels must always be resolved deterministically by `extractWhen` / Hermit's normalizers against each example's synthetic clock.

### 2.4 Keeping Thinking On vs Off

- **Cross-format SFT** ([github.com/NielsRogge/agent-distill](https://github.com/NielsRogge/agent-distill)) on Qwen3.5 reasoning students demonstrated that training on clean target actions with empty think blocks (`<think>\n\n</think>\n<tool_call>...`) while keeping thinking **enabled at inference** (with a hard token budget, as in the Qwen3 fusion/budget design, [dmxsf.com/en/blog/qwen3-technical-report](https://dmxsf.com/en/blog/qwen3-technical-report/)) reached 98.1% on MCP tool use without needing synthetic CoT traces.
- **Recommendation:** Keep **thinking ON at inference** (two-phase 256-token budget + 512-token reply, identical to `evals/baseline.py --mode hermit_skills`) as the primary evaluation setting, and train SFT with empty `<think>\n\n</think>` blocks so the adapter does not waste its 256-token budget on verbose reasoning. Include a secondary check with `--no-thinking` to test whether the LoRA makes thinking unnecessary (cutting latency ~3–4x).

### 2.5 Two-Teacher Ensemble and Action-Tag Classifier (Dec 15, 2026 Decision)

Because `routeIntent` is a rule-based regex/n-gram router, training *only* on `routeIntent` caps the student at the router's own blind spots. At the same time, distilling from a single teacher risks propagating that model's systematic quirks. The labeling stack therefore uses **two independent generative teachers from different families** plus a **purpose-built decision classifier** that scores the 12-way action tag and breaks ties:

| Role & Model | Params (Total / Active) | Placement & VRAM (Molab 96 GB Blackwell) | License & Tool Benchmarks | Notes |
| --- | --- | --- | --- | --- |
| **Teacher A:** `Qwen4-35B-A3B` (**thinking ON**, capped per-example budget) | 35B / 3B active MoE | **Molab 96 GB Blackwell GPU** — **NVFP4 (~45.6 GB** per [CARouter](https://carouter.ai/benchmarks/models/qwen4-35b-a3b)); **FP8 (~60.2 GB)** as fallback (BF16 ~113.6 GB does not fit) | **Apache 2.0** (outputs permitted for training). Artificial Analysis index: **23** (low/high reasoning) vs **14** (non-reasoning). **No published quality scores for NVFP4**; CARouter's **BFCL 78.8** / **IFEval 79.8** are for **FP8** (third-party; evaluation settings not stated) | Primary high-capacity generative teacher; thinking enabled across all 4,000 prompts for better label quality, with a strict per-example thinking budget / `max_tokens` cap (Qwen4 is very token-hungry). Reasoning traces are **discarded**—only final action and arguments are kept as SFT targets. Run a small **NVFP4 vs FP8 check on a sample** before full labeling |
| **Teacher B:** `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` ([HF card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16), **`enable_thinking=True`**) | 8B total / 4B effective (built on `Gemma-4-E4B`) | **Molab GPU** (**~16 GB** BF16 weights), or an external provider if one serves it | **OpenMDW-1.1**; **BFCL-v3 68.51** per its card | Independent second-family generative teacher; kept in BF16 with `enable_thinking=True` (capped per-example budget) across all 4,000 prompts; reasoning traces discarded |
| **Action-tag classifier:** `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` (same interface as `evals/nemotron_decision.py`) | ~8B bidirectional decision model (no argument generation) | **Molab GPU** (**~7.09 GB** NVFP4 weights, one forward pass per prompt) | Picks **1 of 12 actions** (10 skills + `respond` + `ask_user`) with a per-option probability vector | Independent action-tag verifier and tie-breaker (§3.2). Confirmed Blackwell GPU lets us run NVIDIA's published **NVFP4** precision directly |

- **Considered and rejected:**
  - **Muse Ember 1.1:** Meta's Model API terms (section 10.1(ix)) forbid using outputs to train competing models, so it is restricted to evaluation only.
  - **Bolt 74B-A9B:** ~150 GB in BF16 (does not fit in 96 GB VRAM), and its 24 GB 2-bit build has no published tool-calling scores.
  - **`Qwen/Qwen3.5-35B-A3B`:** Removed as teacher in favor of `Qwen4-35B-A3B` (NVFP4 locally on Molab Blackwell, FP8 fallback) paired with `Bolt-E4B-BF16`.
- **Co-resident GPU footprint and execution flow:**
  With the Molab GPU confirmed as **96 GB Blackwell**, `Qwen4-35B-A3B` NVFP4 (~45.6 GB) + `Bolt-E4B` BF16 (~16 GB) + `Decision-8B` NVFP4 (~7.09 GB) total **~69 GB** of weights, leaving **~27 GB** for KV cache and activations. **All three models can stay loaded together** (no sequential-only unloading requirement during labeling). Only if we fall back to `Qwen4` FP8 (~60.2 GB, bringing total weights to ~83.3 GB) should stages unload between models to keep generous KV headroom.
  0. **Step 0 (NVFP4 vs FP8 spot-check & timing batch):** Run a small sample (e.g., 50–100 synthetic prompts) comparing `Qwen4-35B-A3B` **NVFP4** against **FP8** for tag agreement, JSON/XML schema validity, and throughput. Proceed with NVFP4 if quality matches; otherwise fall back to FP8 (~60.2 GB).
  1. **Steps 1–2 (Co-resident labeling & classification, Molab 96 GB Blackwell GPU):** With `Qwen4-35B-A3B` NVFP4 (thinking ON with per-example thinking budget / `max_tokens` cap, ~45.6 GB), `Bolt-E4B-BF16` (`enable_thinking=True` with per-example budget, ~16 GB), and `Decision-8B-NVFP4` (~7.09 GB) resident (~69 GB weights, ~27 GB KV cache), label all ~4,000 synthetic prompts and score the 12-way action-tag probabilities (same request shape as `evals/nemotron_decision.py`; Decision sees only the prompt, never either teacher's output or `routeIntent`) -> strip and **discard all reasoning traces** (keep only the final action and arguments) -> write raw JSONLs -> free GPU before training.
  2. **Step 3 (Deterministic merge & guard, CPU):** Run Hermit's `routeIntent` + two-teacher / Decision-8B agreement rule (§3.2) + skill-schema validation + `extractWhen` / normalizers + n-gram overlap guard -> write final SFT train/val JSONL files.
  3. **Step 4+ (Student LoRA training & eval, Molab GPU subprocess):** Load `qvac/BotPsy-0.8B` in BF16 (~5.0–6.5 GB VRAM) -> train LoRA adapters and run the ablation matrix.

---

## 3. Phase 2: Experimental Plan

### 3.1 Testable Hypotheses

| ID | Hypothesis | Quantitative Pass Criterion (mean over 3 seeds on `blind100`) |
| --- | --- | --- |
| **H1 (Label Source & Router Ceiling)** | Comparing label sources (`routeIntent`-only vs `teacher`-only vs `hybrid + Nemotron Decision tag filter`), a LoRA recovers most of the router gap without `--router`, and teacher / tag-filtered hybrid labels exceed the `routeIntent`-only ceiling on ambiguous or out-of-pattern prompts. | (a) Best LoRA (`no router, with normalize`) recovers **≥ 70%** of the `blind100` gap between Base (`no router, with normalize`) and Base (`with router, with normalize`) and reaches **≥ 85% `choice_accuracy`** without `--router`. (b) `hybrid` (or `teacher`-only) LoRA beats `routeIntent`-only LoRA on `blind100` `choice_accuracy` by **≥ 2 percentage points** (with fewer `routeIntent` false-narrowing errors). |
| **H2 (Argument Formatting)** | Training on tag-filtered teacher/hybrid tool calls (with non-temporal args validated against the skill schemas and cleaned by Hermit's normalizers) teaches clean argument formatting (`remember.fact`, `reply_message.text`, `read_messages.contact`, valid Qwen3.5 XML schema) so raw args match without non-temporal normalizers. | On non-temporal families (`memory`, `messaging`, `ask`, `chat`, `decline`), the winning LoRA (`no router, no normalize`) stays within **≤ 3 percentage points** of the same LoRA (`no router, with normalize`). |
| **H3 (Relative Dates Stay in Code)** | Even after LoRA training with varied synthetic clocks and deterministically resolved training targets, relative-date resolution (`remind.at`, `calendar_add.start/end`, `calendar_read.from/to`) still degrades significantly when `extractWhen` is turned off. | On the `time` and `calendar` families of `blind100`, removing `--normalize` drops LoRA full accuracy by **≥ 10 percentage points**, confirming that deterministic time resolution must remain in code. |
| **H4 (Two-Teacher + Decision Filter Value)** | Combining two teachers (`Qwen4-35B-A3B` + `Bolt-E4B`) with the Decision-8B tag filter (`p_T ≥ 0.50` on agreement; `p ≥ 0.65` tie-break on disagreement) raises label quality without starving the dataset or the student. | (a) CPU-only, on the ~300 synthetic validation prompts that have template ground truth: kept-label tag accuracy is **≥ 98%** and **≥ 1 point above** unfiltered single-teacher labels, with **≥ 70% retention** overall, **≥ 50% retention** per class (`respond`, `ask_user`, each skill), and per-class teacher disagreement rates logged. (b) Downstream: A3 (filtered two-teacher hybrid) is **≥ 1 point above** A2 (unfiltered single teacher) on `blind100` `choice_accuracy`, or within **0.5 point** of it with equal-or-better `respond`/`ask_user` family accuracy while training on fewer examples. |

### 3.2 Synthetic Training Data, Consensus Labeling, and Anti-Contamination Guard

1. **Prompt pool (4,000 raw synthetic bilingual `es`/`en` prompts -> ~2,800–3,200 kept train + 300 val after disagreement filtering):**
   - Generated from domain templates covering all 10 `firstWinSkills` + plain chat + out-of-scope declines + underspecified `ask_user` prompts, with phrasing diversity (`voseo`, `tuteo`, casual English) and **randomized clocks** (never fixed to `2026-11-11`).
   - Target class balance after filtering: **~65–70%** positive tool calls across the 10 skills, **~20%** `respond` (chat + declines), **~10–15%** `ask_user`.
2. **Two-teacher agreement and Decision-8B tie-breaking rule (fixed a priori):**
   Let `T_A` be the final action tag from Teacher A (`Qwen4-35B-A3B` NVFP4, thinking ON with a per-example thinking budget; FP8 fallback), `T_B` the final action tag from Teacher B (`nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`, `enable_thinking=True` with a per-example budget), and `p(x)` the probability `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` assigns to action `x` in its 12-way probability vector (classified from the prompt alone, independently of both teachers and `routeIntent`). **Reasoning traces from both teachers are discarded**; only the final action and arguments are kept as SFT targets (formatted with empty `<think>\n\n</think>` blocks for the student, §2.4).
   - **Step 0 (sanity check & NVFP4-vs-FP8 sample check, before full labeling):** (a) Run `evals/nemotron_decision.py --set all` once, unchanged (with the NVFP4 model on Blackwell), to record Decision 8B's choice accuracy on the 140 frozen cases (report-only; thresholds are never tuned on `core40`/`blind100`). Because Molab is confirmed Blackwell, Decision 8B runs in NVIDIA's published **NVFP4** precision (~7.09 GB). (b) Compare `Qwen4-35B-A3B` **NVFP4** vs **FP8** (with thinking ON and the planned per-example thinking budget) on a small sample (50–100 synthetic prompts) to verify NVFP4 tag/schema fidelity and measure tokens/prompt before running the 4,000-prompt pass (falling back to FP8 if NVFP4 degrades).
   - **Case 1 — Teachers agree (`T_A == T_B = T`):** keep the example when Decision gives **`p(T) ≥ 0.50`**; otherwise drop it. (Because the 12 probabilities sum to 1, `p(T) ≥ 0.50` implies `T` is also Decision's top choice with majority mass.) When keeping an agreed example, prefer Teacher A's arguments if they pass schema validation, falling back to Teacher B's if Teacher A's fail schema validation.
   - **Case 2 — Teachers disagree (`T_A ≠ T_B`):** keep the teacher whose action Decision scores at **`p ≥ 0.65` AND strictly higher than the other** (`p(T_A) ≥ 0.65 and p(T_A) > p(T_B)` -> keep Teacher A; `p(T_B) ≥ 0.65 and p(T_B) > p(T_A)` -> keep Teacher B). Otherwise **drop** the example (quarantined into a diagnostic log with both teacher outputs and the full 12-way probability vector). **Log the disagreement rate for each class.**
   - **Why 0.50 / 0.65 and validation sweep:** with 12 options a uniform guess is ~0.08, so `0.50` requires majority mass on agreement and `0.65` requires strong classifier conviction to override a teacher disagreement. The agreement threshold is re-swept on CPU at **0.35 / 0.50 / 0.65** using the stored probability vectors on the synthetic validation prompts with template ground truth only (H4a); `0.50` (agree) / `0.65` (tie-break) stay the defaults unless the synthetic validation sweep shows a clear problem.
   - **Strict tags:** for training labels, `respond` vs `ask_user` counts as a disagreement, even though Hermit's *scoring* choice rule also accepts `ask_user` where `respond` is expected. Training labels should teach the sharper behavior.
   - **Drop-rate guardrails:** expected overall drop is ~20–30% (4,000 raw -> ~2,800–3,200 train + 300 val). Per-class retention and per-class teacher disagreement rate are reported. If any class keeps < 50% or the overall drop exceeds 35%, **do not lower the threshold silently**: generate more prompts for the starved class (class balance targets above must hold after filtering) and report the drop rate.
   - **Action-to-tag mapping (checked against the repo):** the Decision model's 12 actions are exactly Hermit's choice tags, with no translation layer: the 10 skills in `evals/data/skills_menu.json` (`remember`, `recall`, `forget`, `remind`, `reminders_list`, `reminder_cancel`, `calendar_read`, `calendar_add`, `read_messages`, `reply_message`) plus `respond` (plain chat or decline) and `ask_user` (clarification). Its criteria text comes from the same menu descriptions and the script asserts exactly 12 criteria. `routeIntent`'s `out_of_scope` maps to `respond`. Any tag the Decision model cannot score is **dropped, never auto-kept**.
   - **Arguments (schema + normalizers + `extractWhen`):** Decision 8B generates no arguments. Non-temporal arguments from the selected teacher are (a) validated against the selected skill's argument schema (required fields present, correct types, no extra keys; a failure drops the example) and (b) cleaned by Hermit's normalizers. All temporal arguments (`remind.at`, `calendar_add.start/end`, `calendar_read.from/to`) are *always* overwritten deterministically by `extractWhen` / Hermit's normalizers against the example's synthetic clock—never trusted from either teacher or the classifier.
3. **Three label sources built from the same 4,000-prompt pool (for H1):**
   - **`routeIntent`-only:** Hermit's `routeIntent` picks the skill (or `out_of_scope` -> `respond`); slot values come from templates + Hermit normalizers. Prompts where `routeIntent` does not narrow/force use template ground truth.
   - **`teacher`-only:** Teacher A (`Qwen4-35B-A3B` NVFP4, thinking ON; reasoning traces discarded) predicts the choice and arguments; arguments pass through schema validation and Hermit's normalizers (`extractWhen` for dates).
   - **`hybrid` (primary candidate — router + two teachers + Decision-8B filter):**
     - Apply the two-teacher + Decision-8B rule above (`T_A == T_B` with `p_T ≥ 0.50`, or `T_A ≠ T_B` with winning `p ≥ 0.65` and strictly higher).
     - Where `routeIntent` acts (narrows/forces a skill or flags `out_of_scope`): additionally require the winning teacher choice to agree with `routeIntent` (`out_of_scope` requires `respond`).
     - **Drop all failures** (any `routeIntent` mismatch, Decision-8B rejection, or non-temporal argument schema failure).
     - Resolve all temporal args via `extractWhen` / Hermit normalizers, clean non-temporal args via Hermit normalizers, and format into native Qwen3.5 XML `<tool_call>` targets with empty `<think>\n\n</think>`.
4. **Strict anti-contamination rules (hard failure in data-gen and CI):**
   - **Never** use `evals/data/core40.json` or `evals/data/blind100.json` as seeds, templates, few-shot examples, or teacher/Decision-model prompts.
   - Run an automated **n-gram overlap guard** against all 140 prompts in `core40.json` + `blind100.json` after Unicode NFKD folding, lowercasing, and punctuation stripping:
     - Fail on any exact normalized match.
     - Fail on any shared **character 15-gram**, **word 4-gram** (excluding short boilerplate), or token Jaccard similarity **≥ 0.50**.
   - Log maximum observed similarity and reject/regenerate colliding samples before writing the dataset.

### 3.3 Ablation Matrix

Two-stage evaluation on the full 140-case benchmark (`core40` + `blind100`), **3 seeds (`7, 42, 123`)** per condition, reporting **mean ± std (and min–max spread)** for `choice_accuracy`, `full_accuracy`, per-family accuracy, tag-filter drop rate (overall and per class), and truncation rates (`think_truncated`, `tool_call_truncated`):

**Stage A — Label-source comparison (tests H1, 3 seeds each, `no router, with normalize`):**

| # | Model / Label Source | `--router` | `--normalize` | Purpose |
| --- | --- | :---: | :---: | --- |
| A1 | LoRA (`routeIntent`-only labels) | off | on | Measures ceiling of distilling rules alone |
| A2 | LoRA (`teacher`-only: `Qwen4-35B-A3B` NVFP4 local) | off | on | Measures pure single-teacher distillation |
| A3 | LoRA (`hybrid`: `routeIntent` + `Qwen4-35B-A3B` + `Bolt-E4B` + Decision 8B filter, `0.50` / `0.65`) | off | on | Primary candidate; A3 vs A2 isolates the value of the two-teacher + Decision filter (H4b) |

**Stage B — Full 2×2×2 matrix for Base vs winning LoRA from Stage A (tests H1–H4, 3 seeds each):**

| # | Model | `--router` | `--normalize` | Purpose |
| --- | --- | :---: | :---: | --- |
| B1 | Base `qvac/BotPsy-0.8B` | off | off | Raw baseline (known: 36/40, 66/100 at seed 7) |
| B2 | Base `qvac/BotPsy-0.8B` | off | on | Isolates normalizer contribution on base |
| B3 | Base `qvac/BotPsy-0.8B` | on | off | Isolates router contribution on base |
| B4 | Base `qvac/BotPsy-0.8B` | on | on | Full Hermit harness reference (known: 38/40, 89/100 at seed 7) |
| B5 | **Winning LoRA** | off | off | Standalone LoRA (tests H2 + H3) |
| B6 | **Winning LoRA** | off | on | Reused from Stage A (tests H1 + H3) |
| B7 | **Winning LoRA** | on | off | Tests whether router still adds value over LoRA |
| B8 | **Winning LoRA** | on | on | Upper bound: LoRA + full Hermit harness |

Optional secondary check (1 seed): Winning LoRA (`off / on`) with `--no-thinking` to quantify latency vs accuracy without thinking.

### 3.4 Recommended Training Hyperparameters

| Parameter | Value | Rationale |
| --- | --- | --- |
| Base model | `qvac/BotPsy-0.8B` (`torch.bfloat16`) | Exact match to eval weights; no 4-bit quantization loss |
| Adapter method | PEFT LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`) | Balanced capacity for ~3k examples without overfitting |
| Target modules | `q_proj, k_proj, v_proj, o_proj, in_proj_qkv, in_proj_z, out_proj, gate_proj, up_proj, down_proj` (text backbone only) | Covers all 6 full-attn layers, all 18 Gated DeltaNet layers, and all 24 MLPs |
| Loss masking | Assistant completion tokens only (mask system/tools/user prompt) | Prevents wasting capacity memorizing the static menu + 10 tool schemas |
| Optimizer & schedule | `adamw_torch_fused` (or `adamw_8bit`), cosine LR `2e-4`, warmup `5%`, weight decay `0.01` | Standard stable SFT recipe for sub-1B LoRA |
| Batch & epochs | Effective batch size 16 (`per_device=4`, `grad_accum=4`), 3 epochs (~560 steps for 3,000 examples) | Select best checkpoint by validation loss/accuracy |
| Max sequence length | `1536` tokens (`gradient_checkpointing=True`, `use_reentrant=False`) | Menu + 10 tools + prompt + response fits under ~1,100 tokens |
| Seeds | 3 seeds (`7`, `42`, `123`) | Captures variance and reports mean + spread |

### 3.5 Compute, VRAM, and Runtime Budget (Molab 96 GB Blackwell)

With the Molab GPU confirmed as **96 GB Blackwell**, all three labeling models fit in memory **simultaneously**:
`Qwen4-35B-A3B` NVFP4 (**~45.6 GB**) + `Bolt-E4B` BF16 (**~16 GB**) + `Decision-8B` NVFP4 (**~7.09 GB**) = **~69 GB** total weights, leaving **~27 GB** for KV cache and batched activations. No sequential-only unloading is required during labeling (unload before Step 4/5 LoRA training; only fall back to sequential unloading if we switch `Qwen4` to the **FP8 ~60.2 GB** fallback).

- **Step 0 — NVFP4 vs FP8 quality & timing check (50–100 prompts) + Decision sanity run:**
  - Compare `Qwen4-35B-A3B` NVFP4 vs FP8 (with thinking ON) on 50–100 synthetic prompts, calibrate the per-example thinking budget / `max_tokens` cap, and time both teachers on the small batch (**~8–15 min**), plus `evals/nemotron_decision.py --set all` on the 140 frozen cases (**~1 min**, report only).
- **Step 1a — Teacher A bulk labeling (`Qwen4-35B-A3B` NVFP4, thinking ON, Molab 96 GB Blackwell):**
  - Weights: **~45.6 GB** in NVFP4 (**~60.2 GB** in FP8 fallback; BF16 ~113.6 GB does not fit).
  - Runtime: **~45–120 min** in NVFP4 for 4,000 prompts with thinking ON (heavily dependent on the per-example thinking budget and batching, since `Qwen4` is very token-hungry; FP8 fallback would be slower) — **estimate only, to be timed on the Step 0 small batch before running the full 4,000**. Reasoning traces are stripped and discarded; only final action + arguments are saved.
- **Step 1b — Teacher B bulk labeling (`nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`, `enable_thinking=True`, co-resident):**
  - Weights: **~16 GB** in BF16.
  - Runtime: **~20–45 min** for 4,000 prompts with `enable_thinking=True` and a per-example thinking budget — **estimate only, to be timed on the Step 0 small batch before running the full 4,000**. Reasoning traces are discarded.
- **Step 2 — Action-tag classification (`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4`, co-resident, one forward pass per prompt):**
  - Weights: **~7.09 GB** in NVFP4 (matches NVIDIA's published precision; no BF16 calibration detour needed).
  - Runtime: **~2–5 min** for 4,000 prompts (batched forward passes; estimate). Writes the 12-way probabilities to JSONL; free labeling models from GPU after Steps 1–2 finish.
- **Step 3 — Deterministic merge, schema validation, agreement filter & overlap guard (CPU):** **< 1 min**.
- **Step 4 — Student LoRA training (`qvac/BotPsy-0.8B`, BF16 LoRA, `r=16`):**
  - Peak VRAM: **~5.0–6.5 GB** (1.6 GB frozen BF16 weights + 0.3 GB LoRA/AdamW + 3.0–4.5 GB activations with gradient checkpointing).
  - Runtime: **~1.5–2.5 min per run** on RTX PRO 6000 -> 3 label sources × 3 seeds = 9 runs ≈ **~15–22 min**.
- **Step 5 — Ablation evaluation (`evals/baseline.py`, 140 cases per run):**
  - Stage A (9 runs) + Stage B (21 remaining runs) = **30 eval runs × ~3 min ≈ ~90 min** on RTX PRO 6000.
- **Honest total end-to-end budget on Molab 96 GB Blackwell:**
  - **This clearly exceeds 2 hours in a single pass:** **~3.0–5.0 hours** end-to-end with thinking ON for both teachers (Step 0 9–16 + Step 1a 45–120 + Step 1b 20–45 + Step 2 2–5 + Step 3 <1 + Step 4 15–22 + Step 5 ~90 ≈ **181–298 min**, plus ~10 min for initial model downloads/loads -> **~3.2–5.1 h** wall time). It still fits within Molab's 12-hour session limit, but will **not** fit inside ~2 hours without trimming or splitting.
  - **Options to control or trim runtime:**
    1. **Per-example thinking budget:** cap thinking tokens tightly (e.g., low reasoning / 256–512 thinking tokens + bounded reply) on both `Qwen4` and `Bolt-E4B`, tuned on the Step 0 small batch (keeps Step 1a+1b toward the lower ~65–90 min end).
    2. **Reuse existing Base runs (B1, B4 at seed 7)** and run 1 seed instead of 3 on frozen Base B2/B3 (saves ~15–20 min).
    3. **Fewer seeds on dominated arms** — run 1 seed across A1/A2/A3 first and commit 3 seeds only to the top two finalists (saves ~15–20 min).
    4. **Split labeling (Steps 0–3) from training/eval (Steps 4–5)** by saving the raw JSONLs to disk: teacher generation is a one-time pass (~1.3–3.0 h depending on thinking budget), and subsequent training + eval sweeps run in **~1.5–1.9 h** (or ~1.2–1.5 h with options 2–3).

### 3.6 Planned Phase 3 Deliverables (Not Yet Implemented)

Once this plan is approved, Phase 3 will add:
1. `training/data_gen.py` — synthetic bilingual prompt generator (4,000 prompts), local Blackwell labeling with Teacher A (`Qwen4-35B-A3B` NVFP4, FP8 fallback, thinking ON with per-example budget), Teacher B (`Bolt-E4B-BF16`, `enable_thinking=True`), and `NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` action-tag classification (same request shape as `evals/nemotron_decision.py`), reasoning-trace stripping (only final action + args kept), NVFP4-vs-FP8 sample check, `routeIntent` + `extractWhen` deterministic normalization, skill-schema validation, `0.50` / `0.65` two-teacher agreement & tie-break filter, per-class disagreement logging, and strict n-gram overlap guard against `core40.json` and `blind100.json`.
2. `training/train_lora.py` — BF16 PEFT/TRL SFT trainer targeting `Qwen3_5ForConditionalGeneration` text layers.
3. `evals/baseline.py` `--adapter` flag — loads a PEFT LoRA adapter on top of `--model` for apples-to-apples evaluation across the ablation matrix.
4. `notebooks/lora_train.py` — Molab-runnable marimo notebook (passing `marimo check`) running Steps 1–5 in isolated subprocesses.
5. Unit tests covering data generation, two-teacher agreement/tie-break filtering (including `0.50`/`0.65` edge cases and unscorable tags), schema validation, overlap guard rejection, and adapter loading.

### 3.7 Risks and Mitigations (Two-Teacher + Action-Tag Filter)

| Risk | Why it matters | Mitigation |
| --- | --- | --- |
| **Correlated teacher errors** | Both teachers (`Qwen4-35B-A3B` and `Bolt-E4B`) can fail in the same way on ambiguous phrasing or subtle Hermit rules, passing `T_A == T_B` with wrong labels. | Decision 8B still independently gates agreed examples (`p(T) ≥ 0.50`); labels are audited against template ground truth on the ~300 synthetic validation prompts (H4a), and `routeIntent` agreement is enforced where the router acts. |
| **Disagreement rate too high** | If Teacher A and Teacher B disagree heavily on a class (`ask_user`, `decline`, `messaging`), the `0.65` tie-break filter could drop > 35% overall or < 50% retention on a class, starving training or biasing the dataset. | Log per-class disagreement and retention rates explicitly; enforce the ≥ 50% per-class / ≤ 35% overall guardrails without silently lowering thresholds—generate more prompts for starved classes or inspect prompt ambiguity. |
| **NVFP4 / FP8 quantization effects on Teacher A (`Qwen4-35B-A3B`)** | BF16 (~113.6 GB) does not fit in 96 GB, so Teacher A runs in **NVFP4** (~45.6 GB) on Blackwell. **There are no published quality scores for `Qwen4` in NVFP4**; CARouter's BFCL 78.8 / IFEval 79.8 numbers are for **FP8** (third-party, settings not stated). Quantization can introduce subtle tool-call/JSON schema errors or tag drift. | Run a **small NVFP4 vs FP8 comparison check on a sample** (50–100 prompts) before full generation; audit schema-failure rate and synthetic validation tag accuracy (H4a), and fall back to **FP8 (~60.2 GB)** if NVFP4 degrades. Keep Teacher B (`Bolt-E4B-BF16`) and `Decision 8B` as independent checks. |
| **`Qwen4-35B-A3B` being very token-hungry (thinking ON)** | With thinking enabled across 4,000 prompts, `Qwen4` can emit long reasoning traces, inflating Molab runtime well past the estimate or truncating before the final tool call. | Enforce a strict **per-example thinking budget / `max_tokens` cap** (low reasoning / bounded thinking tokens + dedicated reply tokens), calibrate on the Step 0 small batch (50–100 prompts) before running all 4,000, and strip/discard reasoning traces after extracting the final action and arguments. |
| **Decision 8B precision & calibration (`NVFP4`)** | NVIDIA publishes Decision 8B scores for **NVFP4** only; running on non-Blackwell hardware would force BF16 with unverified calibration. | Molab is confirmed Blackwell, so we run `NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` (~7.09 GB) directly, matching NVIDIA's published precision. If ever moved to a non-Blackwell GPU, switch to BF16 and run a calibration check on a few hundred hand-labelled examples. |
| **Unverified Decision-model accuracy** | No Decision 8B result file is committed in this repo yet. | Step 0/2a: run `evals/nemotron_decision.py --set all` once (report only). If choice accuracy on the 140 cases is clearly below the teachers, treat the filter as diagnostic-only and fall back to A2. |
| **Filter removes hard boundary examples** | Disagreement concentrates on the `respond` / `ask_user` / skill boundary. Dropping too many can teach confident-but-wrong behavior (Hammer's irrelevance failure; the no-call collapse in §2.1). | Keep the quarantine log with both teacher outputs and probability vectors; enforce ≥ 50% per-class retention and compare A3 vs A2 specifically on `ask_user` / `decline` (H4b). |
| **Arguments go unchecked by Decision 8B** | The Decision classifier cannot detect a wrong `contact` or mangled `text`. | Schema validation + Hermit normalizers on non-temporal args; H2 measures residual error with normalizers off; temporal args stay in `extractWhen` (H3). |
| **Closed 12-action space** | A new skill is invisible to the classifier and shifts the probability baseline. | The script asserts 12 criteria; any menu change forces threshold re-validation, and unscorable tags are dropped. |
| **Custom pipeline code** | `evals/nemotron_decision.py` loads Decision 8B with `trust_remote_code=True` and the `decision` pipeline, which depends on the installed `transformers` version. | Pin the model revision and `transformers` version, and run it in its own isolated subprocess on Molab. |
| **Contamination** | Any tuning on `core40`/`blind100` breaks the holdout rule. | Thresholds (`0.50` / `0.65`) are fixed a priori; sweeps use only synthetic validation prompts; the n-gram overlap guard is unchanged. |
