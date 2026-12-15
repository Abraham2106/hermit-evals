# LoRA Feasibility Plan: Replacing Hermit's Router and Normalizers on `qvac/BotPsy-0.8B`

## 1. Problem Statement and Measured Baseline

On the 140 frozen Hermit evaluation cases (`core40` + `blind100`, pinned to `DojoCodingLabs/hermit@3b88b52`), running `evals/baseline.py --mode hermit_skills` in BF16 (`transformers==5.27.1`) with two-phase thinking (256 think + 512 reply), BotPsy sampling (`T=0.3`, `top_p=0.95`, `top_k=20`, `presence_penalty=1.5`, `seed=7`), and Hermit's `menu` prompt produces:

| Configuration | `core40` (full) | `blind100` (full) | Notes |
| --- | ---: | ---: | --- |
| Upstream Hermit reference (Q4_K_M, full harness) | 40/40 (100.0%) | 93/100 (93.0%) | `routeIntent` + `skill.normalize` + grammar |
| `evals/baseline.py` BF16, full harness (`--router` + `--normalize`) | 38/40 (95.0%) | 89/100 (89.0%) | Matches upstream within 2–4 pts |
| `evals/baseline.py` BF16, no router, no normalize | 36/40 (90.0%) | 66/100 (66.0%) | **-23 pts** on `blind100` |

Roughly **23 points on `blind100`** come from deterministic code (`routeIntent` narrowing/forcing/out-of-scope rejection + `skill.normalize` rewriting relative dates, contacts, and instruction wrappers) rather than the 0.8B weights alone. The goal of this study is to test whether a LoRA adapter on `qvac/BotPsy-0.8B`—trained with `routeIntent`, a larger same-family teacher (`Qwen/Qwen3.5-35B-A3B`), or a consensus hybrid whose action tags are checked by a purpose-built decision classifier (`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`)—can recover or exceed that gap while keeping the student model self-contained.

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
- **Takeaway for Hermit:** Neither the 0.8B student, the 35B Qwen3.5 teacher, nor the 8B Nemotron Decision classifier (which generates no arguments at all) should be trusted for date arithmetic. All temporal arguments (`remind.at`, `calendar_add.start/end`, `calendar_read.from/to`) in training labels must always be resolved deterministically by `extractWhen` / Hermit's normalizers against each example's synthetic clock.

### 2.4 Keeping Thinking On vs Off

- **Cross-format SFT** ([github.com/NielsRogge/agent-distill](https://github.com/NielsRogge/agent-distill)) on Qwen3.5 reasoning students demonstrated that training on clean target actions with empty think blocks (`<think>\n\n</think>\n<tool_call>...`) while keeping thinking **enabled at inference** (with a hard token budget, as in the Qwen3 fusion/budget design, [dmxsf.com/en/blog/qwen3-technical-report](https://dmxsf.com/en/blog/qwen3-technical-report/)) reached 98.1% on MCP tool use without needing synthetic CoT traces.
- **Recommendation:** Keep **thinking ON at inference** (two-phase 256-token budget + 512-token reply, identical to `evals/baseline.py --mode hermit_skills`) as the primary evaluation setting, and train SFT with empty `<think>\n\n</think>` blocks so the adapter does not waste its 256-token budget on verbose reasoning. Include a secondary check with `--no-thinking` to test whether the LoRA makes thinking unnecessary (cutting latency ~3–4x).

### 2.5 Teacher Model and Action-Tag Second Opinion (96 GB GPU Budget)

Because `routeIntent` is a rule-based regex/n-gram router, training *only* on `routeIntent` caps the student at the router's own blind spots. At the same time, distilling from a single teacher risks propagating that model's systematic quirks, most visibly on the *action tag* (which of the 10 skills, `respond`, or `ask_user`). The roles are split: a strong **generative teacher** writes each example (action + arguments), and a small **decision classifier** independently re-classifies the action tag of every teacher example and supplies a per-option probability that is used as a confidence score. On Molab's 96 GB RTX PRO 6000 both run sequentially in isolated subprocesses:

| Role & Model | Params (Total / Active) | BF16 VRAM (Weights / Total) | Tool Benchmarks & Key Properties | Notes |
| --- | --- | --- | --- | --- |
| **Main teacher:** `Qwen/Qwen3.5-35B-A3B` ([HF card](https://huggingface.co/Qwen/Qwen3.5-35B-A3B), [VRAM recipe](https://wingsmith.dev/models/qwen3-5-35b-a3b)) | 35B / 3B active (256 experts, 8+1 active) | ~70 GB / **~80–84 GB** (BF16, short ctx) | Official card: **BFCL-V4 67.3**, **TAU2-Bench 81.2** *(note: both measured in thinking mode)*; native Qwen3.5 XML tool format; **exact same tokenizer as `qvac/BotPsy-0.8B` (`vocab_size = 248,320`)**, enabling future on-policy logit/KL distillation | Run with `enable_thinking=False` for fast labeling (there is **no separate Instruct checkpoint** for Qwen3.5-35B-A3B) |
| **Action-tag second opinion:** `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` (the decision model already scored in `evals/nemotron_decision.py`) | ~8B, bidirectional decision model (not a generative tool caller) | ~16 GB / **~18–20 GB** (BF16, one forward pass per prompt, short ctx; estimated from ~8B params × 2 bytes) | Picks **1 of 12 actions** (10 skills + `respond` + `ask_user`) and returns a per-option probability vector in a single forward pass; **generates no tool arguments**. Repo owner reports it classifies the action tag nearly as well as the larger teachers; no result file is committed here, so this is re-verified in §3.2 step 0 | Independent action-tag classifier over every teacher-generated example; its probability for the teacher's tag is the confidence score used by the filter in §3.2 |
| *Discarded second opinion:* `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` ([HF card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)) | 30B / 3.5B active | ~60 GB / ~68 GB | Official card: **BFCL-V4 53.8** | Discarded: a second 60+ GB generative pass (12–20 min) to re-do a job the 8B Decision model does in one forward pass at ~¼ of the VRAM, with per-option probabilities that give a usable confidence score; its BFCL-V4 is also well below the main teacher's 67.3 |
| *Backup (demoted):* `Qwen/Qwen3-30B-A3B-Instruct-2507` ([HF card](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507)) | 30.5B / 3.3B active | ~61.1 GB / ~68.5 GB | Non-thinking Instruct checkpoint, **different tokenizer (`vocab_size = 151,936`)** | Demoted to backup only (breaks future logit distillation and Qwen3.5 XML format parity) |
| *Newer watch-list:* `Qwen/Qwen3.6-35B-A3B` ([HF card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)) | 35B / 3B active | ~70 GB / ~84 GB | Same 248,320 vocab & Gated DeltaNet MoE architecture, newer release | Not chosen yet: **no published BFCL-V4 score** on its card |

- **Sequential GPU execution (zero VRAM contention on 96 GB):**
  1. **Subprocess 1 (Main teacher):** Load `Qwen/Qwen3.5-35B-A3B` in BF16 (`enable_thinking=False`, ~70–84 GB VRAM) -> generate tool-calling / `respond` / `ask_user` labels for ~4,000 synthetic prompts -> write raw teacher JSONL -> exit subprocess and free all 96 GB VRAM.
  2. **Subprocess 2 (Action-tag classifier):** Load `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` (BF16, ~16 GB weights, ~18–20 GB peak) -> for each of the same ~4,000 prompts, build the same request shape used in `evals/nemotron_decision.py` (user message, language, synthetic clock line, all 12 action criteria) -> write the top choice and the full 12-way probability vector to JSONL (so the threshold can be re-swept on CPU without another GPU pass) -> exit subprocess. It sees only the prompt, never the teacher's output or `routeIntent`, so its vote is independent.
  3. **Subprocess 3 (Deterministic merge & guard, CPU):** Run Hermit's `routeIntent` + `extractWhen` / normalizers + skill-schema validation of non-temporal arguments + the Decision-probability tag filter (§3.2) + n-gram overlap guard -> write final SFT train/val JSONL files.
  4. **Subprocess 4+ (Student LoRA training & eval):** Load `qvac/BotPsy-0.8B` in BF16 (~5.0–6.5 GB VRAM) -> train LoRA adapters and run the ablation matrix with full GPU headroom.
- **Co-residency:** weights alone (~70 GB teacher + ~16 GB Decision model = ~86 GB) would leave only ~10 GB of the 96 GB for the teacher's KV cache and activations, less than the 12–20 GB margin the teacher already needs. The two are therefore **kept sequential**; because the Decision pass is a single forward pass per prompt, sequencing costs only a few minutes. The Decision model alone (~18–20 GB) also runs on a 24 GB GPU, and could co-reside with student training (~5–6.5 GB) if that is ever useful.

---

## 3. Phase 2: Experimental Plan

### 3.1 Testable Hypotheses

| ID | Hypothesis | Quantitative Pass Criterion (mean over 3 seeds on `blind100`) |
| --- | --- | --- |
| **H1 (Label Source & Router Ceiling)** | Comparing label sources (`routeIntent`-only vs `teacher`-only vs `hybrid + Nemotron Decision tag filter`), a LoRA recovers most of the router gap without `--router`, and teacher / tag-filtered hybrid labels exceed the `routeIntent`-only ceiling on ambiguous or out-of-pattern prompts. | (a) Best LoRA (`no router, with normalize`) recovers **≥ 70%** of the `blind100` gap between Base (`no router, with normalize`) and Base (`with router, with normalize`) and reaches **≥ 85% `choice_accuracy`** without `--router`. (b) `hybrid` (or `teacher`-only) LoRA beats `routeIntent`-only LoRA on `blind100` `choice_accuracy` by **≥ 2 percentage points** (with fewer `routeIntent` false-narrowing errors). |
| **H2 (Argument Formatting)** | Training on tag-filtered teacher/hybrid tool calls (with non-temporal args validated against the skill schemas and cleaned by Hermit's normalizers) teaches clean argument formatting (`remember.fact`, `reply_message.text`, `read_messages.contact`, valid Qwen3.5 XML schema) so raw args match without non-temporal normalizers. | On non-temporal families (`memory`, `messaging`, `ask`, `chat`, `decline`), the winning LoRA (`no router, no normalize`) stays within **≤ 3 percentage points** of the same LoRA (`no router, with normalize`). |
| **H3 (Relative Dates Stay in Code)** | Even after LoRA training with varied synthetic clocks and deterministically resolved training targets, relative-date resolution (`remind.at`, `calendar_add.start/end`, `calendar_read.from/to`) still degrades significantly when `extractWhen` is turned off. | On the `time` and `calendar` families of `blind100`, removing `--normalize` drops LoRA full accuracy by **≥ 10 percentage points**, confirming that deterministic time resolution must remain in code. |
| **H4 (Tag Filter Value)** | Dropping teacher examples whose action tag gets Decision-8B probability < 0.50 raises label quality without starving the dataset or the student. | (a) CPU-only, on the ~300 synthetic validation prompts that have template ground truth: kept-label tag accuracy is **≥ 98%** and **≥ 1 point above** unfiltered teacher labels, with **≥ 70% retention** overall and **≥ 50% retention** per class (`respond`, `ask_user`, each skill). (b) Downstream: A3 (filtered hybrid) is **≥ 1 point above** A2 (unfiltered teacher) on `blind100` `choice_accuracy`, or within **0.5 point** of it with equal-or-better `respond`/`ask_user` family accuracy while training on fewer examples. |

### 3.2 Synthetic Training Data, Consensus Labeling, and Anti-Contamination Guard

1. **Prompt pool (~4,000 raw synthetic bilingual `es`/`en` prompts -> ~2,800–3,200 kept train + 300 val after disagreement filtering):**
   - Generated from domain templates covering all 10 `firstWinSkills` + plain chat + out-of-scope declines + underspecified `ask_user` prompts, with phrasing diversity (`voseo`, `tuteo`, casual English) and **randomized clocks** (never fixed to `2026-11-11`).
   - Target class balance after filtering: **~65–70%** positive tool calls across the 10 skills, **~20%** `respond` (chat + declines), **~10–15%** `ask_user`.
2. **Action-tag filter: Nemotron 3.5 Decision 8B disagreement rule.**
   Let `T` be the action tag of the teacher example (`Qwen/Qwen3.5-35B-A3B`), `N` the top choice of `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`, and `p_T` the probability the Decision model assigns to `T` in its 12-way probability vector (it classifies from the prompt alone, independently of the teacher and of `routeIntent`).
   - **Step 0 (sanity check, before any filtering):** run the existing `evals/nemotron_decision.py --set all` once, unchanged, to record the Decision model's choice accuracy on the 140 frozen cases, since no result file is committed. This is a report-only check: **the threshold below is fixed a priori and is never tuned on `core40`/`blind100`** (consistent with the holdout rule).
   - **Rule (single threshold): keep the example only if `p_T ≥ 0.50`; otherwise drop it** (quarantined into a diagnostic log together with the full probability vector). Because the 12 probabilities sum to 1, `p_T ≥ 0.50` already implies `N == T`, so this one condition covers both failure modes: a hard disagreement (`N ≠ T`) and an agreement without majority confidence (`N == T` but `p_T < 0.50`, i.e. a near-tie).
   - **Why 0.50:** with 12 options a uniform guess is ~0.08, so `p_T ≥ 0.50` means the classifier puts at least half of its mass on the teacher's tag and no competitor can match it. It needs no per-class tuning, and the dropped region is exactly the boundary prompts (`respond` vs `ask_user`, or a skill vs `ask_user` when a detail is missing) where teacher labels are least reliable. The threshold is re-swept on CPU at **0.35 / 0.50 / 0.65** using the stored probability vectors, on the synthetic validation prompts with template ground truth only, to report retention vs tag accuracy (H4a); 0.50 stays the default unless that sweep shows a clear problem.
   - **Strict tags:** for training labels, `respond` vs `ask_user` counts as a disagreement, even though Hermit's *scoring* choice rule also accepts `ask_user` where `respond` is expected. Training labels should teach the sharper behavior.
   - **Drop-rate guardrails:** expected overall drop is ~20–30% (matching ~4,000 raw -> ~2,800–3,200 train + 300 val). Per-class retention is reported. If any class keeps < 50% or the overall drop exceeds 35%, **do not lower the threshold silently**: generate more prompts for the starved class (class balance targets below must hold after filtering) and report the drop rate.
   - **Action-to-tag mapping (checked against the repo):** the Decision model's 12 actions are exactly Hermit's choice tags, with no translation layer: the 10 skills in `evals/data/skills_menu.json` (`remember`, `recall`, `forget`, `remind`, `reminders_list`, `reminder_cancel`, `calendar_read`, `calendar_add`, `read_messages`, `reply_message`) plus `respond` (plain chat or decline) and `ask_user` (clarification). Its criteria text comes from the same menu descriptions and the script asserts exactly 12 criteria. `routeIntent`'s `out_of_scope` maps to `respond`. There is **no Hermit skill outside its action list today**; if the menu grows, the criteria must grow with it, the 0.50 threshold must be re-validated (the uniform baseline changes), and any teacher tag the Decision model cannot score is **dropped, never auto-kept**.
   - **Arguments are not cross-checked by the Decision model** (it generates none). Non-temporal arguments are instead (a) validated against the selected skill's argument schema (required fields present, correct types, no extra keys; a failure drops the example), (b) cleaned by Hermit's normalizers, and (c) for prompts where `routeIntent` acts, tied to the routed skill by the hybrid rule below. The pairwise Jaccard / contact comparison between two generative models is removed.
   - **Temporal arguments are never checked by either model** because date/time fields (`remind.at`, `calendar_add.start/end`, `calendar_read.from/to`) are *always* overwritten deterministically by `extractWhen` / Hermit's normalizers against the example's synthetic clock—never trusted from the teacher or the Decision model.
3. **Three label sources built from the same prompt pool (for H1):**
   - **`routeIntent`-only:** Hermit's `routeIntent` picks the skill (or `out_of_scope` -> `respond`); slot values come from templates + Hermit normalizers. Prompts where `routeIntent` does not narrow/force use template ground truth.
   - **`teacher`-only:** `Qwen/Qwen3.5-35B-A3B` (`enable_thinking=False`) predicts the choice and arguments; temporal and non-temporal args are passed through Hermit's normalizers.
   - **`hybrid` (primary candidate — router + teacher + Decision-8B tag filter):**
     - Where `routeIntent` acts (narrows/forces a skill or flags `out_of_scope`): require `routeIntent` and `Qwen3.5-35B-A3B` to agree on the choice (`out_of_scope` requires `respond`), **and** `p_T ≥ 0.50` from Nemotron 3.5 Decision 8B.
     - Where `routeIntent` does *not* act (all 10 skills open): use `Qwen3.5-35B-A3B`'s label only if Nemotron 3.5 Decision 8B gives its tag `p_T ≥ 0.50`.
     - **Drop all failures** (any `routeIntent` vs teacher mismatch, `p_T < 0.50`, or non-temporal argument schema failure).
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
| A2 | LoRA (`teacher`-only: `Qwen3.5-35B-A3B`) | off | on | Measures pure single-teacher distillation |
| A3 | LoRA (`hybrid`: `routeIntent` + `Qwen3.5-35B-A3B` + Nemotron 3.5 Decision 8B tag filter, `p_T ≥ 0.50`) | off | on | Primary candidate; A3 vs A2 isolates the value of the tag filter (H4b) |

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

### 3.5 Compute, VRAM, and Runtime Budget (Molab RTX PRO 6000 96 GB)

All heavy models run **sequentially in separate subprocesses** so GPU VRAM is fully released between stages:

- **Step 1 — Main teacher labeling (`Qwen/Qwen3.5-35B-A3B`, BF16, `enable_thinking=False`):**
  - Peak VRAM: **~76–84 GB** (weights ~70 GB + short-context KV cache; text-only, no vision inputs) — fits on 96 GB with ~12–20 GB margin.
  - Runtime: **~15–25 min** for ~4,000 synthetic prompts (~100 output tokens each, batched decode with 3B active params). Subprocess exits and frees GPU.
- **Step 2 — Action-tag classification (`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`, one forward pass per prompt, no decoding):**
  - Peak VRAM: **~18–20 GB** (weights ~16 GB + activations) — fits on 96 GB with a very large margin and also on a 24 GB GPU. It is **not co-loaded with the teacher** (see §2.5: ~86 GB of weights would leave ~10 GB of headroom).
  - Runtime: **~3–6 min** for ~4,000 prompts (~1–2 min model load + short batched forward passes; replaces the former 12–20 min generative pass; an estimate, since per-prompt latency is not committed). Writes the 12-way probabilities to JSONL. Subprocess exits and frees GPU. **Step 2a (one-off, ~1 min):** `evals/nemotron_decision.py --set all` sanity run on the 140 cases (report only).
- **Step 3 — Deterministic merge, schema validation, tag filter & overlap guard (CPU):** **< 1 min**.
- **Step 4 — Student LoRA training (`qvac/BotPsy-0.8B`, BF16 LoRA, `r=16`):**
  - Peak VRAM: **~5.0–6.5 GB** (1.6 GB frozen BF16 weights + 0.3 GB LoRA/AdamW + 3.0–4.5 GB activations with gradient checkpointing).
  - Runtime: **~1.5–2.5 min per run** on RTX PRO 6000 -> 3 label sources × 3 seeds = 9 runs ≈ **~15–22 min**.
- **Step 5 — Ablation evaluation (`evals/baseline.py`, 140 cases per run):**
  - Stage A (9 runs) + Stage B (21 remaining runs) = **30 eval runs × ~3 min ≈ ~1.5 hours** on RTX PRO 6000.
- **Total end-to-end budget on Molab RTX PRO 6000 (96 GB):** **~2.2–2.6 hours** (previously ~2.3–2.8 h; the lighter Decision model saves ~9–14 min plus model-download time). Sum: Step 1 15–25 + Step 2/2a 4–7 + Step 3 <1 + Step 4 15–22 + Step 5 ~90 = ~125–145 min, plus ~10 min of downloads/loads ≈ 2.2–2.6 h; well within Molab's 12-hour session limit. *(On a low-tier 16–24 GB GPU, Step 2 (~18–20 GB), Step 4 and Step 5 still run; only the teacher step needs the 96 GB card, or pre-labeled datasets.)*

### 3.6 Planned Phase 3 Deliverables (Not Yet Implemented)

Once this plan is approved, Phase 3 will add:
1. `training/data_gen.py` — synthetic bilingual prompt generator, sequential `Qwen3.5-35B-A3B` labeling + `Nemotron-3.5-Decision-8B` action-tag classification (same request shape as `evals/nemotron_decision.py`), `routeIntent` + `extractWhen` deterministic normalization, skill-schema validation, `p_T ≥ 0.50` tag filtering, and strict n-gram overlap guard against `core40.json` and `blind100.json`.
2. `training/train_lora.py` — BF16 PEFT/TRL SFT trainer targeting `Qwen3_5ForConditionalGeneration` text layers.
3. `evals/baseline.py` `--adapter` flag — loads a PEFT LoRA adapter on top of `--model` for apples-to-apples evaluation across the ablation matrix.
4. `notebooks/lora_train.py` — Molab-runnable marimo notebook (passing `marimo check`) running Steps 1–5 in isolated subprocesses.
5. Unit tests covering data generation, tag-probability filtering (including threshold edge cases and unscorable tags), schema validation, overlap guard rejection, and adapter loading.

### 3.7 Risks and Mitigations (Action-Tag Filter)

| Risk | Why it matters | Mitigation |
| --- | --- | --- |
| **Unverified Decision-model accuracy** | The owner reports it is nearly as good as the larger teachers at classifying the tag, but no result file is committed in this repo. | Step 0/2a: run the existing `evals/nemotron_decision.py --set all` once (report only). If its choice accuracy on the 140 cases is clearly below the teacher's, treat the filter as a diagnostic (log only) and fall back to A2 as the primary arm. |
| **Filter removes the hard examples** | Disagreement concentrates on the `respond` / `ask_user` / skill boundary. Dropping it can teach confident-but-wrong behavior (Hammer's irrelevance failure; the no-call collapse in §2.1). | Per-class retention is reported; ≥ 50% retention per class is required (H4a). Starved classes are fixed by generating more prompts, not by lowering the threshold. The A1/A2 arms (no Decision filter) keep the comparison honest. |
| **Selection bias toward easy prompts** | High-confidence prompts are the easy ones, so the student may see fewer boundary cases. | Keep the quarantine log with probability vectors; compare A3 vs A2 on the `ask_user` / `decline` families, not only overall (H4b). |
| **Arguments go unchecked by the classifier** | The Decision model cannot detect a wrong `contact` or a mangled `text`. | Schema validation + Hermit normalizers on non-temporal args; H2 measures the residual error with normalizers off; temporal args stay in `extractWhen` (H3). |
| **Closed 12-action space** | A new skill is invisible to the classifier and shifts the probability baseline. | The script asserts 12 criteria; any menu change forces threshold re-validation, and unscorable tags are dropped. |
| **Shared bias / independence** | Both models read the same synthetic prompts, so prompt-level blind spots are shared. | The Decision model never sees the teacher's output or `routeIntent`; labels are also checked against template ground truth where it exists. |
| **Custom pipeline code** | `evals/nemotron_decision.py` loads the model with `trust_remote_code=True` and the `decision` pipeline, which depends on the installed `transformers` version. | Pin the model revision and `transformers` version, and run it in its own isolated subprocess on the Molab box. |
| **Contamination** | Any tuning on `core40`/`blind100` breaks the holdout rule. | Threshold fixed a priori; sweeps use only synthetic validation prompts; the overlap guard is unchanged. |
