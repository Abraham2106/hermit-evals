# LoRA Feasibility Plan: Replacing Hermit's Router and Normalizers on `qvac/BotPsy-0.8B`

## 1. Problem Statement and Measured Baseline

On the 140 frozen Hermit evaluation cases (`core40` + `blind100`, pinned to `DojoCodingLabs/hermit@3b88b52`), running `evals/baseline.py --mode hermit_skills` in BF16 (`transformers==5.27.1`) with two-phase thinking (256 think + 512 reply), BotPsy sampling (`T=0.3`, `top_p=0.95`, `top_k=20`, `presence_penalty=1.5`, `seed=7`), and Hermit's `menu` prompt produces:

| Configuration | `core40` (full) | `blind100` (full) | Notes |
| --- | ---: | ---: | --- |
| Upstream Hermit reference (Q4_K_M, full harness) | 40/40 (100.0%) | 93/100 (93.0%) | `routeIntent` + `skill.normalize` + grammar |
| `evals/baseline.py` BF16, full harness (`--router` + `--normalize`) | 38/40 (95.0%) | 89/100 (89.0%) | Matches upstream within 2–4 pts |
| `evals/baseline.py` BF16, no router, no normalize | 36/40 (90.0%) | 66/100 (66.0%) | **-23 pts** on `blind100` |

Roughly **23 points on `blind100`** come from deterministic code (`routeIntent` narrowing/forcing/out-of-scope rejection + `skill.normalize` rewriting relative dates, contacts, and instruction wrappers) rather than the 0.8B weights alone. The goal of this study is to test whether a LoRA adapter on `qvac/BotPsy-0.8B`—trained with `routeIntent`, a larger same-family teacher (`Qwen/Qwen3.5-35B-A3B`), or a consensus hybrid cross-checked by a second model family (`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`)—can recover or exceed that gap while keeping the student model self-contained.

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
- **Takeaway for Hermit:** Neither the 0.8B student, the 35B Qwen3.5 teacher, nor the 30B Nemotron cross-checker should be trusted for date arithmetic. All temporal arguments (`remind.at`, `calendar_add.start/end`, `calendar_read.from/to`) in training labels must always be resolved deterministically by `extractWhen` / Hermit's normalizers against each example's synthetic clock.

### 2.4 Keeping Thinking On vs Off

- **Cross-format SFT** ([github.com/NielsRogge/agent-distill](https://github.com/NielsRogge/agent-distill)) on Qwen3.5 reasoning students demonstrated that training on clean target actions with empty think blocks (`<think>\n\n</think>\n<tool_call>...`) while keeping thinking **enabled at inference** (with a hard token budget, as in the Qwen3 fusion/budget design, [dmxsf.com/en/blog/qwen3-technical-report](https://dmxsf.com/en/blog/qwen3-technical-report/)) reached 98.1% on MCP tool use without needing synthetic CoT traces.
- **Recommendation:** Keep **thinking ON at inference** (two-phase 256-token budget + 512-token reply, identical to `evals/baseline.py --mode hermit_skills`) as the primary evaluation setting, and train SFT with empty `<think>\n\n</think>` blocks so the adapter does not waste its 256-token budget on verbose reasoning. Include a secondary check with `--no-thinking` to test whether the LoRA makes thinking unnecessary (cutting latency ~3–4x).

### 2.5 Teacher Model and Cross-Family Second Opinion (96 GB GPU Budget)

Because `routeIntent` is a rule-based regex/n-gram router, training *only* on `routeIntent` caps the student at the router's own blind spots. At the same time, distilling from a single teacher risks propagating that family's systematic quirks. On Molab's 96 GB RTX PRO 6000, we can run a strong **primary teacher** and a **cross-family second-opinion verifier** sequentially in isolated subprocesses:

| Role & Model | Params (Total / Active) | BF16 VRAM (Weights / Total) | Tool Benchmarks & Key Properties | Notes |
| --- | --- | --- | --- | --- |
| **Main teacher:** `Qwen/Qwen3.5-35B-A3B` ([HF card](https://huggingface.co/Qwen/Qwen3.5-35B-A3B), [VRAM recipe](https://wingsmith.dev/models/qwen3-5-35b-a3b)) | 35B / 3B active (256 experts, 8+1 active) | ~70 GB / **~80–84 GB** (BF16, short ctx) | Official card: **BFCL-V4 67.3**, **TAU2-Bench 81.2** *(note: both measured in thinking mode)*; native Qwen3.5 XML tool format; **exact same tokenizer as `qvac/BotPsy-0.8B` (`vocab_size = 248,320`)**, enabling future on-policy logit/KL distillation | Run with `enable_thinking=False` for fast labeling (there is **no separate Instruct checkpoint** for Qwen3.5-35B-A3B) |
| **Cross-family second opinion:** `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` ([HF card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)) | 30B / 3.5B active (23 Mamba-2/MoE + 6 Attn, 128+1 experts, 6 active) | ~60 GB / **~68 GB** (BF16, short ctx) | Official card: **BFCL-V4 53.8**; supports English and Spanish; independent Mamba-2/Nemotron family; thinking disable-able via chat template flag | Used as cross-family filter to drop or flag ambiguous / hallucinated teacher labels |
| *Backup (demoted):* `Qwen/Qwen3-30B-A3B-Instruct-2507` ([HF card](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507)) | 30.5B / 3.3B active | ~61.1 GB / ~68.5 GB | Non-thinking Instruct checkpoint, **different tokenizer (`vocab_size = 151,936`)** | Demoted to backup only (breaks future logit distillation and Qwen3.5 XML format parity) |
| *Newer watch-list:* `Qwen/Qwen3.6-35B-A3B` ([HF card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)) | 35B / 3B active | ~70 GB / ~84 GB | Same 248,320 vocab & Gated DeltaNet MoE architecture, newer release | Not chosen yet: **no published BFCL-V4 score** on its card |

- **Sequential GPU execution (zero VRAM contention on 96 GB):**
  1. **Subprocess 1 (Main teacher):** Load `Qwen/Qwen3.5-35B-A3B` in BF16 (`enable_thinking=False`, ~70–84 GB VRAM) -> generate tool-calling / `respond` / `ask_user` labels for ~4,000 synthetic prompts -> write raw teacher JSONL -> exit subprocess and free all 96 GB VRAM.
  2. **Subprocess 2 (Second opinion):** Load `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` (thinking disabled via chat template, ~60–68 GB VRAM) -> independently label the same ~4,000 prompts -> write Nemotron JSONL -> exit subprocess and free all 96 GB VRAM.
  3. **Subprocess 3 (Deterministic merge & guard, CPU):** Run Hermit's `routeIntent` + `extractWhen` / normalizers + cross-family consensus filtering + n-gram overlap guard -> write final SFT train/val JSONL files.
  4. **Subprocess 4+ (Student LoRA training & eval):** Load `qvac/BotPsy-0.8B` in BF16 (~5.0–6.5 GB VRAM) -> train LoRA adapters and run the ablation matrix with full GPU headroom.

---

## 3. Phase 2: Experimental Plan

### 3.1 Testable Hypotheses

| ID | Hypothesis | Quantitative Pass Criterion (mean over 3 seeds on `blind100`) |
| --- | --- | --- |
| **H1 (Label Source & Router Ceiling)** | Comparing label sources (`routeIntent`-only vs `teacher`-only vs `hybrid + Nemotron cross-check`), a LoRA recovers most of the router gap without `--router`, and teacher / cross-checked hybrid labels exceed the `routeIntent`-only ceiling on ambiguous or out-of-pattern prompts. | (a) Best LoRA (`no router, with normalize`) recovers **≥ 70%** of the `blind100` gap between Base (`no router, with normalize`) and Base (`with router, with normalize`) and reaches **≥ 85% `choice_accuracy`** without `--router`. (b) `hybrid` (or `teacher`-only) LoRA beats `routeIntent`-only LoRA on `blind100` `choice_accuracy` by **≥ 2 percentage points** (with fewer `routeIntent` false-narrowing errors). |
| **H2 (Argument Formatting)** | Training on cross-checked teacher/hybrid tool calls (with non-temporal args cleaned by Hermit's normalizers) teaches clean argument formatting (`remember.fact`, `reply_message.text`, `read_messages.contact`, valid Qwen3.5 XML schema) so raw args match without non-temporal normalizers. | On non-temporal families (`memory`, `messaging`, `ask`, `chat`, `decline`), the winning LoRA (`no router, no normalize`) stays within **≤ 3 percentage points** of the same LoRA (`no router, with normalize`). |
| **H3 (Relative Dates Stay in Code)** | Even after LoRA training with varied synthetic clocks and deterministically resolved training targets, relative-date resolution (`remind.at`, `calendar_add.start/end`, `calendar_read.from/to`) still degrades significantly when `extractWhen` is turned off. | On the `time` and `calendar` families of `blind100`, removing `--normalize` drops LoRA full accuracy by **≥ 10 percentage points**, confirming that deterministic time resolution must remain in code. |

### 3.2 Synthetic Training Data, Consensus Labeling, and Anti-Contamination Guard

1. **Prompt pool (~4,000 raw synthetic bilingual `es`/`en` prompts -> ~2,800–3,200 kept train + 300 val after disagreement filtering):**
   - Generated from domain templates covering all 10 `firstWinSkills` + plain chat + out-of-scope declines + underspecified `ask_user` prompts, with phrasing diversity (`voseo`, `tuteo`, casual English) and **randomized clocks** (never fixed to `2026-11-11`).
   - Target class balance after filtering: **~65–70%** positive tool calls across the 10 skills, **~20%** `respond` (chat + declines), **~10–15%** `ask_user`.
2. **Definition of "clear disagreement" (Nemotron cross-check):**
   A teacher label from `Qwen/Qwen3.5-35B-A3B` is **dropped** (or quarantined into a diagnostic log) if `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` produces a clear disagreement, defined as either:
   - **Action choice mismatch:** Different skill ID, or one chooses a skill while the other chooses `respond`/`ask_user`, or `ask_user` vs `respond` on prompts explicitly intended as clarification vs decline.
   - **Materially different non-temporal arguments** (when both select the same skill):
     - `read_messages` / `reply_message`: different `contact` name/group after Unicode folding (or one populates `contact` and the other omits it).
     - `remember` / `recall` / `forget` / `reply_message` / `remind` (`text`) / `calendar_add` (`title`): token Jaccard similarity **< 0.50** after Unicode folding and stopword removal on the normalized non-temporal text argument.
   - **Temporal arguments are excluded from model-to-model comparison** because date/time fields (`remind.at`, `calendar_add.start/end`, `calendar_read.from/to`) are *always* overwritten deterministically by `extractWhen` / Hermit's normalizers against the example's synthetic clock—never trusted from either teacher or verifier.
3. **Three label sources built from the same prompt pool (for H1):**
   - **`routeIntent`-only:** Hermit's `routeIntent` picks the skill (or `out_of_scope` -> `respond`); slot values come from templates + Hermit normalizers. Prompts where `routeIntent` does not narrow/force use template ground truth.
   - **`teacher`-only:** `Qwen/Qwen3.5-35B-A3B` (`enable_thinking=False`) predicts the choice and arguments; temporal and non-temporal args are passed through Hermit's normalizers.
   - **`hybrid` (primary candidate — router + teacher + Nemotron cross-check):**
     - Where `routeIntent` acts (narrows/forces a skill or flags `out_of_scope`): require `routeIntent` and `Qwen3.5-35B-A3B` to agree on the choice, and require no clear disagreement from `Nemotron-3-Nano-30B-A3B`.
     - Where `routeIntent` does *not* act (all 10 skills open): use `Qwen3.5-35B-A3B`'s label only if `Nemotron-3-Nano-30B-A3B` has no clear disagreement.
     - **Drop all disagreements** (any `routeIntent` vs teacher mismatch or clear teacher vs Nemotron disagreement).
     - Resolve all temporal args via `extractWhen` / Hermit normalizers, clean non-temporal args via Hermit normalizers, and format into native Qwen3.5 XML `<tool_call>` targets with empty `<think>\n\n</think>`.
4. **Strict anti-contamination rules (hard failure in data-gen and CI):**
   - **Never** use `evals/data/core40.json` or `evals/data/blind100.json` as seeds, templates, few-shot examples, or teacher/verifier prompts.
   - Run an automated **n-gram overlap guard** against all 140 prompts in `core40.json` + `blind100.json` after Unicode NFKD folding, lowercasing, and punctuation stripping:
     - Fail on any exact normalized match.
     - Fail on any shared **character 15-gram**, **word 4-gram** (excluding short boilerplate), or token Jaccard similarity **≥ 0.50**.
   - Log maximum observed similarity and reject/regenerate colliding samples before writing the dataset.

### 3.3 Ablation Matrix

Two-stage evaluation on the full 140-case benchmark (`core40` + `blind100`), **3 seeds (`7, 42, 123`)** per condition, reporting **mean ± std (and min–max spread)** for `choice_accuracy`, `full_accuracy`, per-family accuracy, disagreement drop rate, and truncation rates (`think_truncated`, `tool_call_truncated`):

**Stage A — Label-source comparison (tests H1, 3 seeds each, `no router, with normalize`):**

| # | Model / Label Source | `--router` | `--normalize` | Purpose |
| --- | --- | :---: | :---: | --- |
| A1 | LoRA (`routeIntent`-only labels) | off | on | Measures ceiling of distilling rules alone |
| A2 | LoRA (`teacher`-only: `Qwen3.5-35B-A3B`) | off | on | Measures pure single-teacher distillation |
| A3 | LoRA (`hybrid`: `routeIntent` + `Qwen3.5-35B-A3B` + `Nemotron` cross-check) | off | on | Primary candidate: multi-family consensus filtering |

**Stage B — Full 2×2×2 matrix for Base vs winning LoRA from Stage A (tests H1–H3, 3 seeds each):**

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
- **Step 2 — Cross-family verification (`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`, thinking disabled):**
  - Peak VRAM: **~64–70 GB** (weights ~60 GB + KV/Mamba state) — fits on 96 GB with ~26 GB margin.
  - Runtime: **~12–20 min** for ~4,000 prompts (3.5B active params, batched). Subprocess exits and frees GPU.
- **Step 3 — Deterministic merge, normalization & overlap guard (CPU):** **< 1 min**.
- **Step 4 — Student LoRA training (`qvac/BotPsy-0.8B`, BF16 LoRA, `r=16`):**
  - Peak VRAM: **~5.0–6.5 GB** (1.6 GB frozen BF16 weights + 0.3 GB LoRA/AdamW + 3.0–4.5 GB activations with gradient checkpointing).
  - Runtime: **~1.5–2.5 min per run** on RTX PRO 6000 -> 3 label sources × 3 seeds = 9 runs ≈ **~15–22 min**.
- **Step 5 — Ablation evaluation (`evals/baseline.py`, 140 cases per run):**
  - Stage A (9 runs) + Stage B (21 remaining runs) = **30 eval runs × ~3 min ≈ ~1.5 hours** on RTX PRO 6000.
- **Total end-to-end budget on Molab RTX PRO 6000 (96 GB):** **~2.3–2.8 hours** (well within Molab's 12-hour session limit). *(On a low-tier 16–24 GB GPU, Step 4 and Step 5 still run identically in ~5–6.5 GB VRAM using pre-labeled datasets.)*

### 3.6 Planned Phase 3 Deliverables (Not Yet Implemented)

Once this plan is approved, Phase 3 will add:
1. `training/data_gen.py` — synthetic bilingual prompt generator, sequential `Qwen3.5-35B-A3B` labeling + `Nemotron-3-Nano-30B-A3B` cross-checking, `routeIntent` + `extractWhen` deterministic normalization, disagreement filtering, and strict n-gram overlap guard against `core40.json` and `blind100.json`.
2. `training/train_lora.py` — BF16 PEFT/TRL SFT trainer targeting `Qwen3_5ForConditionalGeneration` text layers.
3. `evals/baseline.py` `--adapter` flag — loads a PEFT LoRA adapter on top of `--model` for apples-to-apples evaluation across the ablation matrix.
4. `notebooks/lora_train.py` — Molab-runnable marimo notebook (passing `marimo check`) running Steps 1–5 in isolated subprocesses.
5. Unit tests covering data generation, disagreement filtering, overlap guard rejection, and adapter loading.
