# LoRA Feasibility Plan: Replacing Hermit's Router and Normalizers on `qvac/BotPsy-0.8B`

## 1. Problem Statement and Measured Baseline

On the 140 frozen Hermit evaluation cases (`core40` + `blind100`, pinned to `DojoCodingLabs/hermit@3b88b52`), running `evals/baseline.py --mode hermit_skills` in BF16 (`transformers==5.27.1`) with two-phase thinking (256 think + 512 reply), BotPsy sampling (`T=0.3`, `top_p=0.95`, `top_k=20`, `presence_penalty=1.5`, `seed=7`), and Hermit's `menu` prompt produces:

| Configuration | `core40` (full) | `blind100` (full) | Notes |
| --- | ---: | ---: | --- |
| Upstream Hermit reference (Q4_K_M, full harness) | 40/40 (100.0%) | 93/100 (93.0%) | `routeIntent` + `skill.normalize` + grammar |
| `evals/baseline.py` BF16, full harness (`--router` + `--normalize`) | 38/40 (95.0%) | 89/100 (89.0%) | Matches upstream within 2–4 pts |
| `evals/baseline.py` BF16, no router, no normalize | 36/40 (90.0%) | 66/100 (66.0%) | **-23 pts** on `blind100` |

Roughly **23 points on `blind100`** come from deterministic code (`routeIntent` narrowing/forcing/out-of-scope rejection + `skill.normalize` rewriting relative dates, contacts, and instruction wrappers) rather than the 0.8B weights alone. The goal of this study is to test whether a LoRA adapter on `qvac/BotPsy-0.8B` can internalize most of that gap while keeping the model self-contained.

---

## 2. Phase 1: Research Findings

### 2.1 Distilling Rule-Based Routers and Tool Selection into Small Models

- **TinyAgent** ([arxiv.org/abs/2409.00608](https://arxiv.org/abs/2409.00608)) fine-tuned a 1.1B model (`TinyLlama-1.1B`) with LoRA on curated function-calling plans including negative/irrelevant tools in the prompt, lifting plan success from **12.71% to 78.89%**. Even after fine-tuning, TinyAgent still benefited from a lightweight tool retriever (DeBERTa-v3-small) to trim the candidate tool set and cut prompt length.
- **Hammer** ([arxiv.org/abs/2410.04587](https://arxiv.org/abs/2410.04587)) showed a key failure mode when fine-tuning small function-calling models: improving tool-call accuracy degrades **irrelevance detection** (knowing when *not* to call a tool, corresponding to Hermit's `respond` / `decline` and `ask_user` families). Adding ~12% explicit irrelevance/abstention examples recovered abstention without losing tool accuracy.
- **Qwen3.5-0.8B tool-calling distillation** ([jayyu.dev/blog/qwen-tool-calling-distillation](https://jayyu.dev/blog/qwen-tool-calling-distillation/)) distilled `Qwen3.5-4B` into `Qwen3.5-0.8B` on single-turn BFCL-V4 tool calls. With only ~10% no-call examples, no-call accuracy collapsed from 79.1% to 38.2%. Rebalancing the dataset to **~29% no-call examples** lifted overall accuracy from **57.8% to 71.1%** (outscoring stock `Qwen3.5-2B`) and recovered no-call accuracy to **81.1%**, with plain SFT matching on-policy distillation (71.7% vs 71.1%).
- **Takeaway for Hermit:** Distilling `routeIntent`'s decisions into a LoRA on `BotPsy-0.8B` is well supported, *provided* the training mix includes a substantial share (**25–35%**) of `respond` (plain chat + out-of-scope declines) and `ask_user` (missing-detail clarifications) examples alongside positive tool calls.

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
- **Takeaway for Hermit:** A LoRA on a 0.8B model can reliably learn *clean argument formatting* (stripping `"dile a Ana que..."` or `"recuerda que..."`, populating `contact`, emitting ISO-shaped strings), but **relative-date arithmetic (`"el viernes de 10 a 11"`, `"en 2 horas"`, `"pasado mañana"` against a moving clock) is structurally better left to deterministic code (`extractWhen`)**.

### 2.4 Keeping Thinking On vs Off

- **Cross-format SFT** ([github.com/NielsRogge/agent-distill](https://github.com/NielsRogge/agent-distill)) on Qwen3.5 reasoning students demonstrated that training on clean target actions with empty think blocks (`<think>\n\n</think>\n<tool_call>...`) while keeping thinking **enabled at inference** (with a hard token budget, as in the Qwen3 fusion/budget design, [dmxsf.com/en/blog/qwen3-technical-report](https://dmxsf.com/en/blog/qwen3-technical-report/)) reached 98.1% on MCP tool use without needing synthetic CoT traces.
- **Recommendation:** Keep **thinking ON at inference** (two-phase 256-token budget + 512-token reply, identical to `evals/baseline.py --mode hermit_skills`) as the primary evaluation setting, and train SFT with short or empty `<think>` blocks (`<think>\n\n</think>` or concise 1-sentence routing rationale) so the adapter does not waste its 256-token budget on verbose reasoning. Include a secondary check with `--no-thinking` to test whether the LoRA makes thinking unnecessary (which would cut latency by ~3–4x).

---

## 3. Phase 2: Experimental Plan

### 3.1 Testable Hypotheses

| ID | Hypothesis | Quantitative Pass Criterion (mean over 3 seeds on `blind100`) |
| --- | --- | --- |
| **H1 (Router Gap)** | A LoRA trained on `routeIntent`-labeled synthetic data recovers most of the choice-selection gap without running `--router` at inference. | LoRA (`no router, with normalize`) recovers **≥ 70%** of the `blind100` gap between Base (`no router, with normalize`) and Base (`with router, with normalize`), and reaches **≥ 85% `choice_accuracy`** on `blind100` without `--router`. |
| **H2 (Argument Formatting)** | The LoRA learns clean argument extraction (`remember.fact`, `reply_message.text`, `read_messages.contact`, valid JSON/XML schema) so raw args match after only a minimal date-only normalizer. | On non-temporal families (`memory`, `messaging`, `ask`, `chat`, `decline`), LoRA (`no router, no normalize`) stays within **≤ 3 percentage points** of LoRA (`no router, with normalize`). |
| **H3 (Relative Dates Stay in Code)** | Even after LoRA training with varied synthetic clocks, relative-date resolution (`remind.at`, `calendar_add.start/end`, `calendar_read.from/to`) still degrades significantly when `extractWhen` is turned off. | On the `time` and `calendar` families of `blind100`, removing `--normalize` still drops LoRA full accuracy by **≥ 10 percentage points**, confirming that deterministic time resolution should remain in code. |

### 3.2 Synthetic Training Data Design and Anti-Contamination Guard

1. **Sources (100% synthetic, bilingual `es` / `en`):**
   - **Template generator** covering all 10 `firstWinSkills` + `respond` (chat + out-of-scope declines) + `ask_user` (underspecified requests), with randomized names, topics, phrasing styles (including Latin American `voseo` / `tuteo` and casual English), and **randomized clocks** (varying dates, weekdays, and times—never fixed to `2026-11-11` so the model cannot memorize one calendar week).
   - **Optional LLM paraphrasing** to expand linguistic diversity on top of templates while preserving intent and slots.
2. **Target mix (~3,000 training examples + 300 validation examples):**
   - ~65–70% positive tool calls balanced across all 10 skills, weighted slightly toward the weakest families (`time`, `calendar`, `messaging`, `reminder_cancel`).
   - ~20% `respond` (half plain chat, half out-of-scope declines: payments, web search, weather, music, translation, email—mirroring Hermit's `decline` boundary without copying any eval prompt).
   - ~10–15% `ask_user` (ambiguous or missing required slot: alarm with no time, reminder with no text or time, reply with no recipient or body).
3. **Labeling pipeline:**
   - Every synthetic prompt is labeled by running Hermit's exact `routeIntent` + `skill.normalize` logic against that example's randomized clock.
   - Examples where `routeIntent` flags `out_of_scope` get a concise polite decline (`respond`).
   - Examples where `routeIntent` narrows/forces a skill get the exact native `<tool_call><function=...><parameter=...></function></tool_call>` with normalized arguments.
   - Multi-turn or ambiguous examples without required slots get a short clarifying question (`ask_user`).
   - Prompt format during SFT matches `evals/baseline.py --mode hermit_skills` verbatim (`menu` system prompt with the 13 examples, all 10 tools exposed in the chat template so the model learns to route *without* tool narrowing).
4. **Strict anti-contamination rules (hard failure in CI/data-gen):**
   - **Never** read `evals/data/core40.json` or `evals/data/blind100.json` as seeds, templates, or paraphrase inputs.
   - Run an automated **n-gram overlap guard** comparing every generated training/validation prompt against all 140 prompts in `core40.json` + `blind100.json` after Unicode NFKD folding, lowercasing, and punctuation stripping:
     - Fail immediately on any exact normalized match.
     - Fail on any shared **character 15-gram** or **word 4-gram** (excluding boilerplate stop-phrases shorter than 4 content words) or token Jaccard similarity **≥ 0.50**.
   - Log the maximum observed similarity score and reject/regenerate any colliding sample before saving the dataset.

### 3.3 Ablation Matrix

Run **8 conditions × 3 random seeds (`seed ∈ {7, 42, 123}`)** on the full 140-case benchmark (`core40` + `blind100`), reporting **mean ± std (and min–max spread)** for both `choice_accuracy` and `full_accuracy`, plus per-family breakdowns (`ask`, `calendar`, `chat`, `decline`, `memory`, `messaging`, `time`) and truncation counts (`think_truncated`, `tool_call_truncated`):

| # | Model | `--router` | `--normalize` | Purpose |
| --- | --- | :---: | :---: | --- |
| 1 | Base `qvac/BotPsy-0.8B` | off | off | Raw baseline (known: 36/40, 66/100 at seed 7) |
| 2 | Base `qvac/BotPsy-0.8B` | off | on | Isolates normalizer contribution on base |
| 3 | Base `qvac/BotPsy-0.8B` | on | off | Isolates router contribution on base |
| 4 | Base `qvac/BotPsy-0.8B` | on | on | Full Hermit harness reference (known: 38/40, 89/100 at seed 7) |
| 5 | **LoRA `BotPsy-0.8B`** | off | off | Standalone LoRA (tests H1 + H2 + H3) |
| 6 | **LoRA `BotPsy-0.8B`** | off | on | Standalone LoRA + deterministic normalizer (tests H1 + H3) |
| 7 | **LoRA `BotPsy-0.8B`** | on | off | Tests whether router still adds value over LoRA |
| 8 | **LoRA `BotPsy-0.8B`** | on | on | Upper bound: LoRA + full Hermit harness |

Optional secondary ablation (1 seed after the main table): LoRA (`off / on`) with `--no-thinking` to measure latency vs accuracy when thinking is disabled.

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
| Seeds | 3 training seeds (`7`, `42`, `123`) or 1 adapter evaluated across 3 sampling seeds (clearly labeled; ideally 3 adapter seeds for H1–H3) | Captures both training and sampling variance |

### 3.5 Compute, VRAM, and Runtime Budget (Molab)

- **VRAM breakdown (`qvac/BotPsy-0.8B`, BF16 LoRA, `r=16`, seq_len ≤ 1536, batch 4, gradient checkpointing on):**
  - Frozen BF16 base weights: **~1.6 GB**
  - Trainable LoRA weights (~15M params, BF16 + FP32 master + AdamW states): **~0.3 GB**
  - Activations + logits + CUDA overhead: **~3.0–4.5 GB**
  - **Total peak VRAM: ~5.0–6.5 GB** (fits easily on any 16 GB T4 / 24 GB L4 free or low-tier GPU, and uses < 7% of Molab's 96 GB RTX PRO 6000).
- **Wall-clock runtime estimate:**
  - **Training (3,000 examples × 3 epochs = ~560 steps):** ~5–8 min per seed on T4/L4; **~1.5–2.5 min per seed** on RTX PRO 6000.
  - **Evaluation (140 cases, `hermit_skills` two-phase thinking):** ~2.5–3.5 min per full 140-case run on RTX PRO 6000 (~5–7 min on T4/L4).
  - **Full 8-condition × 3-seed sweep (24 eval runs + 1–3 training runs):** **~1.2–1.5 hours** total on RTX PRO 6000 (well within Molab's 12-hour session limit), or ~2.5–3 hours on a low-tier L4/T4.

### 3.6 Planned Phase 3 Deliverables (Not Yet Implemented)

Once this plan is approved, Phase 3 will add:
1. `training/data_gen.py` — synthetic bilingual dataset generator + Hermit labeling + strict n-gram overlap guard against `core40.json` and `blind100.json`.
2. `training/train_lora.py` — BF16 PEFT/TRL SFT trainer targeting `Qwen3_5ForConditionalGeneration` text layers.
3. `evals/baseline.py` `--adapter` flag — loads a PEFT LoRA adapter on top of `--model` for apples-to-apples evaluation across the ablation matrix.
4. `notebooks/lora_train.py` — Molab-runnable marimo notebook (passing `marimo check`) for data generation, LoRA training, and ablation evaluation.
5. Unit tests covering data generation, overlap guard rejection, and adapter loading.
