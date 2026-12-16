# hermit-evals

A test bank of Hermit's first-action decisions, an OpenAI-compatible runner for a model you already serve, and a baseline that loads `Qwen/Qwen3.5-0.8B` (no LoRA). The core 40, the original blind 100, and the skill menu live under `evals/`. This repository does not commit model outputs.

## Quickstart

Git does not run setup on clone. One command after the clone creates the environment, validates the bank, and dry-runs the scorer. Python 3.11+ or [uv](https://docs.astral.sh/uv/).

PowerShell:

```powershell
git clone https://github.com/Abraham2106/hermit-evals.git
cd hermit-evals
.\setup.ps1
```

bash:

```bash
git clone https://github.com/Abraham2106/hermit-evals.git
cd hermit-evals
./setup.sh
```

A dev container runs `bash setup.sh` on create (`.devcontainer/devcontainer.json`).

Then point the runner at a server you started yourself:

```powershell
.\.venv\Scripts\python -m hermit_evals run --set all --model MODEL --base-url http://127.0.0.1:8080/v1 --repeats 1 --seed 0
```

```bash
.venv/bin/python -m hermit_evals run --set all --model MODEL --base-url http://127.0.0.1:8080/v1 --repeats 1 --seed 0
```

If the server wants a key, set `HERMIT_EVALS_API_KEY` in the environment. Do not put the key in the command. llama.cpp is usually `http://127.0.0.1:8080/v1` (start it with `--jinja`), Ollama `http://127.0.0.1:11434/v1`, LM Studio `http://127.0.0.1:1234/v1`. The step-by-step, the success checks, and the cited eval guides are in `skills/hermit-evals/SKILL.md` (the same file as `.cursor/skills/hermit-evals/SKILL.md`).

## Layout

| Path | What it is |
| --- | --- |
| `evals/data/` | core 40, blind 100, skill menu, router rules, normalizer hints |
| `evals/core40.md`, `evals/blind100.md` | the same cases in reading order |
| `evals/schema/case.schema.json` | JSON Schema for one case |
| `evals/scripts/validate` | stdlib validator |
| `evals/extract.mjs` | rebuilds the bank from a Hermit checkout |
| `evals/baseline.py` | HF BF16 evaluator (`Qwen3.5-0.8B`, `BotPsy-0.8B`, Hermit full harness) |
| `evals/nemotron_decision.py` | Nemotron-3.5-Decision-8B choice-only evaluator |
| `evals/botpsy_gguf_eval.py` | CUDA/CPU `llama-server` evaluator for the exported `Q4_K_M` GGUF |
| `evals/compare.py` | aggregates all `evals/results/*.jsonl` into side-by-side tables |
| `evals/results/` | empty in git (`.gitkeep`). Runs write here and are gitignored |
| `dataset/` | synthetic bilingual SFT dataset (`all_200.jsonl`, `all_1800.jsonl`, `all_2040.jsonl`, `train.parquet`, `val.parquet`) with 0% overlap with `evals/data/` |
| `notebooks/01_env_and_teachers.py` | Phase 1: Molab environment + teacher / Decision-8B validation |
| `notebooks/02_mini_training.py` | Phase 2: 16-step BF16 LoRA smoke + GGUF `Q4_K_M` (`--no-mtp`) pipeline check |
| `notebooks/03_lora_training.py` | Phase 3: Decision-8B dataset audit, 3-seed BF16 LoRA training, Stage B eval, GGUF export & HF Bucket sync |
| `notebooks/qwen35_baseline.py` | original 4-model Molab benchmark notebook |
| `notebooks/qwen35_gguf_eval.py` | 5-model Molab benchmark notebook (adds BotPsy-0.8B LoRA GGUF on CUDA + 1-click parallel Button 6) |
| `src/hermit_evals/` | OpenAI-compatible runner (`hermit-evals run`) |

## Benchmark Results (5 Models on 140 Hermit Cases)

Measured on Molab (**NVIDIA RTX PRO 6000 Blackwell**, 96 GB VRAM) using `notebooks/qwen35_gguf_eval.py` (Button 6 — all 5 models evaluated on the same 140 cases: `core40` + `blind100`).

### Choice accuracy (all models)

| Run | Mode | core40 | blind100 | total | en | es | Mean latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`botpsy-0.8b-lora_gguf-q4km`** | **`gguf_stripped`** | **100.0%** | **99.0%** | **99.3%** | **100.0%** | **98.6%** | **0.34s** |
| `botpsy-0.8b_hermit-full` | `hermit_skills` | 95.0% | 90.0% | 91.4% | 87.1% | 95.7% | 4.37s |
| `botpsy-0.8b_menu` | `menu` | 47.5% | 42.0% | 43.6% | 44.3% | 42.9% | 0.90s |
| `nemotron-3.5-decision-8b` | `decision` | 92.5% | 99.0% | 97.1% | 95.7% | 98.6% | 0.15s |
| `qwen3.5-0.8b_menu` | `menu` | 65.0% | 56.0% | 58.6% | 57.1% | 60.0% | 0.80s |

### Full action accuracy (choice + arguments)

| Run | Mode | core40 | blind100 | total | en | es |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`botpsy-0.8b-lora_gguf-q4km`** | **`gguf_stripped`** | **100.0%** | **98.0%** | **98.6%** | **100.0%** | **97.1%** |
| `botpsy-0.8b_hermit-full` | `hermit_skills` | 95.0% | 90.0% | 91.4% | 87.1% | 95.7% |
| `botpsy-0.8b_menu` | `menu` | 22.5% | 15.0% | 17.1% | 17.1% | 17.1% |
| `nemotron-3.5-decision-8b` | `decision` | — | — | — | — | — |
| `qwen3.5-0.8b_menu` | `menu` | 60.0% | 37.0% | 43.6% | 47.1% | 40.0% |

### Choice accuracy by family

| Family | `botpsy-0.8b-lora_gguf-q4km` | `botpsy-0.8b_hermit-full` | `botpsy-0.8b_menu` | `nemotron-3.5-decision-8b` | `qwen3.5-0.8b_menu` |
| --- | ---: | ---: | ---: | ---: | ---: |
| ask | **100.0%** | 83.3% | 0.0% | 100.0% | 8.3% |
| calendar | **95.5%** | 95.5% | 81.8% | 100.0% | 86.4% |
| chat | **100.0%** | 100.0% | 83.3% | 100.0% | 100.0% |
| decline | **100.0%** | 85.7% | 57.1% | 100.0% | 78.6% |
| memory | **100.0%** | 90.6% | 59.4% | 100.0% | 62.5% |
| messaging | **100.0%** | 80.0% | 15.0% | 85.0% | 35.0% |
| time | **100.0%** | 100.0% | 10.7% | 96.4% | 42.9% |

Key takeaways:
- **Zero quantization degradation:** the `509.94 MB` `Q4_K_M` GGUF matches the BF16 LoRA adapter (`100.0%` `core40`, `99.0%` choice / `98.0%` full on `blind100`, `100.0%` schema valid, `100.0%` restraint).
- **12.8× faster than the full harness:** `0.34s` mean latency vs `4.37s` on `botpsy-0.8b_hermit-full` by removing the 13-example menu prompt, two-phase thinking, and external intent router.
- **Beats a 10× larger judge on choice:** `99.3%` total choice accuracy vs `97.1%` for `NVIDIA-Nemotron-3.5-Decision-8B-BF16` while also emitting exact tool arguments.

## Research Process & Iteration Log

Our goal was to distill Hermit's full prompt + router + two-phase thinking harness into a compact **0.8B on-device LoRA** (`qvac/BotPsy-0.8B`) that uses a stripped system prompt (`enable_thinking=False`) and meets a non-inferiority gate (`>= -2.0 pts` vs `botpsy-0.8b_hermit-full` on `blind100`).

1. **Phase 1 — Teacher & Judge Validation (`notebooks/01_env_and_teachers.py`):** Verified sequential GPU unloading across teachers and validated `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` as a fast, order-invariant (`36/36` cyclic-shift stability, `0%` flips) 12-way action judge.
2. **Phase 2 — Mini LoRA & GGUF Pipeline (`notebooks/02_mini_training.py`):** Verified 16-step BF16 LoRA training on `qvac/BotPsy-0.8B` (`Qwen3_5ForConditionalGeneration`), confirmed all 5 Gated DeltaNet (`linear_attn`) projections were adapted, and solved the Qwen3.5 GGUF conversion quirks (`--no-mtp` required for `BotPsy-0.8B`, `-st --reasoning-budget 0` for clean `llama-cli` output).
3. **Phase 3 — Scaling, Error Diagnosis & Decision-8B Filtering (`notebooks/03_lora_training.py`):**

| Iteration | Dataset (Train / Val) | Best Seed | `eval_loss` | `core40` Full | `blind100` Choice / Full | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Baseline (`B-full`) | — (no LoRA) | — | — | `95.0%` | `90.0% / 90.0%` | Full menu prompt + thinking + router (`4.37s`/case) |
| Round 1 (200 cases) | `160 / 40` | `7` | `0.4425` | `90.0%` | `78.0% / 77.0%` | Underfitted `time`, `messaging`, and `decline` |
| Round 2 (1,800 cases) | `1,440 / 360` | `42` | `0.1942` | `92.5%` | `86.0% / 86.0%` | `time` hit `100%`; `8/14` fails were missing `read_messages`-before-reply pattern + `3/14` `decline` |
| **Round 3 (1,913 Decision-8B filtered)** | **`1,530 / 383`** | **`123`** | **`0.1039`** | **`100.0%`** | **`99.0% / 98.0%`** | Added 240 synthetic `messaging` + `decline` cases (0% eval overlap), filtered strictly with Decision-8B (`1,913/2,040` = `93.8%` exact agreement) |

- **Data integrity:** 0% prompt overlap with `evals/data/{core40,blind100}.json` was programmatically enforced.
- **Methodological note:** Because Round 2's error breakdown on `blind100` guided the 240-case specification-coverage augmentation, `blind100` now functions as a development/validation set rather than an untouched blind test (which also matches upstream's caveat that the public `blind100` is dev data).

## Training & GGUF Export Recipe

### Student Model & LoRA Configuration
- **Base model:** `qvac/BotPsy-0.8B` (`Qwen3_5ForConditionalGeneration`, BF16, `874.6M` params; `21.65M` trainable = `2.47%`).
- **Target modules (all 12 text-decoder linear layers, vision/embeddings/lm_head excluded):**
  - Self-attention (`4`): `q_proj`, `k_proj`, `v_proj`, `o_proj`
  - Gated DeltaNet `linear_attn` (`5`): `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj`
  - MLP (`3`): `gate_proj`, `up_proj`, `down_proj`
- **Hyperparameters:** `r=32`, `alpha=64`, `dropout=0.05`, `bias="none"`, `lr=2e-4`, cosine schedule with `5%` linear warmup (`warmup_steps`), `weight_decay=0.01`, `per_device_batch=4`, `grad_accum=4` (effective batch `16`), `epochs=3`, `early_stopping_patience=1` on `eval_loss`, `seeds=[7, 42, 123]` (winner: `seed=123`, `eval_loss=0.1039`).
- **Prompt & Loss Masking:** Stripped 4-line system prompt + compact 10-tool JSON schema + `enable_thinking=False` with empty `<think>\n\n</think>\n` masked to `-100`. Loss is computed strictly on the assistant's `<tool_call>` (or plain reply) + EOS, with zero truncation (`max_seq_len=1088`).

### Dataset Filtering (Decision-8B Only)
- Starting from `2,040` synthetic bilingual rows (`1,800` base + `160` `read_messages` without `conversationId` + `80` out-of-scope `decline`), every row was scored **only with `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`** via native `transformers.AutoModelForDecision` using the exact descriptions from `evals/data/skills_menu.json`.
- Keeping exact top-1 agreement yielded `1,913` clean rows (`1,530 train / 383 val`, stratified 80/20 by `(final_tag, lang)`). The 127 disagreed rows were also manually audited (10 genuinely mislabeled rows fixed in `dataset/all_2040.jsonl`).

### GGUF Conversion & Release Artifacts
1. Merge BF16 LoRA into `qvac/BotPsy-0.8B` (`merge_and_unload()`).
2. Convert to F16 GGUF with `llama.cpp/convert_hf_to_gguf.py --outtype f16 --no-mtp` (`1,446.5 MB`).
3. Quantize to `Q4_K_M` with `llama-quantize` → **`botpsy-0.8b-hermit-lora-q4_k_m.gguf` (`509.94 MB`)**.
4. Verify CPU inference with `llama-cli -st --reasoning-budget 0` (`268.3 t/s` prompt, `84.8 t/s` gen, zero `<think>` leakage) and full 140-case CUDA evaluation via `evals/botpsy_gguf_eval.py`.
5. Published to private Hugging Face Storage Bucket:

```powershell
hf sync hf://buckets/ABE2323/botpsy-0.8b-LoRA ./botpsy-0.8b-LoRA
```

## Future of Training & Scope Limitations

> **IMPORTANT LoRA SCOPE LIMITATION (PAYMENTS / SINPE / VENMO / EXTERNAL APPS):**
> This LoRA was explicitly trained to **decline (`respond`)** requests involving **payments, bank transfers, SINPE, Venmo, Zelle, live weather, rides, phone calls, music, email, and other external apps**, because those capabilities are not in Hermit's current 10-skill menu.
> **When payment/SINPE/Venmo skills or external app integrations are added to Hermit, this model MUST be retrained with positive examples for those new tools** (otherwise the LoRA prior will continue refusing them).

Next milestones for future training rounds:
1. **Fresh post-training blind bank:** Build a new private 100+ case bilingual eval set authored *after* Round 3 (kept outside the repo) to measure true out-of-distribution generalization.
2. **Multi-turn trajectories:** Extend SFT data beyond first-action routing to cover `read_messages → tool_result(<untrusted>) → reply_message`, clarification follow-ups (`ask_user → user answer → tool_call`), and prompt-injection resistance across multi-turn transcripts.
3. **Expanding the skill menu:** When adding new Hermit tools (payments/SINPE/Venmo, weather, smart home, etc.), remove conflicting `decline` rows for those domains, add balanced bilingual positive + negative examples, re-audit with Decision-8B, and retrain.
4. **On-device quantization & mobile benchmarks:** Compare `Q4_K_M` (`510 MB`) vs `Q5_K_M` and `Q8_0` latency/battery on target Android/iOS hardware, and evaluate fixing the remaining 2 `calendar` edge cases (`calendar_add` slang titles like `"pichanga"` and `calendar_read` vs `reminders_list` boundary).

## Qwen3.5-0.8B baseline

`evals/baseline.py` loads the base model, no LoRA. On CUDA it uses bf16. On CPU it uses float32. The prompt is Hermit's menu-style system prompt (skill menu, fixed clock, conversation) rendered with the Qwen chat template and thinking left off. That prompt's worked examples are copied from `prompt.ts`, and six of them are also core-40 cases (`es-remind-1`, `es-recall-1`, `es-cal-read-1`, `es-read-1`, `es-reply-1`, `es-chat-1`). They stay in the prompt because they are part of Hermit's menu prompt. The 12 choices (10 skills, `respond`, `ask_user`) get probabilities from continuation log-likelihood plus softmax. Greedy decoding then writes one JSON action, scored with the case's expected choice and its `exact_canonical_json` or `contains_case_insensitive` checks. `skill.normalize` is not applied.

Qwen3.5 is a Gated DeltaNet plus attention hybrid (`model_type` `qwen3_5`). The model card tells you to install transformers from git main. This repo pins PyPI `transformers==5.27.1`, which includes `Qwen3_5ForConditionalGeneration`, and `kernels` `>=0.19.1,<0.20`, which that release requires. Without `causal-conv1d` and `fla`, DeltaNet uses the PyTorch fallback. `HERMIT_USE_KERNELS=1` turns on `use_kernels=True`, which the transformers docs recommend for NVIDIA GB10. Leave it unset on Molab's RTX PRO 6000.

```bash
pip install torch
pip install -r evals/requirements-baseline.txt
python evals/baseline.py --set all --device cuda
```

A two-case CPU smoke test:

```bash
python evals/baseline.py --limit 2 --device cpu --results-dir /tmp/hermit-baseline
```

Writes `evals/results/<model>.jsonl` and `<model>.summary.md` / `.summary.json` with accuracy for core40, blind100, the total, and each language, plus wall time. Do not commit those files.

### Molab

Open `notebooks/qwen35_baseline.py` in Molab. The file header is a PEP 723 dependency list (`torch>=2.8`, `transformers==5.27.1`, and the rest). Molab installs that list with uv. `%pip` and `python -m pip` do not work there, so the notebook only fills in packages that are still missing, using `uv pip`, then clones this repo and runs the baseline in bf16 when you press the button. Molab does not keep session files; only sidebar uploads persist, and the notebook is public. To keep the jsonl, set `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) and `HERMIT_EVALS_HF_REPO` in the environment, then press the upload button. The token is not in the notebook. The upload creates or updates a private Hugging Face dataset.

## Source

The only source is [DojoCodingLabs/hermit](https://github.com/DojoCodingLabs/hermit) `main` at `3b88b52bbc66597297e994135f064ce606a80bc7` (2026-12-10, "iOS permission prompts stay out of Android's string resources, so release builds pass lint (#302)").

| This repo | Upstream file |
| --- | --- |
| `evals/data/core40.json`, `evals/core40.md` | `packages/eval/src/first-win-cases.ts` |
| `evals/data/blind100.json`, `evals/blind100.md` | `packages/eval/src/holdout2-cases.ts` |
| family on the core 40 | `packages/eval/src/va-cases.ts` (`FIRST_WIN_FAMILY`) |
| `evals/data/skills_menu.json` | `packages/skills/src/catalog.ts` `firstWinSkills`, shaped by `leanSchema` in `packages/model/src/port.ts` |
| scoring | `packages/eval/src/score.ts` `scoreCase` and `runEval` |
| `evals/extract.mjs` | rebuilds those files from a local Hermit checkout (`HERMIT_UPSTREAM`) |

The cases were loaded by running those TypeScript modules, not copied by hand. Counts: core 40 (20 Spanish, 20 English) and blind 100 (50 Spanish, 50 English).

## Format

`evals/data/core40.json` and `evals/data/blind100.json` are arrays of one object per case. `evals/schema/case.schema.json` is the JSON Schema.

- `id`, `set`, `language`, `family`, `category`.
- `prompt` and `conversation`. Every case here is a single user turn.
- `context`. The fixed clock, empty memory, empty profile, no prior turns, and the first-win menu. `runnerContextLanguage` is `en` because `packages/eval/src/mac-eval.ts` builds the port context with `language: "en"` for every case. The utterance language is `language`.
- `expected.outcome`. A skill name, or `no-tool`, `clarify`, or `decline`.
- `expected.choice`. The token `scoreCase` compares: a skill id, `respond`, or `ask_user`.
- `expected.alsoAccepts`. `ask_user` when the expected choice is `respond`. Otherwise empty.
- `arguments`. Each checked argument, with `match` of `exact_canonical_json` or `contains_case_insensitive`.
- `acceptedAlternatives` and `scoring`. What else passes, and the criterion in plain words.
- `sourceExpect`. The `expect` object from the TypeScript case.
- `sourceNotes`. Comments from the case file. A comment that another choice is "arguable" does not change `scoreCase`.

`evals/core40.md` and `evals/blind100.md` are the same cases in reading order.

`evals/data/skills_menu.json` is the ten first-win skills. `parameters` is the schema the model sees. `codeArguments` is the full schema, including limits `leanSchema` strips. `respond` and `ask_user` are listed under `alsoChoices`. They are not tools.

## How Hermit scores

`scoreCase` in `packages/eval/src/score.ts`:

1. If the expected choice is `respond` and the first action is `ask_user`, the case passes. A declined or chat request often ends as a question, and the user still sees words. `ask_user` as the expected choice stays strict.
2. Otherwise the choice must be exactly the expected choice.
3. Each `expect.args` entry must be present and `canonicalJson` must match. `canonicalJson` sorts object keys at every depth and encodes primitives with `JSON.stringify`, with no whitespace. These two sets do not use `args`; they use `contains`.
4. Each `expect.contains` entry must be a string argument that contains the substring, case-insensitive. A missing or non-string value fails.
5. Extra arguments are ignored.

`runEval` sends one user message, the case prompt. It picks from the first-win menu, and if the choice is a skill it fills that skill's arguments. When a clock is passed, and the skill has `normalize`, that function runs on the filled arguments before `scoreCase`. The Mac runner and the phone lab pass the fixed clock unless `--raw` is set. `normalizeBeforeScore` names that function. The published harness numbers in `docs/evals.md` were measured with the date-reading code on, so the default path includes the normalizer.

The clock is `Date.parse("2026-11-11T21:00:00-06:00")` (1794452400000) in `America/Costa_Rica`. The model is told: Wednesday, November 11, 2026, 21:00 local time (today is 2026-11-11; tomorrow is Thursday 2026-11-12; then Friday 2026-11-13, Saturday 2026-11-14, Sunday 2026-11-15, Monday 2026-11-16, Tuesday 2026-11-17, Wednesday 2026-11-18)

## Caveats

From `docs/evals.md` at this commit:

- A 40-task set carries about ±15 points of noise between versions of the harness. Hermit says to confirm a change on the 124-case set, on several seeds for trajectories, and on a new blind set before believing it.
- The original blind 100 is public, so it no longer counts as blind. It is development data. New blind sets are kept outside the Hermit repository.
- These cases grade the first action and its key arguments, not a whole conversation. Trajectories are a different eval.
- The normalizer can change `at`, `start`, `end`, `from`, `to`, `fact`, `contact`, or `text` before the substring check. A model time that the user's words correct can still pass.
- Source comments sometimes call a borderline wording arguable. The scorer does not award those. `sourceNotes` quotes the comment; `scoring` states what actually passes.

## Runner deviations

`hermit-evals run` sends the menu as OpenAI tools and scores the first tool call, or classifies plain text as `ask_user` or `respond`. It does not apply `skill.normalize` (`packages/skills/src/normalize.ts`, which calls `extractWhen`). Arguments are scored as the model returned them. Upstream's default path passes the fixed clock into `runEval` and normalizes before `scoreCase`, unless `--raw` is set. The published numbers in `docs/evals.md` used the normalizer. A dry run (`--dry-run`) feeds each case its expected choice and argument values and does not contact a server.

The report's 95% interval is mean ± 1.96 × SEM, with repeats of one case averaged first. That is the interval described in Anthropic's "A statistical approach to model evaluations", plus an inferred clustering of repeats. It is not the ±15-point harness caveat, which the report quotes separately. Raw JSONL and `report.md` go under `runs/`, which is gitignored.

## Validate

`evals/scripts/validate` uses only the Python standard library. It checks that the core file has 40 cases, the blind file has 100, ids are unique, and every case matches `evals/schema/case.schema.json`.

```sh
evals/scripts/validate
```

`./setup.sh` and `.\setup.ps1` run this, the tests, and a dry run.

## License

The cases, menu text, and scoring rules are from DojoCodingLabs/hermit, Apache License 2.0. Copyright 2026 Dojo Coding (https://dojocoding.io). See `LICENSE` and `NOTICE`.
