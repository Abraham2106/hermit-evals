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
| `evals/data/` | core 40, blind 100, skill menu |
| `evals/core40.md`, `evals/blind100.md` | the same cases in reading order |
| `evals/schema/case.schema.json` | JSON Schema for one case |
| `evals/scripts/validate` | stdlib validator |
| `evals/extract.mjs` | rebuilds the bank from a Hermit checkout |
| `evals/baseline.py` | Qwen3.5-0.8B baseline |
| `evals/results/` | empty in git (`.gitkeep`). Runs write here and are gitignored |
| `notebooks/qwen35_baseline.py` | marimo notebook for Molab |
| `src/hermit_evals/` | OpenAI-compatible runner (`hermit-evals run`) |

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
