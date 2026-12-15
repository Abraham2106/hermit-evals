# hermit-evals

A reusable test bank of Hermit's first-action decisions, plus a local runner that scores an OpenAI-compatible model you already have. It records the core 40 and the original blind 100, the skill menu the model sees, and the exact way each case is scored. This repository does not download a model and does not commit model outputs.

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

## Source

The only source is [DojoCodingLabs/hermit](https://github.com/DojoCodingLabs/hermit) `main` at `3b88b52bbc66597297e994135f064ce606a80bc7` (2026-12-10, "iOS permission prompts stay out of Android's string resources, so release builds pass lint (#302)").

| This repo | Upstream file |
| --- | --- |
| `data/core40.json`, `core40.md` | `packages/eval/src/first-win-cases.ts` |
| `data/blind100.json`, `blind100.md` | `packages/eval/src/holdout2-cases.ts` |
| family on the core 40 | `packages/eval/src/va-cases.ts` (`FIRST_WIN_FAMILY`) |
| `data/skills_menu.json` | `packages/skills/src/catalog.ts` `firstWinSkills`, shaped by `leanSchema` in `packages/model/src/port.ts` |
| scoring | `packages/eval/src/score.ts` `scoreCase` and `runEval` |

The cases were loaded by running those TypeScript modules, not copied by hand. Counts: core 40 (20 Spanish, 20 English) and blind 100 (50 Spanish, 50 English).

## Format

`data/core40.json` and `data/blind100.json` are arrays of one object per case. `schema/case.schema.json` is the JSON Schema.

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

`core40.md` and `blind100.md` are the same cases in reading order.

`data/skills_menu.json` is the ten first-win skills. `parameters` is the schema the model sees. `codeArguments` is the full schema, including limits `leanSchema` strips. `respond` and `ask_user` are listed under `alsoChoices`. They are not tools.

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

`scripts/validate` uses only the Python standard library. It checks that the core file has 40 cases, the blind file has 100, ids are unique, and every case matches `schema/case.schema.json`.

```sh
scripts/validate
```

`./setup.sh` and `.\setup.ps1` run this, the tests, and a dry run.

## License

The cases, menu text, and scoring rules are from DojoCodingLabs/hermit, Apache License 2.0. Copyright 2026 Dojo Coding (https://dojocoding.io). See `LICENSE` and `NOTICE`.
