# hermit-evals

A reusable test bank of Hermit's first-action decisions. It records the core 40 and the original blind 100, the skill menu the model sees, and the exact way each case is scored. No model is compared, downloaded, or run.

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

## Validate

`scripts/validate` uses only the Python standard library. It checks that the core file has 40 cases, the blind file has 100, ids are unique, and every case matches `schema/case.schema.json`.

```sh
scripts/validate
```

## License

The cases, menu text, and scoring rules are from DojoCodingLabs/hermit, Apache License 2.0. Copyright 2026 Dojo Coding (https://dojocoding.io). See `LICENSE` and `NOTICE`.
