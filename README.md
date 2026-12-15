# hermit-evals

Reusable decision-test bank extracted from [Hermit](https://github.com/DojoCodingLabs/hermit) (Apache 2.0). No models are downloaded or run.

**Status:** partial. `data/core40.json` and `data/blind100.json` are the raw case objects dumped from the TypeScript sources (40 and 100). Skill menu, scoring matchers, human-readable writeups, JSON Schema, and the validator are not in this commit yet.

## Sources

Primary (fork, behind upstream): [Abraham2106/hermit](https://github.com/Abraham2106/hermit) `6b37497aff6727a6d0788e44f152335ded2096f7` (`main`, 2026-11-28).

Upstream: [DojoCodingLabs/hermit](https://github.com/DojoCodingLabs/hermit) `3b88b52bbc66597297e994135f064ce606a80bc7` (`main`, 2026-12-10).

`packages/eval/src/first-win-cases.ts`, `holdout2-cases.ts`, `cases.ts`, and `score.ts` are byte-identical on the fork and on upstream. `docs/evals.md` is not: upstream adds a "Bots working together" set and a web-task PDR-026 section, and drops `--experimental-transform-types` from two run commands. Case files in this repo follow the fork, which matches upstream for these two sets.

| File | Set |
| --- | --- |
| `data/core40.json` | Core 40, from `packages/eval/src/first-win-cases.ts` |
| `data/blind100.json` | Original blind held-out 100, from `packages/eval/src/holdout2-cases.ts` |

Each object is the `EvalCase` as declared: `id`, `lang`, `input`, `expect` (`choice`, and `args` or `contains` when present), plus `tags` on the blind set.

## License

Case text and scoring rules are from DojoCodingLabs/hermit, Apache License 2.0. See `LICENSE` and `NOTICE`.
