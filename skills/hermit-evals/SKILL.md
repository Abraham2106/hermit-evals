---
name: hermit-evals
description: Run Hermit's core 40 and blind 100 against a local OpenAI-compatible model, then read the comparative report. Use when setting up hermit-evals, pointing it at llama.cpp, Ollama, LM Studio, or vLLM, or interpreting pass rates.
---

# hermit-evals

Score the published core 40 and blind 100 against a model the user already runs. The OpenAI-compatible runner does not download a model. Do not commit `runs/`, `evals/results/` output, or a `.env`. Do not edit `evals/data/core40.json`, `evals/data/blind100.json`, or `evals/data/skills_menu.json` to make a score go up.

## What "done" means

1. `evals/scripts/validate` prints `ok core40=40 blind100=100 unique_ids=140 skills=10 schema=valid`.
2. A run writes one JSONL row per case per repeat. A full run of `--set all --repeats 1` has 140 rows. `--repeats 3` has 420.
3. The same directory contains `report.md` and `report.csv`.
4. A dry run (`--dry-run`) passes every case and never opens a network connection.

## Setup is one command

Git does not run code on clone. After the clone, one script creates the venv, installs the pinned package, validates the bank, runs the tests, and dry-runs the scorer.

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

`setup.ps1` and `setup.sh` are idempotent. If `uv` is on `PATH` they run `uv sync --extra dev`. Otherwise they create `.venv` and `pip install -e ".[dev]"`. Python 3.11 or newer is required.

A dev container or GitHub Codespace runs `bash setup.sh` from `.devcontainer/devcontainer.json` after create. That is the zero-step path. The image is `mcr.microsoft.com/devcontainers/python:3.12`. If `uv` is absent, `setup.sh` uses the venv fallback.

Success looks like the validator line above, pytest with no failures, and:

```text
recorded 140 trials in runs/setup-smoke/<stamp>-mock-all.jsonl
report runs/setup-smoke/report.md
csv runs/setup-smoke/report.csv
setup ok
```

## Point at a model

The runner speaks the OpenAI chat-completions API. It appends `/v1` if the base URL does not already end in `/v1`, then POSTs `/chat/completions`. Tools come from `evals/data/skills_menu.json` (`parameters`, the lean schema). The system message lists shortened menu labels, the fixed clock line, and the `respond` / `ask_user` choices. The first tool call is the decision. Text with no tool call is `ask_user` when it looks like a question, otherwise `respond`.

The key is an environment variable. Prefer `HERMIT_EVALS_API_KEY`. `OPENAI_API_KEY` is the fallback. Leave both unset for llama.cpp and Ollama on localhost. Never commit a key, and never put one in the command line. JSONL is passed through a redactor for those two variable names.

PowerShell:

```powershell
$env:HERMIT_EVALS_API_KEY = "..."   # only if the server requires a key
.\.venv\Scripts\python -m hermit_evals run --set all --model MODEL --base-url http://127.0.0.1:8080/v1 --repeats 1 --seed 0
```

bash:

```bash
export HERMIT_EVALS_API_KEY=...    # only if the server requires a key
.venv/bin/python -m hermit_evals run --set all --model MODEL --base-url http://127.0.0.1:8080/v1 --repeats 1 --seed 0
```

Typical base URLs:

| Server | Base URL | Note |
| --- | --- | --- |
| llama.cpp `llama-server` | `http://127.0.0.1:8080/v1` | Start it with `--jinja` so tool calls work. |
| Ollama | `http://127.0.0.1:11434/v1` | `--model` is the tag Ollama has pulled. |
| LM Studio | `http://127.0.0.1:1234/v1` | The local server must be started in the app. |
| vLLM | `http://127.0.0.1:8000/v1` | `--model` must match the served name. |

`--temperature` defaults to 0. `--seed` defaults to 0. Repeat `i` sends seed `S+i`. `--repeats` defaults to 1. `--max-tokens` defaults to 512.

Read the report:

```bash
.venv/bin/python -m hermit_evals report --runs-dir runs
```

Run a second model into the same `runs/` directory (a different `--model` and, if needed, a different `--base-url`). `report` rebuilds one table. Two or more models produce a comparison section.

Use a separate directory when a run should not mix with an older one: `--runs-dir runs/qwen`.

## How a case is scored

`score_case` follows `packages/eval/src/score.ts` at Hermit `3b88b52bbc66597297e994135f064ce606a80bc7`:

- If the expected choice is `respond` and the model asks the user, the case passes before any argument check.
- Otherwise the choice must match exactly.
- `contains_case_insensitive` checks a string argument. Extra arguments are ignored.
- `exact_canonical_json` uses sorted keys and `JSON.stringify` with no whitespace. These two sets use `contains`, not `exact`.

Deviation, stated in every report: this runner does **not** apply `skill.normalize` (`packages/skills/src/normalize.ts`, which calls `extractWhen`). It scores the arguments the model returned. That is closer to Hermit's `--raw` path than to the default path, which passes the fixed clock and rewrites dates before scoring. A wrong port of `extractWhen` would invent passes. `acceptedAlternatives` prose is not a second parser. The structured `arguments` and `alsoAccepts` are the scorer. The question-mark check ignores a `?` inside quotes. It is not the full classifier in `packages/model/src/port.ts`.

## Rules for reading the number

Quoted from the saved copies in `docs/references/` (SOURCE URL is line 1 of each file). Inferred notes are marked.

- **Grade with code.** "Code-based grading: Fastest and most reliable, extremely scalable" and "Exact match: output == golden answer" from [Define success criteria](https://docs.anthropic.com/en/docs/test-and-evaluate/define-success) and [Develop test cases](https://docs.anthropic.com/en/docs/test-and-evaluate/develop-tests). This bank's grader is code. It is not an LLM judge. Eugene Yan's [LLM-evaluators](https://eugeneyan.com/writing/llm-evaluators/) is about judging with a model and measuring agreement with humans (Cohen's kappa). That method is not used here.
- **Keep a held-out set.** The same Anthropic pages ask for a measurable bar "on a held-out test set". OpenAI's [evaluation best practices](https://platform.openai.com/docs/guides/evaluation-best-practices) shows metrics defined on a held-out set, then "Adopt eval-driven development" and "Continuously evaluate". Hermit's own `docs/evals.md` says: "Never tune on a blind set." The original blind 100 is public now, so Hermit says it counts as development data. In this repo it is still the held-out *report*: change prompts, decoding, or the client while looking at core40. Run blind100 to report. Do not edit a case, the menu, or the scorer because blind100 missed it.
- **Log the raw trial.** Anthropic's [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) (published Jan 9, 2026 on that page): "A transcript (also called a trace or trajectory) is the complete record of a trial, including outputs, tool calls, reasoning, intermediate results, and any other interactions." And: "You won't know if your graders are working well unless you read the transcripts." Each JSONL row stores the prompt, the raw response, the parsed choice, and the pass/fail reason. Hamel Husain's [evals FAQ](https://hamel.dev/blog/posts/evals-faq/): "A trace is the complete record of all actions, messages, tool calls, and data retrievals from a single initial user query through to the final response."
- **Do error analysis before tuning.** Same FAQ: "Error analysis is the most important activity in evals." The report's failure table is grouped by id, language, and family so that pass can be the open-coding step: read the misses, then decide whether the failure is language, a tool argument, or a refusal. Do not add a metric because the average moved.
- **Report a 95% interval from the SEM, and cluster repeats.** Anthropic's [A statistical approach to model evaluations](https://www.anthropic.com/research/statistical-approach-to-model-evals) (Nov 19, 2024): report the standard error of the mean from the central limit theorem. "A 95% confidence interval can be calculated from the SEM by adding and subtracting 1.96 × SEM from the mean score." Recommendation #2: "Many evals violate the above assumption of independently selected questions... a naive application of the Central Limit Theorem to the case of non-independent questions will lead us to underestimate the standard error." Inferred application in this runner: each case is one cluster. Repeats of that case are averaged first, then the SEM is taken across cases. Questions that share a family are still treated as independent, so the all-set interval can be too narrow. The Wilson interval is not used.
- **Separate the harness caveat.** Quoted from Hermit `docs/evals.md` at `3b88b52`: "A 40-task set carries about ±15 points of noise between versions of the harness." That is about harness changes, not the SEM. Inferred, and not the same claim: at a 50% pass rate, the sample SEM on 40 independent cases has a 95% half-width of about 15 points. Similar size, different thing.
- **Temperature 0 and a fixed seed.** Inferred default, not a sentence in the seven guides: decision matching should be repeatable, so the client sends `temperature: 0` and a seed. Repeat `i` uses seed `S+i`. At temperature 0 a server may ignore the seed and return the same tokens every time. The clustered interval then does not get tighter just because `--repeats` is large. Inspect's options include `--temperature` ("between 0 and 2"; the page says lower values such as 0.2 are more deterministic) and `--epochs` ("Number of times to repeat each sample (defaults to 1)"). See [inspect options](https://inspect.aisi.org.uk/options.html). lm-evaluation-harness `--seed` defaults to `0,1234,1234,1234`; see [interface.md](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/interface.md).
- **pass@k is a different metric.** Demystifying evals: "pass@k measures the likelihood that an agent gets at least one correct solution in k attempts." This report's rate is the mean of per-case pass rates, not pass@k. With `--repeats` greater than 1, a case that passed once and failed once counts as 0.5.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `python3: command not found` or `Python 3.11+ is required` | Install Python 3.11+ or [uv](https://docs.astral.sh/uv/), then re-run the setup script. |
| `uv sync` fails and uv is installed | Delete `.venv` and run the script again. It is safe to repeat. |
| `No module named hermit_evals` | Run the setup script from the repo root so the editable install exists. Then use `.venv/bin/python` or `.\.venv\Scripts\python`, not a different interpreter. |
| Validator is not `ok` | The bank files were edited. Restore `evals/data/` and `evals/schema/` from git. Do not "fix" a case to match a model. |
| Dry run fails a case | The scorer and the reference answer disagree. That is a bug in this repo, not a model result. |
| `A live run needs --model and --base-url` | Add both, or pass `--dry-run`. |
| HTTP 401 | Set `HERMIT_EVALS_API_KEY` in the environment. Do not pass it as an argument. |
| Connection refused | The local server is not listening. Confirm the port. llama.cpp is usually 8080, Ollama 11434, LM Studio 1234, vLLM 8000. |
| Every case is `respond` | The server is ignoring tools. llama.cpp needs `--jinja`. Confirm the model name matches what the server loaded. |
| Repeats are identical | Expected at temperature 0. Raise `--repeats` only when you also raise temperature, and say so in the report. The interval clusters by case either way. |
| The comparison table has one model | The second run used a different `--runs-dir`, or the same `--model` string, so the rows merged. |
| A key appears in a JSONL row | It should have been redacted. Delete the file before committing. `runs/` is gitignored. |

## Baseline for Qwen/Qwen3.5-0.8B

`evals/baseline.py` is a separate runner. It downloads the base model (no LoRA), in bf16 on CUDA and float32 on CPU. It builds Hermit's menu-style system prompt from `packages/model/src/prompt.ts` at `3b88b52`, with the skill menu, the case clock, and the conversation, then applies the Qwen chat template with thinking off. Six worked examples in that prompt are also core-40 cases (`es-remind-1`, `es-recall-1`, `es-cal-read-1`, `es-read-1`, `es-reply-1`, `es-chat-1`). Each of the 12 choices gets a probability from the continuation log-likelihood of `{"choice":"<id>"` and a softmax. It then greedy-decodes one JSON action and scores it with the case's expected choice, `exact_canonical_json`, and `contains_case_insensitive`. It does not apply `skill.normalize`.

Qwen3.5 is a hybrid of Gated DeltaNet and full attention (`model_type` `qwen3_5`). The model card says to install transformers from git main. This repo pins PyPI `transformers==5.27.1`, which contains `Qwen3_5ForConditionalGeneration`, and `kernels>=0.19.1,<0.20` because that release depends on it. Without `causal-conv1d` and `fla`, the DeltaNet path uses the PyTorch fallback. Set `HERMIT_USE_KERNELS=1` only when you want `use_kernels=True` (the transformers docs recommend that on NVIDIA GB10). Molab's RTX PRO 6000 is not that path; leave the variable unset.

```bash
python evals/baseline.py --set all --device cuda
```

Output, gitignored except `evals/results/.gitkeep`: `evals/results/<model>.jsonl`, plus `<model>.summary.md` and `<model>.summary.json`. The Molab notebook is `notebooks/qwen35_baseline.py`. It clones this repo, runs the command above, and can upload the results to a private Hugging Face dataset when `HF_TOKEN` and `HERMIT_EVALS_HF_REPO` are set in the environment.

## Sources

Saved under `docs/references/` from the copies fetched with these URLs:

- https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents
- https://docs.anthropic.com/en/docs/test-and-evaluate/define-success
- https://docs.anthropic.com/en/docs/test-and-evaluate/develop-tests
- https://www.anthropic.com/research/statistical-approach-to-model-evals
- https://platform.openai.com/docs/guides/evaluation-best-practices
- https://hamel.dev/blog/posts/evals-faq/
- https://eugeneyan.com/writing/llm-evaluators/

Also used, from public GitHub and project pages (not model APIs):

- https://github.com/openai/evals and https://github.com/openai/evals/blob/main/docs/build-eval.md (registry of evals; this repo does not import that framework)
- https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/interface.md (`--seed`)
- https://inspect.aisi.org.uk/options.html (`--temperature`, `--epochs`) and https://inspect.aisi.org.uk/eval-logs.html (logs on disk)
- https://github.com/DojoCodingLabs/hermit/blob/3b88b52bbc66597297e994135f064ce606a80bc7/docs/evals.md

Nothing in this list was fetched through an OpenAI, Anthropic, or other model API. The seven guides above are the primary references.
