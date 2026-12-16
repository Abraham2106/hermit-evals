# Official desktop A/B · first actions only

[Open the Marimo notebook](../notebooks/04_official_ab.py). **This is a new protocol, not the source of the historical README numbers.** One arm runs the actual upstream TypeScript model port (router, native tool choice, possible fallback). The other uses the exported merged LoRA and the compact system prompt and ten tools from `gguf_bench.py`, with no routing or thinking. Both use the same upstream chat engine and evaluator. Neither executes tools or measures an Android app.

## Prepare (Linux, Python 3.11+, Node 24.9–24.x, npm, Git)

Run commands from a **Git checkout of this branch**. In MoLab keep the checkout and the sibling `hermit` directory accessible to the notebook kernel. If importing the notebook alone, also clone the matching revision of hermit-evals and enter its path in the UI. Do not put keys or access tokens into cells. Use a new, absent sibling directory for the upstream clone.

```bash
git clone --no-checkout https://github.com/DojoCodingLabs/hermit.git ../hermit
git -C ../hermit checkout --detach 3b88b52bbc66597297e994135f064ce606a80bc7
(cd ../hermit && npx --yes pnpm@10.15.1 --filter @hermit/eval... install --prod --frozen-lockfile --ignore-scripts)
python evals/official_ab.py --dry-run --upstream ../hermit
```

This CPU check verifies the checkout, profile, dependencies, ordered IDs, prompts, languages, expected actions and arguments, and fixed clock against upstream. No models or inference needed. Optional complete integration test (mocked HTTP responses, **not benchmark results**):

```bash
./setup.sh
HERMIT_UPSTREAM="$(realpath ../hermit)" .venv/bin/python -m pytest tests/test_official_ab.py
```

## Supply artifacts explicitly

Use a dedicated CUDA session. The runner respects the first CUDA-visible device (default 0) and rejects an unconfirmed full offload. Reserve it yourself; a sequential launcher cannot prevent unrelated processes from using it.

- Use a trusted **CUDA llama-server binary** and its matching shared libraries, with Jinja, chat tools, thinking budgets and Flash Attention support. Keep the release or build commit plus binary and libraries for repeats. The run records the server version, SHA-256 and flags, not all dynamic library hashes. No automatic latest-release downloads.
- Download the [official pinned IMAT GGUF](https://huggingface.co/qvac/BotPsy-0.8B-GGUFs/resolve/17bb36aa29c58fcde8e321aaaad3f2f7372aa655/botpsy-0.8b-q4_k_m-imat.gguf). Its expected SHA-256 is hardcoded from [Hermit's profile](https://github.com/DojoCodingLabs/hermit/blob/3b88b52bbc66597297e994135f064ce606a80bc7/packages/model/src/profile.ts). This is **not** an on-the-fly reconversion.
- Use your **merged** LoRA Q4_K_M GGUF, not an adapter file. [Published candidate](https://huggingface.co/buckets/ABE2323/botpsy-0.8b-LoRA/resolve/botpsy-0.8b-hermit-lora-q4_k_m.gguf). Pin its expected SHA-256 from your trusted export. If the only surviving copy is a new download, record `sha256sum /path/to/lora.gguf` as a new experimental baseline, not proof of the original release's identity. Both GGUF metadata types and matching architectures are checked.
- Install `gguf==0.19.0` into the running Python environment (MoLab Packages panel). Locally, with uv: `uvx marimo@latest edit --sandbox notebooks/04_official_ab.py`. The UI accepts absolute paths. Check the CPU and file/device preflights before clicking **Run both**. Opening the notebook does not start inference. The command-line equivalent is:

```bash
# Set these to real absolute paths and the expected hash.
export LLAMA_SERVER=/path/to/llama-server
export HERMIT_BASE_GGUF=/path/to/official.gguf
export HERMIT_LORA_GGUF=/path/to/merged-lora.gguf
export HERMIT_LORA_SHA256=your_expected_sha256
args=(--upstream ../hermit --server "$LLAMA_SERVER" --official "$HERMIT_BASE_GGUF"
      --lora "$HERMIT_LORA_GGUF" --lora-sha256 "$HERMIT_LORA_SHA256")
uv run --no-project --with gguf==0.19.0 python evals/official_ab.py --preflight "${args[@]}"
# Explicit, billable if your host charges for compute:
uv run --no-project --with gguf==0.19.0 python evals/official_ab.py --run "${args[@]}"
```

## What is measured

- Official then LoRA. Each gets a fresh server, 8192 context, one slot, f16 KV, `-ngl 99 -fa on`, native prefix cache and five neutral one-token warmups. Each server is stopped and reaped before proceeding. The pinned profile supplies T=0.3, top-p=0.95, top-k=20, presence penalty=1.5; seed 7. Official requests retain their native budgets (thinking up to 256) and fallback behavior. The specialist gets one non-thinking native-tools request per case, up to 512 tokens. Its fill only returns cached arguments; plain answers use a simplified question heuristic, malformed tool calls fail. The server renders each file's own embedded chat template. These artifacts may use different quantization recipes and templates despite the same Q4_K_M label.
- [runEval](https://github.com/DojoCodingLabs/hermit/blob/3b88b52bbc66597297e994135f064ce606a80bc7/packages/eval/src/score.ts) times pick through fill, argument capture, skill normalization and scoring, including local HTTP. Startup and warmup are separate. Durations use its millisecond timer. No TTFT, generated-token throughput, pure GPU time or power estimates are inferred. Percentiles use linear interpolation. One pass per arm in a fixed order is descriptive, not a significance test.
- Both arms use upstream `scoreCase` twice per case: after pick/fill before skill normalization (`raw_correct`, **not raw model text**) and after normalization (`correct`). Extra arguments may be ignored and substring matches count. This is neither strict schema validation nor end-to-end completion. Traces include upstream engine exchanges, not full wire payloads. Compare matched IDs, passes, regressions and rescues. No target-derived normalization hints are passed to either model.
- **Download the ZIP before shutdown.** It contains the allowlisted manifest, two JSONLs, summary JSON and comparison Markdown, not weights, logs or environment secrets. Treat it as private: traces can contain text and reasoning. Failures leave a unique incomplete directory and logs but no completed ZIP. To recompute aggregates from recorded verdicts, extract the ZIP into a fresh directory then run `python evals/official_ab.py --replay /path/to/extracted`. This is not a new model evaluation.

## Completion checks

Both arms record each server `finish_reason` alongside Hermit's mapped `stop`. These can differ at the exact token cap. The official arm keeps upstream behavior, including any retry and any pass on a cut response. The one-shot specialist follows [llama.cpp b13378's non-streaming chat protocol](https://github.com/ggml-org/llama.cpp/blob/db1abdd89d154a3cdd3261c233529c86267b123e/tools/server/server-task.cpp#L416-L432): `stop` for text or `tool_calls` for a completed call. A length limit, missing, unknown or inconsistent reason scores **invalid** even with parseable arguments; it stays in the 140 cases without retry. Nonempty `reasoning_content` or a leading reasoning block on LoRA aborts the run rather than certifying a non-thinking comparison. An empty BotPsy thinking prefix is allowed. This verifies observable output, not hidden computation.

Each arm's `total.finish_reasons` counts **requests**. The following **case counts** in `summary.json` are a sensitivity check, not a new native score:

- `any_cut_cases` counts a `length` on any request; `final_cut_cases` counts it only on the last request.
- `native_pass_with_final_cut` counts passing cases with a final cut. `pass_without_final_cut` subtracts only those from `full_ok`, keeping successful retries and the original denominator. The cut metrics are null if any raw reason is missing or outside the protocol.
