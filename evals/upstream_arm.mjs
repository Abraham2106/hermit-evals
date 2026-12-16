// Node 24.9+: load the actual TypeScript evaluator from a verified Hermit checkout.
// No action is dispatched. Both ports stop at the first pick/fill, just like mac-eval.ts.
import assert from "node:assert/strict";
import { readFileSync, appendFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [checkout, arm, endpoint, output] = process.argv.slice(2);
const load = (path) => import(pathToFileURL(resolve(checkout, "packages", path)).href);
const { createModelPort, profileById } = await load("model/src/index.ts");
const { describeNowForModel } = await load("core/src/index.ts");
const { firstWinSkills } = await load("skills/src/index.ts");
const { runEval, scoreCase } = await load("eval/src/score.ts");
const { llamaServerEngine } = await load("eval/src/llama-engine.ts");
const { FIRST_WIN_CASES } = await load("eval/src/first-win-cases.ts");
const { HOLDOUT2_CASES } = await load("eval/src/holdout2-cases.ts");
const spec = JSON.parse(readFileSync(0, "utf8"));
const profile = profileById("botpsy-q4-native-think256");
assert.equal(profile.file.sha256, spec.base_sha256);
const clock = { now: Date.parse("2026-11-11T21:00:00-06:00"), timeZone: "America/Costa_Rica" };
const now = describeNowForModel(clock.now, clock.timeZone);
const cases = [...FIRST_WIN_CASES, ...HOLDOUT2_CASES];
assert.equal(cases.length, 140);
assert.equal(spec.bank.length, 140);
assert.equal(new Set(cases.map(c => c.id)).size, 140);
cases.forEach((c, i) => {
  const local = spec.bank[i];
  assert.deepEqual([c.id, c.input, c.expect, c.lang, now, i < 40 ? "core40" : "blind100"],
    [local.id, local.prompt, local.sourceExpect, local.language, local.context.clock.promptLine, local.set]);
});
const tools = spec.tools.map(t => t.function);
const names = tools.map(t => t.name);
assert.deepEqual([...names].sort(), firstWinSkills.map(s => s.id).sort());
if (arm === "check") {
  console.log(JSON.stringify({ profile: profile.id, sampling: profile.sampling, clock, count: cases.length }));
  process.exit(0);
}
assert.ok(["official", "lora"].includes(arm));
const traces = [];
const engine = llamaServerEngine(endpoint, traces);

// One inference per case. fill() only returns the call captured by pick().
// Plain answers use baseline.py's simplified question classifier, not the router.
function specialist() {
  let args;
  return {
    async pick({ messages }) {
      const res = await engine.complete({
        messages: [{ role: "system", content: spec.system + "\nNow: " + now + "." }, ...messages],
        tools, toolChoice: "auto", thinking: { enabled: false },
        sampling: profile.sampling, maxTokens: 512,
      });
      const call = res.toolCalls[0];
      if (call) {
        args = call.arguments;
        if (res.toolCalls.length !== 1 || !names.includes(call.name) ||
            !args || typeof args !== "object" || Array.isArray(args)) return { choice: "invalid" };
        return { choice: call.name };
      }
      const text = res.text.trim();
      if (!text || text.includes("<tool_call>")) return { choice: "invalid" };
      const unquoted = text.replace(/"[^"]*"|“[^”]*”|«[^»]*»|'[^']*'/g, "");
      const question = /[?？¿]/.test(unquoted) || /^(?:i need (?:to know|more)|could you|necesito|podr[ií]as|puedes)\b/i.test(text);
      return { choice: question ? "ask_user" : "respond", text };
    },
    async fill() { return { args, rawText: JSON.stringify(args) }; },
  };
}

const port = arm === "official"
  ? createModelPort(engine, profile, firstWinSkills, () => ({ language: "en", now, profile: [], clock }))
  : specialist();
// Preserve args before runEval applies each skill's own normalizer. The scorer
// below runs *after* the upstream case timer; it never makes a second model call.
let beforeNormalize;
const observed = {
  pick: (req) => port.pick(req),
  async fill(req) {
    const filled = await port.fill(req);
    beforeNormalize = structuredClone(filled.args);
    return filled;
  },
};
for (const [i, c] of cases.entries()) {
  beforeNormalize = undefined;
  traces.length = 0;
  const { results: [result] } = await runEval([c], observed, clock);
  if (arm === "lora") assert.equal(traces.length, 1);
  const raw = { choice: result.got.choice, args: beforeNormalize };
  const local = spec.bank[i];
  const row = {
    run_name: arm, mode: arm === "official" ? profile.id : "stripped-native",
    model: spec.model, engine: "llama.cpp CUDA", quant: "Q4_K_M", normalized: true,
    sampling: JSON.stringify(profile.sampling), id: c.id, set: local.set, family: local.family,
    language: c.lang, choice_correct: scoreCase({ ...c, expect: { choice: c.expect.choice } }, result.got).pass,
    correct: result.pass, raw_correct: scoreCase(c, raw).pass, predicted_choice: result.got.choice,
    raw_parsed_args: beforeNormalize ?? null, parsed_args: result.got.args ?? null,
    reason: result.reason ?? null, latency_s: result.ms / 1000, calls: traces.length, traces,
  };
  appendFileSync(output, JSON.stringify(row) + "\n");
  if ((i + 1) % 20 === 0) console.log(arm, i + 1, "/", cases.length);
}
