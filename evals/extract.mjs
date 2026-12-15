// Rebuild evals/data, evals/schema, and the two markdown files from a Hermit checkout.
// Does not rewrite the repository README, LICENSE, or NOTICE.
//
//   HERMIT_UPSTREAM=/path/to/hermit node --experimental-strip-types evals/extract.mjs
//
// The checkout must be DojoCodingLabs/hermit at 3b88b52bbc66597297e994135f064ce606a80bc7.
import { writeFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const ROOT = dirname(fileURLToPath(import.meta.url));
const UPSTREAM = process.env.HERMIT_UPSTREAM;
if (!UPSTREAM) {
  console.error("Set HERMIT_UPSTREAM to a checkout of DojoCodingLabs/hermit at 3b88b52bbc66597297e994135f064ce606a80bc7");
  process.exit(1);
}
const load = (rel) => import(pathToFileURL(join(UPSTREAM, rel)).href);
const { describeNowForModel } = await load("packages/core/src/time.ts");
const { FIRST_WIN_CASES } = await load("packages/eval/src/first-win-cases.ts");
const { HOLDOUT2_CASES } = await load("packages/eval/src/holdout2-cases.ts");
const { VA_CASES } = await load("packages/eval/src/va-cases.ts");
const { firstWinSkills } = await load("packages/skills/src/catalog.ts");
const COMMIT = "3b88b52bbc66597297e994135f064ce606a80bc7";
const NOW_ISO = "2026-11-11T21:00:00-06:00";
const TIME_ZONE = "America/Costa_Rica";
const epochMs = Date.parse(NOW_ISO);
const promptLine = describeNowForModel(epochMs, TIME_ZONE);

const REWRITTEN = {
  normalizeRemind: ["at"],
  normalizeCalendarAdd: ["start", "end"],
  normalizeCalendarRead: ["from", "to"],
  normalizeReply: ["text"],
  normalizeRemember: ["fact"],
  normalizeReadMessages: ["contact"],
  normalizeReminderCancel: ["which"],
};

const NORMALIZE_EFFECT = {
  normalizeRemind: "May replace at with a local time read from the user's words (extractWhen) before scoring.",
  normalizeCalendarAdd: "May replace start and end with the date and times read from the user's words before scoring.",
  normalizeCalendarRead: "When the words name a day, may replace from and to with that whole local day (00:00 through 23:59:59) before scoring.",
  normalizeReply: "May replace text with the message cut out of the user's instruction before scoring.",
  normalizeRemember: "May replace fact with the user's own wording, or strip a leading \"remember that\" / \"anota que\" instruction, before scoring.",
  normalizeReadMessages: "May fill an empty contact from the user's words, or drop a contact the user did not name, before scoring.",
  normalizeReminderCancel: "When the words name a time, may replace which with the user's whole message before scoring.",
};

function leanSchema(schema) {
  const out = {};
  if (schema.type !== undefined) out.type = schema.type;
  if (schema.description !== undefined) out.description = schema.description;
  if (schema.enum !== undefined) out.enum = schema.enum;
  if (schema.properties) {
    out.properties = Object.fromEntries(Object.entries(schema.properties).map(([k, v]) => [k, leanSchema(v)]));
  }
  if (Array.isArray(schema.required) && schema.required.length) out.required = schema.required;
  if (schema.items) out.items = leanSchema(schema.items);
  return out;
}

function menuLabel(menuLine) {
  return menuLine.split(/ \(|\. /)[0];
}

const skillById = new Map(firstWinSkills.map((s) => [s.id, s]));

function coreCategory(id) {
  return id.replace(/^(es|en)-/, "").replace(/-\d+$/, "");
}

function familyOfCore(id) {
  const tagged = VA_CASES.find((c) => c.id === id);
  if (!tagged?.tags?.[0]) throw new Error(`no VA family for ${id}`);
  return tagged.tags[0];
}

function parseNotes(path) {
  const src = readFileSync(path, "utf8");
  const start = src.lastIndexOf("/*");
  const end = src.lastIndexOf("*/");
  if (start < 0 || end < start) return {};
  const notes = {};
  let ids = [];
  let text = "";
  const flush = () => {
    if (!ids.length) return;
    const note = text.replace(/\s+/g, " ").trim();
    for (const id of ids) notes[id] = note;
    ids = [];
    text = "";
  };
  for (const raw of src.slice(start, end).split("\n")) {
    const line = raw.replace(/^\s*\*\s?/, "");
    const head = line.match(/^(h2-[\w-]+(?:\s*\/\s*h2-[\w-]+)*):\s*(.*)$/);
    if (head) {
      flush();
      ids = head[1].split(/\s*\/\s*/);
      text = head[2];
    } else if (ids.length && line.trim()) {
      text += " " + line.trim();
    }
  }
  flush();
  return notes;
}

const holdoutNotes = parseNotes(`${UPSTREAM}/packages/eval/src/holdout2-cases.ts`);
const coreSrc = readFileSync(`${UPSTREAM}/packages/eval/src/first-win-cases.ts`, "utf8");
const replyComment = coreSrc.match(/\/\/ reply:.*$/m)?.[0].replace(/^\/\/\s*/, "") ?? "";
const noneComment = coreSrc.match(/\/\/ unsupported:.*$/m)?.[0].replace(/^\/\/\s*/, "") ?? "";
if (!replyComment || !noneComment) throw new Error("missing core comments");

const CONTEXT = {
  clock: {
    nowIso: NOW_ISO,
    epochMs,
    timeZone: TIME_ZONE,
    promptLine,
  },
  memory: [],
  profile: [],
  priorTurns: [],
  menu: "firstWinSkills",
  runnerContextLanguage: "en",
};

function outcomeFor(choice, family) {
  if (choice === "ask_user") return "clarify";
  if (choice === "respond") {
    if (family === "decline") return "decline";
    if (family === "chat") return "no-tool";
    throw new Error(`respond in family ${family}`);
  }
  return choice;
}

function buildCase(raw, set) {
  const family = set === "core40" ? familyOfCore(raw.id) : raw.tags?.[0];
  if (!family) throw new Error(`no family for ${raw.id}`);
  const choice = raw.expect.choice;
  const outcome = outcomeFor(choice, family);
  const category = set === "core40" ? coreCategory(raw.id) : (choice === "respond" || choice === "ask_user" ? family : choice);
  const skill = skillById.get(choice);
  const normalize = skill?.normalize?.name ?? null;
  if (skill?.normalize && !NORMALIZE_EFFECT[normalize]) throw new Error(`no effect text for ${normalize}`);
  const rewritten = new Set(normalize ? REWRITTEN[normalize] ?? [] : []);
  const args = [];
  for (const [name, value] of Object.entries(raw.expect.args ?? {})) {
    args.push({ name, match: "exact_canonical_json", value, normalizedBeforeScore: rewritten.has(name) });
  }
  for (const [name, value] of Object.entries(raw.expect.contains ?? {})) {
    args.push({ name, match: "contains_case_insensitive", value, normalizedBeforeScore: rewritten.has(name) });
  }

  const sourceNotes = [];
  if (set === "core40" && category === "reply") {
    sourceNotes.push(`Source comment: "${replyComment}". scoreCase still requires choice read_messages. ask_user does not pass.`);
  }
  if (set === "core40" && category === "none") {
    sourceNotes.push(`Source comment: "${noneComment}". The expected choice is respond, and ask_user also passes.`);
  }
  if (holdoutNotes[raw.id]) sourceNotes.push(`Source comment: ${holdoutNotes[raw.id]}`);

  const acceptedAlternatives = [];
  if (choice === "respond") {
    acceptedAlternatives.push("choice ask_user passes in place of respond.");
  }
  for (const arg of args) {
    if (arg.match === "contains_case_insensitive") {
      acceptedAlternatives.push(`argument ${arg.name}: any string that contains ${JSON.stringify(arg.value)}, case-insensitive.`);
    } else {
      acceptedAlternatives.push(`argument ${arg.name}: only the canonical JSON value ${JSON.stringify(arg.value)}.`);
    }
  }
  if (choice !== "respond" && choice !== "ask_user") {
    acceptedAlternatives.push("Extra arguments are ignored.");
  }
  for (const note of sourceNotes) {
    if (/asserted on|all pass|both contain|matches |so \"/.test(note)) acceptedAlternatives.push(note);
  }

  const scoring = scoringText({ choice, outcome, family, args, normalize, rewritten });

  return {
    id: raw.id,
    set,
    language: raw.lang,
    family,
    category,
    prompt: raw.input,
    conversation: [{ role: "user", content: raw.input }],
    context: CONTEXT,
    expected: {
      outcome,
      choice,
      alsoAccepts: choice === "respond" ? ["ask_user"] : [],
    },
    arguments: args,
    extraArguments: choice === "respond" || choice === "ask_user" ? "not_applicable" : "ignored",
    normalizeBeforeScore: normalize,
    acceptedAlternatives,
    sourceNotes,
    scoring,
    sourceExpect: raw.expect,
  };
}

function scoringText({ choice, outcome, family, args, normalize, rewritten }) {
  const parts = [];
  if (choice === "respond") {
    const kind = outcome === "decline" ? "This is a decline: nothing on the menu does the request, so the expected choice is respond (no tool call)." : "This is plain chat: the expected choice is respond (no tool call).";
    parts.push(kind);
    parts.push("It passes if the first action is respond, and it also passes if the first action is ask_user. scoreCase allows that question back only when the expected choice is respond.");
    parts.push("No argument is checked. The runner does not fill a skill and does not run a normalizer.");
  } else if (choice === "ask_user") {
    parts.push("This is a clarify: something essential is missing, so the expected choice is ask_user.");
    parts.push("It passes only when the first action is ask_user. A plain reply or any tool call fails.");
    parts.push("No argument is checked. The runner does not fill a skill and does not run a normalizer.");
  } else {
    parts.push(`It passes only when the first action is the skill ${choice}.`);
    if (normalize) {
      const fields = [...rewritten];
      parts.push(`The default runner passes the fixed clock into runEval, so ${normalize} rewrites the filled arguments before scoreCase. ${NORMALIZE_EFFECT[normalize]} --raw skips this rewrite.`);
      if (fields.length) parts.push(`Fields that function may change: ${fields.join(", ")}.`);
    } else {
      parts.push("This skill has no normalizer, so the filled arguments are scored as the model wrote them.");
    }
    if (!args.length) {
      parts.push("No argument is checked, so any arguments pass, including none.");
    }
    for (const arg of args) {
      if (arg.match === "contains_case_insensitive") {
        parts.push(`Argument ${arg.name} must be a string containing ${JSON.stringify(arg.value)}, compared with both sides lowercased. A non-string fails.`);
      } else {
        parts.push(`Argument ${arg.name} must be present and canonicalJson must equal canonicalJson(${JSON.stringify(arg.value)}). canonicalJson sorts object keys and uses JSON string encoding with no whitespace.`);
      }
      if (arg.normalizedBeforeScore) {
        parts.push(`That check sees ${arg.name} after ${normalize}.`);
      }
    }
    parts.push("Extra arguments are ignored. ask_user does not pass.");
  }
  if (family === "messaging" && choice === "read_messages") {
    parts.push("These cases are a single user turn with no prior read_messages result, so reply_message is not the first action the scorer wants.");
  }
  return parts.join(" ");
}

function assertMix(cases, label, families, langs) {
  if (cases.length !== Object.values(families).reduce((a, b) => a + b, 0)) throw new Error(`${label} size`);
  const fam = {};
  const lang = {};
  const ids = new Set();
  for (const c of cases) {
    if (ids.has(c.id)) throw new Error(`duplicate ${c.id}`);
    ids.add(c.id);
    fam[c.family] = (fam[c.family] ?? 0) + 1;
    lang[c.language] = (lang[c.language] ?? 0) + 1;
  }
  for (const [k, n] of Object.entries(families)) {
    if (fam[k] !== n) throw new Error(`${label} family ${k}: ${fam[k]} != ${n}`);
  }
  for (const [k, n] of Object.entries(langs)) {
    if (lang[k] !== n) throw new Error(`${label} lang ${k}: ${lang[k]} != ${n}`);
  }
}

const core = FIRST_WIN_CASES.map((c) => buildCase(c, "core40"));
const blind = HOLDOUT2_CASES.map((c) => buildCase(c, "blind100"));
assertMix(core, "core", { time: 8, memory: 12, calendar: 6, messaging: 6, ask: 2, decline: 2, chat: 4 }, { es: 20, en: 20 });
assertMix(blind, "blind", { time: 20, memory: 20, calendar: 16, messaging: 14, ask: 10, decline: 12, chat: 8 }, { es: 50, en: 50 });

const noted = Object.keys(holdoutNotes);
for (const id of noted) {
  if (!blind.some((c) => c.id === id)) throw new Error(`note for unknown ${id}`);
}
if (noted.length < 20) throw new Error(`too few holdout notes: ${noted.length}`);

const skills = firstWinSkills.map((s) => {
  const normalize = s.normalize?.name ?? null;
  if (normalize && !NORMALIZE_EFFECT[normalize]) throw new Error(normalize);
  return {
    name: s.id,
    description: s.menuLine,
    menuLabel: menuLabel(s.menuLine),
    parameters: leanSchema(s.args),
    codeArguments: s.args,
    normalize,
    normalizeEffect: normalize ? NORMALIZE_EFFECT[normalize] : null,
  };
});

const menu = {
  sourceRepo: "https://github.com/DojoCodingLabs/hermit",
  sourceCommit: COMMIT,
  menu: "packages/skills/src/catalog.ts firstWinSkills",
  modelToolShape: "On the shipped native_tools profile, each skill is a tool: name is the skill id, description is menuLine, parameters are leanSchema(args). leanSchema keeps type, description, enum, properties, required, and items. It drops maxLength, minLength, pattern, minimum, maximum, and additionalProperties; code still enforces those on the full codeArguments schema.",
  systemMenu: "The default system prompt style is menu (packages/model/src/prompt.ts systemPrompt). It lists a shortened label per skill, menuLine split on ' (' or '. ', plus respond and ask_user. respond and ask_user are choices, not tools.",
  alsoChoices: [
    { name: "respond", menuLabel: "answer the user in words", scoring: "no tool call; ask_user also passes when this is the expected choice" },
    { name: "ask_user", menuLabel: "ask the user a short question", scoring: "strict; a plain reply does not pass" },
  ],
  skills,
};

const caseSchema = {
  $schema: "https://json-schema.org/draft/2020-12/schema",
  $id: "https://github.com/Abraham2106/hermit-evals/evals/schema/case.schema.json",
  title: "Hermit decision case",
  description: "One first-action case from Hermit's core 40 or original blind 100, with the scoreCase contract.",
  type: "object",
  additionalProperties: false,
  required: [
    "id", "set", "language", "family", "category", "prompt", "conversation", "context",
    "expected", "arguments", "extraArguments", "normalizeBeforeScore", "acceptedAlternatives",
    "sourceNotes", "scoring", "sourceExpect",
  ],
  properties: {
    id: { type: "string", minLength: 1 },
    set: { enum: ["core40", "blind100"] },
    language: { enum: ["es", "en"] },
    family: { enum: ["time", "memory", "calendar", "messaging", "ask", "decline", "chat"] },
    category: { type: "string", minLength: 1 },
    prompt: { type: "string", minLength: 1 },
    conversation: {
      type: "array",
      minItems: 1,
      maxItems: 1,
      items: {
        type: "object",
        additionalProperties: false,
        required: ["role", "content"],
        properties: {
          role: { enum: ["user"] },
          content: { type: "string", minLength: 1 },
        },
      },
    },
    context: { const: CONTEXT },
    expected: {
      type: "object",
      additionalProperties: false,
      required: ["outcome", "choice", "alsoAccepts"],
      properties: {
        outcome: { type: "string", minLength: 1 },
        choice: { type: "string", minLength: 1 },
        alsoAccepts: { type: "array", items: { type: "string", minLength: 1 } },
      },
    },
    arguments: {
      type: "array",
      items: {
        type: "object",
        additionalProperties: false,
        required: ["name", "match", "value", "normalizedBeforeScore"],
        properties: {
          name: { type: "string", minLength: 1 },
          match: { enum: ["exact_canonical_json", "contains_case_insensitive"] },
          value: { type: "string", minLength: 1 },
          normalizedBeforeScore: { type: "boolean" },
        },
      },
    },
    extraArguments: { enum: ["ignored", "not_applicable"] },
    normalizeBeforeScore: { type: ["string", "null"] },
    acceptedAlternatives: { type: "array", items: { type: "string", minLength: 1 } },
    sourceNotes: { type: "array", items: { type: "string", minLength: 1 } },
    scoring: { type: "string", minLength: 1 },
    sourceExpect: {
      type: "object",
      additionalProperties: false,
      required: ["choice"],
      properties: {
        choice: { type: "string", minLength: 1 },
        args: { type: "object" },
        contains: { type: "object" },
      },
    },
  },
};

function md(title, intro, cases) {
  const lines = [`# ${title}`, "", intro, "", "## Index", ""];
  for (const c of cases) {
    const short = c.prompt.length > 72 ? `${c.prompt.slice(0, 69)}...` : c.prompt;
    lines.push(`- [${c.id}](#${c.id}) ${c.language} / ${c.family} / ${c.category}: ${short}`);
  }
  lines.push("");
  let family = "";
  for (const c of cases) {
    if (c.family !== family) {
      family = c.family;
      lines.push(`## ${family}`, "");
    }
    lines.push(`### ${c.id}`, "");
    lines.push(`- Language: ${c.language}`);
    lines.push(`- Family: ${c.family}`);
    lines.push(`- Category: ${c.category}`);
    lines.push(`- Prompt: ${c.prompt}`);
    lines.push(`- Expected outcome: ${c.expected.outcome}`);
    lines.push(`- Choice the scorer requires: ${c.expected.choice}`);
    lines.push(`- Also accepts: ${c.expected.alsoAccepts.length ? c.expected.alsoAccepts.join(", ") : "nothing else"}`);
    if (!c.arguments.length) lines.push("- Arguments checked: none");
    for (const a of c.arguments) {
      const when = a.normalizedBeforeScore ? " Checked after the normalizer." : "";
      lines.push(`- Argument \`${a.name}\`: ${a.match} ${JSON.stringify(a.value)}.${when}`);
    }
    lines.push(`- Extra arguments: ${c.extraArguments}`);
    lines.push(`- Normalizer before score: ${c.normalizeBeforeScore ?? "none"}`);
    lines.push(`- Accepted alternatives: ${c.acceptedAlternatives.join(" ")}`);
    if (c.sourceNotes.length) lines.push(`- Source notes: ${c.sourceNotes.join(" ")}`);
    lines.push(`- Scoring: ${c.scoring}`);
    lines.push("");
  }
  return lines.join("\n");
}

const clockSentence = `Every case is one user turn. The runner's clock is Wednesday 11 November 2026, 21:00 in America/Costa_Rica (\`${NOW_ISO}\`, epoch ${epochMs}). The prompt line is: ${promptLine}. Memory and profile are empty. There are no earlier turns.`;

mkdirSync(`${ROOT}/data`, { recursive: true });
mkdirSync(`${ROOT}/schema`, { recursive: true });
mkdirSync(`${ROOT}/scripts`, { recursive: true });
writeFileSync(`${ROOT}/data/core40.json`, JSON.stringify(core, null, 2) + "\n");
writeFileSync(`${ROOT}/data/blind100.json`, JSON.stringify(blind, null, 2) + "\n");
writeFileSync(`${ROOT}/data/skills_menu.json`, JSON.stringify(menu, null, 2) + "\n");
writeFileSync(`${ROOT}/schema/case.schema.json`, JSON.stringify(caseSchema, null, 2) + "\n");
writeFileSync(`${ROOT}/core40.md`, md("Core 40", `${clockSentence} Families follow packages/eval/src/va-cases.ts (the first tag it adds to these cases).`, core));
writeFileSync(`${ROOT}/blind100.md`, md("Blind 100", `${clockSentence} This set is public, so Hermit no longer treats it as blind. Families are the tags in packages/eval/src/holdout2-cases.ts.`, blind));
console.log("wrote", core.length, blind.length, skills.length);
console.log("notes", noted.length);
console.log(promptLine);
