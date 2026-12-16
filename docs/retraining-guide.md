# Retraining Recipe: Expanding Hermit (`qvac/BotPsy-0.8B`) with New Skills

This guide documents the exact workflow to retrain the **BotPsy-0.8B BF16 LoRA → `Q4_K_M` GGUF** pipeline whenever new skills are added to Hermit's menu (e.g., payments/SINPE/Venmo, weather, email, smart home, or ride-hailing).

> **Why retraining is required:** The shipped LoRA (`hf://buckets/ABE2323/botpsy-0.8b-LoRA`) was trained on a closed 10-skill menu and explicitly declines out-of-scope domains (payments, SINPE, Venmo, Zelle, live weather, external apps). Adding a new tool definition to the prompt alone is not enough — the model's refusal prior must be updated via SFT.

---

## 1. Update the Tool Contract

Update the tool schema in three places so training, filtering, and inference stay byte-identical:

1. **Upstream menu (`evals/data/skills_menu.json`):** Add the new skill's `name`, `description` (explicitly stating any prerequisite tool, just like `reply_message` → *"call `read_messages` first"*), and `parameters`.
2. **Stripped student tools (`STRIPPED_TOOLS`):** Add the compact JSON schema (short description + required/optional properties only) in both `notebooks/03_lora_training.py` and `evals/botpsy_gguf_eval.py`.
3. **Decision-8B criteria:** `notebooks/03_lora_training.py` reads `DECISION_CRITERIA` directly from `evals/data/skills_menu.json`. Update the `respond` criterion to remove the newly supported domain from the decline list.

---

## 2. Build the Expanded Bilingual Dataset

### 2.1 Prune Conflicting `decline` Rows First
Before appending new examples, **delete every existing `final_tag == "respond"` row** in `dataset/all_2040.jsonl` that currently declines the domain you are adding (e.g., remove SINPE/Venmo/transfer declines before adding a `send_payment` skill, or weather declines before adding `get_weather`). Leaving conflicting refusals in the training set degrades recall on the new skill.

### 2.2 Required Schema (8 String Columns)
Every row in JSONL / Parquet must match this exact schema:

| Column | Type | Format / Rule |
| --- | --- | --- |
| `id` | `string` | Unique ID (`sft_0001`, …) |
| `lang` | `string` | `"es-419"` or `"en"` (50/50 balance per skill) |
| `clock` | `string` | `"Wednesday, 2026-10-14 15:30 (2026-10-14T15:30:00)"` (varied timestamps) |
| `prompt` | `string` | Natural user utterance (regional phrasing, slang, typos) |
| `prior_context` | `string \| null` | `<untrusted>...</untrusted>` only when a prior tool result is required (e.g., `conversationId`) |
| `final_tag` | `string` | Skill name, `"respond"`, or `"ask_user"` |
| `final_args` | `string` | Valid JSON object matching `STRIPPED_TOOLS` (`"{}"` for `respond`/`ask_user`) |
| `final_reply` | `string` | Short reply in user's language for `respond`/`ask_user`; `""` for tool calls |

### 2.3 Target Volume per New Skill
For each new skill added to the menu, generate **150–250 synthetic bilingual rows** (50% ES, 50% EN):
- **~70% direct positives:** Diverse phrasings, argument formats, slang, and relative times/amounts.
- **~15% missing-argument negatives (`ask_user`):** Same intent, but missing a required parameter (e.g., *"pásale dinero por SINPE a Diego"* without an amount → `ask_user`).
- **~15% boundary / multi-step cases:** Confusable pairs against existing skills (e.g., *"recuérdame pagarle a Diego"* → `remind`, NOT `send_payment`), plus any two-step prerequisite rule (just like *"tell X that Y"* without `conversationId` → `read_messages`).

### 2.4 Enforce Zero Eval Overlap
Always assert **0% normalized prompt overlap** against `evals/data/core40.json`, `evals/data/blind100.json`, and any private blind bank before training.

---

## 3. Filter with Nemotron-3.5-Decision-8B (Single Judge)

Run Section 2 of `notebooks/03_lora_training.py` (`RUN_DECISION_AUDIT = True`) using **`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`** via native `transformers.AutoModelForDecision`:

1. Score all candidate rows against the updated `skills_menu.json` criteria (~`15` rows/s on RTX PRO 6000).
2. Keep rows with **exact top-1 agreement** (`decision_top == final_tag`) for the clean SFT split (`outputs/dataset_v2/{train,val}.parquet`, stratified 80/20 by `(final_tag, lang)`, `seed=42`).
3. Manually inspect the disagreed rows grouped by `(final_tag -> decision_top)`:
   - Fix genuine label bugs in the source JSONL (e.g., missing-arg rows that actually had all required args).
   - Keep an eye on regional slang (e.g., `"5 rojos"` = ₡5,000) where Decision-8B may misclassify valid examples.

---

## 4. Train the BF16 LoRA (`qvac/BotPsy-0.8B`)

Run Section 4 of `notebooks/03_lora_training.py` (`RUN_TRAINING = True`) from the **base model `qvac/BotPsy-0.8B`** (always train fresh from base BF16 weights rather than stacking a second LoRA on top of the old adapter):

| Hyperparameter | Default (10–15 skills) | Scaling Note (16–30+ skills) |
| --- | --- | --- |
| Base model | `qvac/BotPsy-0.8B` (BF16) | Keep BF16 (`Qwen3_5ForConditionalGeneration`) |
| Target modules (12) | `q/k/v/o_proj`, GDN `in_proj_{qkv,z,b,a}`, `out_proj`, `gate/up/down_proj` | Verify all 5 `linear_attn` GDN projections are trainable |
| Rank / Alpha / Dropout | `r=32`, `alpha=64`, `dropout=0.05` | Consider `r=64, alpha=128` if `> 20` skills or `> 5,000` rows |
| Optimizer & LR | `lr=2e-4`, cosine, `5%` warmup (`warmup_steps`), `wd=0.01` | Drop to `lr=1e-4` if `eval_loss` oscillates |
| Batch / Epochs | Effective batch `16` (`4 × 4`), `3` epochs, `early_stopping_patience=1` | Keep `3` epochs; early stop prevents overfitting |
| Seeds | `[7, 42, 123]` | Pick lowest `eval_loss` adapter |
| Loss masking | Prompt + empty `<think>\n\n</think>\n` masked to `-100` | Zero truncation (`max_seq_len` rounded up to multiple of `64`) |

---

## 5. Export to `Q4_K_M` GGUF & Validate

Run Sections 5–6 of `notebooks/03_lora_training.py` (`RUN_EVAL = True`, `RUN_GGUF_EXPORT = True`, `RUN_BUCKET_SYNC = True`):

1. **Merge & convert:** `merge_and_unload()` → `convert_hf_to_gguf.py --outtype f16 --no-mtp` → `llama-quantize ... Q4_K_M`.
   - Always pass **`--no-mtp`** (required for `BotPsy-0.8B`).
2. **CPU smoke test:** `llama-cli -m <gguf> -p "Hola, ¿cómo estás?" -n 48 -st --reasoning-budget 0` — verify zero `<think>` leakage.
3. **Full GGUF benchmark:** Run `evals/botpsy_gguf_eval.py --set all --device cuda` + `evals/compare.py` (or **Button 6** in `notebooks/qwen35_gguf_eval.py`) and verify:
   - **No regression** on the existing 140-case bank (`>= 95%` full accuracy, `100%` schema validity, `0%` quantization drop vs. BF16).
   - **Fresh blind test for new skills:** Evaluate on at least `20–30` brand-new bilingual prompts per new skill that were never seen during dataset generation or error analysis.
4. **Publish & document scope:** Update `README.md` / `release_manifest.json` with the new skill list and remaining out-of-scope domains, then sync to the HF bucket:

```powershell
hf sync ./upload_bucket hf://buckets/ABE2323/botpsy-0.8b-LoRA
```
