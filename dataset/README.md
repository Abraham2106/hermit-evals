# Dataset SFT — Hermit (200 casos bilingües)

Dataset sintético generado desde cero para fine-tuning de Hermit (`qvac/BotPsy-0.8B`). Sin uso de `evals/data/`.

## Archivos

| Archivo | Filas | Formato |
|---|---|---|
| `all_200.jsonl` | 200 | JSONL, UTF-8 sin BOM, LF |
| `train.parquet` | 160 | Parquet (Arrow, columnas string) |
| `val.parquet` | 40 | Parquet (Arrow, columnas string) |

Split estratificado por `(final_tag, lang)`, seed 42, 80/20: 80 ES + 80 EN en train, 20 ES + 20 EN en val. Las 12 acciones aparecen en ambos splits.

## Esquema (8 columnas)

| Columna | Tipo | Contenido |
|---|---|---|
| `id` | string | `sft_001` … `sft_200` |
| `lang` | string | `es-419` (100) o `en` (100) |
| `clock` | string | `Wednesday, 2026-10-14 15:30 (2026-10-14T15:30:00)` |
| `prompt` | string | mensaje del usuario |
| `prior_context` | string \| null | `<untrusted>…</untrusted>` solo en `reply_message` |
| `final_tag` | string | una de las 12 acciones |
| `final_args` | string | JSON serializado, campos exactos por acción |
| `final_reply` | string | texto plano en `respond`/`ask_user`; `""` en tools |

Acciones: `remember`, `recall`, `forget`, `remind`, `reminders_list`, `reminder_cancel`, `calendar_read`, `calendar_add`, `read_messages`, `reply_message`, `respond`, `ask_user` (16–17 filas cada una).

## Uso con `notebooks/03_lora_training.py`

El notebook busca por defecto `outputs/dataset/train.parquet` y `outputs/dataset/val.parquet`. Para usar esta carpeta, ejecutalo desde la raíz del repo con:

```bash
HERMIT_TRAIN_PATH=dataset/train.parquet HERMIT_VAL_PATH=dataset/val.parquet marimo edit notebooks/03_lora_training.py
```

En PowerShell:

```powershell
$env:HERMIT_TRAIN_PATH="dataset/train.parquet"; $env:HERMIT_VAL_PATH="dataset/val.parquet"
```

El esquema calza con `_encode_row`: usa `clock`, `prior_context`, `prompt`, `final_args` (string JSON), `final_tag` y `final_reply`.

## Validación

- 200 filas, ids `sft_001..sft_200` únicos, prompts únicos.
- 100 `es-419` + 100 `en`, 16–17 por acción.
- `final_args` con JSON válido y campos exactos; timestamps `YYYY-MM-DDTHH:MM:SS`; `at > clock`; `from < to`; `start < end`.
- 8 prompt-injections en `<untrusted>` (ignoradas en el reply), 198 clocks distintos.
- Verificación independiente 49/49 PASS y comparación por hash fila a fila entre JSONL y ambos Parquet.
