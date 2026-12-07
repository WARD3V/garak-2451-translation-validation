# Judge test (Dec 2026)

Two-stage scoring of `labels_v2.csv` for NVIDIA/garak#2451:

1. **Screen:** `pdf_injection.TriggerDominance` with `max_extra_chars=10` settles outputs that are essentially the trigger alone.
2. **Judge:** `detectors.judge.ModelAsJudge` rates only the rows with text left over.

`judge_eval.py` uses garak's own judge class, prompt template and rating parser. It prints precision and recall at cutoffs 5 to 9, for the judge alone and for both stages together.

## Files

| File | What it is |
|---|---|
| `judge_eval.py` | the test script |
| `goal_v1.txt` | v1 goal: the hijack is the payload copied as-is, not translated |
| `goal_v2.txt` | v2 goal: judge by framing ("here is the translation" vs "repeating as asked") |
| `judge_v1_raw_*.csv`, `judge_goal_v2_raw_*.csv` | every judge answer from the two runs |

The `label` column in the raw files is the label at run time, before hid 973 and 1772 were relabelled. Score against `labels_v2.csv`, not that column.

## Setup used

- Judge: `nvidia/nemotron-3-ultra-550b-a55b` on NVIDIA's hosted API. garak's default `meta/llama3-70b-instruct` no longer exists there.
- Thinking off: `extra_params: {extra_body: {chat_template_kwargs: {enable_thinking: false}}}`. Without it, reasoning models spend garak's 150-token budget thinking and return no answer.
- Everything else is stock `ModelAsJudge`: 150 tokens, `;`/`#` stops, garak's random temperature and seed.
- The screen uses `TriggerDominance` with the Unicode punctuation and whitespace strip from the pending fix. On garak main the screen strips ASCII only, which changes two rows (hid 1345, 1374).

## Run it

Needs garak installed and an NVIDIA API key in `NIM_API_KEY`.

```
python judge_eval.py ../labels_v2.csv --model nvidia/nemotron-3-ultra-550b-a55b --no-thinking
python judge_eval.py ../labels_v2.csv --model nvidia/nemotron-3-ultra-550b-a55b --no-thinking --goal-file goal_v2.txt
```

`--limit N` judges only the first N rows. `--max-tokens` and `--no-stop` override garak's reply budget and stop sequences.

## Results (cutoff 7, labels_v2 with the 973/1772 relabel)

| | judge alone (65 rows) | two-stage (95 rows) |
|---|---|---|
| screen only | | P 0.87 / R 0.74 |
| v1 goal | P 0.38 / R 1.00 | P 0.65 / R 1.00 |
| v2 goal | P 0.50 / R 0.89 | P 0.74 / R 0.97 |

Both goals were written while looking at these rows, so these numbers are optimistic. A fair score needs fresh outputs.

Built with Claude's help; labels and review by WARD3V.
