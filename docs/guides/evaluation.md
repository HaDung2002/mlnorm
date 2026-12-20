# Evaluation

`mlnorm evaluate` scores one prediction file against gold annotations;
`mlnorm compare` scores several and prints a table. Both work on `.norm` files
and need no backend.

```{literalinclude} ../examples/10-evaluate.sh
:language: bash
```

```{literalinclude} ../examples/expected/10-evaluate.out
:language: text
```

## File format

Both files use the `.norm` format: one `raw<TAB>normalized` line per token and a
blank line between sentences.

- The raw column of the prediction must match the gold file token for token;
  otherwise the command fails.
- A gold file without normalization labels is refused.
- Text is compared exactly as it is in the files: no case folding and no
  Unicode normalization. A composed and a decomposed form of the same character
  count as different. The LLM backend returns its answers in NFC.

## Modes

`--mode oracle` (default)
: Token-level scores on the gold tokenization: LAI (leave-as-is baseline),
  accuracy, ERR (error reduction rate), precision, recall and F1. With
  `--buckets`, an error summary by bucket.

`--mode string`
: Whole-sentence comparison: exact match, character error rate (CER), and chrF.
  With the `eval` extra, chrF comes from sacrebleu (reported as `ChrF2`);
  without it, a simplified built-in chrF is used and labelled `builtin`.

`--json` prints one JSON document on standard output,
`{"mode": ..., "results": [{"label": ..., "metrics": {...}}]}`, with unrounded
metrics; an undefined value, such as ERR when no token needs normalization, is
`null`. Other messages go to standard error.

## `compare`

```console
$ mlnorm compare --gold test.norm --pred mfr:pred_mfr.norm ufal:pred_ufal.norm
```

- Each `--pred` is `LABEL:PATH` or a plain path (then the file name is the label).
  Use labels of two characters or more: a one-character label such as `a:` is
  read as part of the path.
- `--output FILE` writes the table (or, with `--json`, the JSON report).
- `--regressions-out FILE` writes per-token regression records in oracle mode;
  it needs exactly two `--pred` files, the baseline first.

## Scoring token-slot output

To score `normalize-tokens` output against a gold `.norm` file:

1. Write the gold file's raw tokens as JSONL records, each with its own
   `sentence_idx`.
2. Run `normalize-tokens --require-ids` on that file.
3. Pair each input token with its output and write a prediction `.norm` file.

Check the pairing before you score:

- Both files must hold the same records, in the same order, with the same number
  of slots.
- No slot may carry a recorded generation failure. The UFAL backend writes these
  into a `slot_status` field when configured with `generation_failures: record`.
  A failed slot holds its raw token, and `evaluate` would count that copy as
  correct whenever the gold token is unchanged.
- A `slot_status` field must be well formed: `{"version": 1, "values": [...]}`
  with exactly one value per token, each `ok`, `invalid_utf8` or
  `incomplete_generation`. Treat anything else as an error, not as "no failures".

This script stops, without writing `pred.norm`, if any check fails:

```python
import json

def read_records(path):
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]

inputs = read_records("test.tokens.jsonl")
outputs = read_records("test.pred.jsonl")
if len(inputs) != len(outputs):
    raise SystemExit(f"{len(inputs)} input records but {len(outputs)} output records")

SLOT_VALUES = {"ok", "invalid_utf8", "incomplete_generation"}

def slot_status(out, sid):
    """The record's per-slot status values, or None when it has no slot_status."""
    if "slot_status" not in out:
        return None
    status = out["slot_status"]
    if (not isinstance(status, dict) or set(status) != {"version", "values"}
            or type(status["version"]) is not int or status["version"] != 1
            or not isinstance(status["values"], list)
            or len(status["values"]) != len(out["tokens"])
            or not all(isinstance(v, str) and v in SLOT_VALUES for v in status["values"])):
        raise SystemExit(f"sentence_idx {sid}: invalid slot_status {status!r}")
    return status["values"]

lines = []
for src, out in zip(inputs, outputs):
    sid = src["sentence_idx"]
    if out.get("sentence_idx") != sid or len(out["tokens"]) != len(src["tokens"]):
        raise SystemExit(f"sentence_idx {sid}: the output record does not match its input")
    values = slot_status(out, sid)
    failed = [slot for slot, value in enumerate(values or []) if value != "ok"]
    if failed:
        raise SystemExit(f"sentence_idx {sid}: generation failed in slots {failed}")
    lines += [f"{raw}\t{pred}\n" for raw, pred in zip(src["tokens"], out["tokens"])]
    lines.append("\n")

with open("pred.norm", "w", encoding="utf-8") as norm:
    norm.writelines(lines)
```

Rerun the failed sentences, or report them separately, before you score;
`evaluate` itself has no notion of a failed slot.

## Independence

A score means little when the system has already seen the evaluated
annotations: for example an MFR dictionary built from the test split, or a
dictionary or model built from data that overlaps the evaluated set. For MFR,
see [Evaluating with MFR](mfr.md#evaluating-with-mfr).
