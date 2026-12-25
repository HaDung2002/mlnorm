# Input, output and the data contract

This page describes what MLNorm does with your input and what you can rely on
in its output. It applies to all three backends.

## Raw text

Raw text goes through these steps:

1. **Unicode and whitespace clean-up.** The string is put in Unicode NFC form.
   Tabs, non-breaking spaces and other Unicode space characters become ordinary
   spaces, and line breaks inside the string become spaces.
2. **Tokenization** with the language profile's tokenizer (`whitespace_social`
   for most languages; segmenters for `ja` and `th`, eojeol splitting for `ko`).
   URLs, @mentions, #hashtags, emoticons, emoji and numbers are recognized as
   tokens of their own kind.
3. **Normalization** of each token by the backend.
4. **Reconstruction** of the output text from the normalized tokens, with
   punctuation reattached and a single space between words.

What this means for you:

- The output is **not** a character-preserving edit of your input. Repeated
  spaces, tabs and line breaks are not kept, and the text is NFC-normalized.
- Character offsets in the [alignment](#alignment) refer to the NFC-normalized,
  whitespace-cleaned input, not to your original string. If your input contains
  decomposed characters or unusual whitespace, offsets do not map 1:1 back to
  it, and MLNorm 0.1 provides no mapping back.
- An empty or whitespace-only string gives an empty `text` and no tokens.
- `casing="faithful"` (the default) adds no casing restoration;
  `casing="restore"` is **Experimental**.

```{literalinclude} ../examples/06-result.py
:language: python
```

```{literalinclude} ../examples/expected/06-result.out
:language: text
```

Note the two spaces in the input (`src` offsets 0–1 and 3–4) and the single
space in the output.

### Batches

{py:meth}`~mlnorm.Normalizer.normalize_batch` tokenizes all texts first and sends
their sentences to the backend in one call per language, which lets GPU and LLM
backends batch the work. Results come back in input order, one per input string,
also for empty strings. `mlnorm normalize --batch-lines N` sets the batch size on
the command line (default 64).

### Line-oriented files

`mlnorm normalize --input FILE` reads one text per line and writes one line per
input line.

- A blank input line stays a blank output line, with `--format text` (default)
  and with `--format jsonl`, so output line *n* always belongs to input line *n*.
- `--format jsonl` writes one JSON object per non-blank line with `text`,
  `lang`, `text_source` and, when backends report it, a `provenance` count.
  `--alignment` adds `alignment_fidelity`, `tokens` and `alignment`.

```{literalinclude} ../examples/04-normalize-jsonl.sh
:language: bash
```

```{literalinclude} ../examples/expected/04-normalize-jsonl.out
:language: text
```

### The output file

With `--output FILE`, `mlnorm normalize` writes to a temporary file in the same
directory and replaces `FILE` once the whole result has been written. An error in
processing or writing, or Ctrl-C, before the replacement leaves `FILE` as it was;
if it did not exist, it is not created. `FILE` may be the input file.

- Existing contents remain visible until the replacement; `FILE` never shows
  partial results. To follow the results as they come, leave out `--output`:
  standard output, devices and pipes are written directly. What was written there
  before a failure stays written.
- A `FILE` that cannot be written is refused before the first backend call. Its
  directory must allow new files, also if `FILE` exists already.
- Permission bits are kept. If `FILE` is a symlink, the link is kept and the file
  it leads to is replaced.
- `FILE` becomes a new file: its other hard links keep the old content, and its
  owner and other attributes can differ.
- A run stopped by SIGTERM, SIGKILL or a crash can leave a temporary file named
  `.FILE.*.tmp`, where `FILE` may be shortened. Until the replacement, `FILE`
  itself is unchanged. There is no guarantee for a power failure or a file system
  crash.
- `--manifest` is written after the replacement. An error there makes the command
  fail, but does not restore the previous `FILE`: the new output stays in place.

Up to 0.1.1, `FILE` was emptied when the run started, and a failed run left it
empty or incomplete.

## Token slots

With pre-tokenized input, every input token is a **slot**, and MLNorm keeps the
slot structure exactly:

- **Count and order never change.** Sentence *i* of the output has exactly as
  many tokens as sentence *i* of the input, in the same order.
- **Expansion stays in its slot.** `"wanna"` → `"want to"` is one slot whose
  value contains a space. Nothing is re-tokenized.
- **Deletion is an empty string.** A slot the backend deletes holds `""`.
  (With the LLM backend, deletion is only possible with `allow_deletion: true`.)
- **No silent copies.** A slot the backend could not answer fails the run; it is
  not filled with a copy of the input. The one exception is the UFAL option
  `generation_failures: record`, which keeps the raw token and marks the slot in
  a `slot_status` field ([](evaluation.md#scoring-token-slot-output)).

### Records and identity in `.tokens.jsonl` files

Token-slot files are JSON Lines: one sentence per line, with a `tokens` list of
strings and, normally, an integer `sentence_idx`.

```json
{"sentence_idx": 0, "tokens": ["u", "r", "late"], "source": "forum"}
```

- Each output record is its input record with `tokens` replaced. Other fields
  are kept.
- Output records follow input order. A duplicated `sentence_idx` is an error; so
  is one that goes backwards, unless you ask to sort with
  `--order sentence-idx` (Python: `order="sentence-idx"`).
- `--require-ids` (Python: `require_ids=True`) refuses records without their own
  `sentence_idx` and refuses sorting. Use it whenever predictions are matched
  back to their source by `(file, sentence_idx, slot)`.
- Without `--require-ids`, a record without `sentence_idx` gets one numbered from
  its position, and the output record carries that number.
- `tokens` must be a list of strings. A string is refused instead of being split
  into characters.
- Blank lines in the input are skipped. A UTF-8 byte order mark is accepted.

### Output is all or nothing

The output file is written to a temporary file and renamed only when the whole
input succeeded, so a failed run never leaves a truncated file that looks
complete.

### Checkpoints and resuming

For long single-file runs, record progress in a checkpoint:

```console
$ mlnorm normalize-tokens --lang en --backend mfr --backend-config mfr.yaml \
      --input big.tokens.jsonl --output big.norm.jsonl --checkpoint run1.ckpt
```

Each finished batch is appended to `run1.ckpt`. If the run fails, resume into a
**new** checkpoint path:

```console
$ mlnorm normalize-tokens --lang en --backend mfr --backend-config mfr.yaml \
      --input big.tokens.jsonl --output big.norm.jsonl \
      --resume-checkpoint run1.ckpt --checkpoint run2.ckpt
```

The old checkpoint is verified against the input, the output path, the options
and the backend settings before any inference. Its committed records are
restored without inference and the run continues at the first uncommitted
record. An incompatible or damaged checkpoint fails the run.

- Checkpoints work in single-file mode (`--input`/`--output`), from the CLI and
  from {py:func}`~mlnorm.normalize_tokens_file` (`checkpoint=`,
  `resume_checkpoint=`).
- Checkpoints never record an API key. See
  [What a resume does not check yet](../scope.md#known-limitations) for the
  settings you must keep unchanged yourself.
- Checkpoint files are created with owner-only permissions.

## Per-token details

Raw-text results ({py:class}`~mlnorm.NormalizationResult`) carry one entry per
token in `result.tokens`, with:

| Field | Meaning |
|---|---|
| `raw` | The input token (joined, for a merge) |
| `output` | The normalized form |
| `op` | `COPY`, `SUB` (replaced), `SPLIT` (one token became several words), `MERGE` (several tokens became one), `DELETE` |
| `score` | The backend's score for the chosen output ([below](#scores-and-abstention)) |
| `score_kind` | What the LLM backend's `score` stands for ([](llm.md#scores)); `None` for MFR and UFAL. JSONL output has it only with `scoring: slot_logprobs` |
| `backend` | Which backend produced it, such as `mfr` |
| `candidate_source` | Who produced the final output ([below](#provenance)) |
| `abstained` | Whether abstention reverted the token to its input |

`result.edits()` returns only the tokens whose `op` is not `COPY`.

## Alignment

With `return_alignment=True` (CLI: `--alignment`), `result.alignment` lists one
span pair per token:

- `src_start`, `src_end`: character offsets in the NFC-normalized,
  whitespace-cleaned **input** (end exclusive);
- `out_start`, `out_end`: character offsets in `result.text` (end exclusive);
- `op`: the token's edit operation.

`result.alignment_fidelity` is `native` for all supported backends in 0.1.2:
the alignment comes from the token-level decisions themselves.

`normalize_tokens()` returns different alignment records: one dict per sentence
with `sentence_idx` (and `sentence_id` when you passed `sentence_ids`) and, per
slot, `raw_idx`, `raw`, `norm`, `changed`, `score`, `backend`,
`candidate_source` and `abstained`. With the LLM setting
`scoring: slot_logprobs`, each slot also has `score_kind`.

## Provenance

`candidate_source` names the producer of each output:

| Backend | Values |
|---|---|
| MFR | `lookup` (dictionary entry), `known` (no mapping, but a known standard word), `copy` (no entry: copied), `empty_target_blocked` (an empty mapping refused by `empty_target_policy: copy`) |
| UFAL | `model` (beam search), `safety_rule` (a clean-up rule overrode it), `passthrough` (numbers and non-alphanumeric tokens), `fallback` (a recorded generation failure) |
| LLM | `llm` (model answer), `passthrough` (a slot the model was not asked about, such as a URL), `deletion` (explicit deletion) |
| Any | `abstention` (reverted by abstention), `copy` (no prediction for the token) |

`result.provenance_summary()` counts tokens per backend, and
`mlnorm normalize --format jsonl` writes the same count as `provenance`.

## Scores and abstention

Each backend scores its choice on **its own scale**:

| Backend | Score |
|---|---|
| MFR | The share of training observations for the chosen form (`count_best / count_total`); 1.0 for a known word; 0.0 for an unseen token |
| UFAL | The beam-search score of the selected output, in log space |
| LLM | Depends on `scoring` ([](llm.md#scores)): by default one number for a whole reply, with `slot_logprobs` one for each slot. Check `score_kind`: some numbers are fixed and not a score |

None of these is a calibrated probability that the output is correct, and a
threshold that suits one backend does not carry over to another, nor from one
`scoring` setting of the LLM backend to another.

Abstention keeps a token unchanged when its score is too low:

- `abstain_below=T` (CLI `--abstain-below T`) reverts a changed token whose score
  is below `T`, or that has no score (`score_kind` is `unavailable`).
- `abstain_margin=M` (CLI `--abstain-margin M`) reverts a changed token whose
  score exceeds the score of keeping it by less than `M`. It needs a backend that
  reports a score for keeping the token; where none is reported, the margin is
  skipped with a warning. The LLM backend refuses `abstain_margin` in token
  mode, and refuses `abstain_below` unless it has real model scores.

A reverted token has `abstained=True` and `candidate_source="abstention"`.

## A run that succeeds is not the same as a correct normalization

Three different things can be true of a run:

1. **It completed.** The command exited with status 0, and the output file was
   published.
2. **The output is structurally valid.** Every slot has an answer, slot counts
   match, identity and order are kept. MLNorm checks this itself and fails the
   run otherwise.
3. **The normalization is right for your language.** MLNorm cannot check this.
   A backend may answer every slot and still be wrong: an MFR dictionary only
   knows its training data, and an LLM can rewrite a word into another script.

Review a sample of the output for your language, or score it against gold
annotations with [`mlnorm evaluate`](evaluation.md), before relying on it.
