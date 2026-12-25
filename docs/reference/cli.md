# Command line

The `mlnorm` command is installed with the package. Run `mlnorm --help` for the
list of commands and `mlnorm <command> --help` for their options; the full help
of each command, as printed by MLNorm 0.1.2, is included below.

```console
$ mlnorm <command> [options]
```

| Command | Purpose | Input |
|---|---|---|
| [`normalize`](#mlnorm-normalize) | Normalize raw text, one text per line | Text file |
| [`normalize-tokens`](#mlnorm-normalize-tokens) | Normalize pre-tokenized sentences (token slots) | `.tokens.jsonl` file or directory |
| [`normalize-dataset`](#mlnorm-normalize-dataset) | Normalize every file in a dataset directory | Text, CSV or CoNLL-U files |
| [`dict-build`](#mlnorm-dict-build) | Build normalization dictionaries for MFR | `.norm` files, lexicons, word lists |
| [`dict-verify`](#mlnorm-dict-verify) | Check dictionary artifacts | `.normdict.json` files |
| [`evaluate`](#mlnorm-evaluate) | Score one prediction file against gold | `.norm` files |
| [`compare`](#mlnorm-compare) | Score several prediction files | `.norm` files |
| [`download`](#mlnorm-download) | Download UFAL checkpoints | — |
| [`resources`](#mlnorm-resources) | List, verify and lock resources | — |
| [`mfr-build`](#mlnorm-mfr-build) | Build MFR tables in the older table format | `.norm` files |

The CLI logs progress to standard error. Results go to standard output or to the
files you name. Exit statuses are described in
[](../troubleshooting.md#exit-status).

## Options shared by the normalization commands

`normalize`, `normalize-tokens` and `normalize-dataset` take these options:

| Option | Meaning |
|---|---|
| `--lang LANG` | Language code (**required**). `auto` is **experimental** and needs the `auto` extra |
| `--backend NAME` | `mfr`, `ufal` or `llm` (**required**). `cascade` is **experimental** |
| `--backend-config FILE` | Backend settings as YAML (needs the `yaml` or `llm` extra); see [](configuration.md). The **only** way to configure the LLM backend |
| `--model-path PATH` | UFAL: the checkpoint for `--lang`, a Hugging Face repo id or a local directory |
| `--device DEVICE` | UFAL: `cpu` or `cuda` |
| `--batch-size N` | UFAL inference batch size; LLM sentences per request unless the config sets `batch_sentences` (default 32) |
| `--abstain-below T` | Keep a changed token whose score is below `T` |
| `--abstain-margin M` | Keep a changed token whose margin over the copy score is below `M` |
| `--bias B` | UFAL conservativeness bias (above 1 keeps more tokens) |
| `--casing faithful` | Default. `restore` is **experimental** |
| `--enhance`, `--merge-repair` | **Experimental** |
| `--dict-validation`, `--dict-path`, `--freq-path`, `--lambda-freq`, `--oov-penalty` | **Not supported in 0.1** |

The command checks the configuration and the installed extras before it reads
any input.

## `mlnorm normalize`

Normalize raw text: one text per input line, one output line per input line.
`normalize` is also the default command: options given without a command name
run it.

```console
$ mlnorm normalize --lang en --backend mfr --backend-config mfr.yaml \
      --input posts.txt --output posts.norm.txt
```

| Option | Meaning |
|---|---|
| `--input FILE` | Input text, one text per line (**required**) |
| `--output FILE` | Output file (default: standard output). A regular file is [replaced only after the whole result has been written](../guides/input-output.md#the-output-file) |
| `--format text\|jsonl` | `text` (default) writes one normalized line per input line. `jsonl` writes one JSON object per non-blank input line with `text`, `lang`, `text_source` and, when reported, `provenance` |
| `--alignment` | With `jsonl`: add `alignment_fidelity`, per-token `tokens` (`raw`, `output`, `op`, `score`, `backend`, `candidate_source`, `abstained`) and character `alignment` spans |
| `--batch-lines N` | Lines per backend call (default 64; 1 disables batching) |
| `--manifest FILE` | Write a JSON run manifest |
| `--document` | **Not supported in 0.1** (LLM document context) |

A blank input line stays a blank output line in both formats, so output line *n*
belongs to input line *n*. Text output is UTF-8 without a byte order mark.

```{literalinclude} ../examples/04-normalize-jsonl.sh
:language: bash
```

```{literalinclude} ../examples/expected/04-normalize-jsonl.out
:language: text
```

```{mlnorm-help} normalize
```

## `mlnorm normalize-tokens`

Normalize pre-tokenized sentences, keeping every slot. Input and output are JSON
Lines with one sentence per line:

```json
{"sentence_idx": 0, "tokens": ["u", "r", "late"]}
```

```console
$ mlnorm normalize-tokens --lang en --backend mfr --backend-config mfr.yaml \
      --input posts.tokens.jsonl --output posts.norm.jsonl --require-ids
```

| Option | Meaning |
|---|---|
| `--input FILE` / `--output FILE` | Single-file mode |
| `--input-dir DIR` / `--output-dir DIR` | Directory mode: every file matching `--glob` (default `**/*.tokens.jsonl`), layout mirrored |
| `--on-no-match error\|warn` | Directory mode: what to do when nothing matches (default `error`) |
| `--require-ids` | Every record must have its own `sentence_idx`; sorting is refused |
| `--order input\|sentence-idx` | `input` (default) keeps file order and fails on a backwards id; `sentence-idx` sorts |
| `--strip-punct` | Strip and reattach leading/trailing punctuation around each token |
| `--protect-tokens` | Copy @mentions, #hashtags, URLs and e-mail addresses verbatim |
| `--split-sentences` | Split long token lists at `.`, `!`, `?` and merge back |
| `--max-tokens N` | Refuse sentences longer than `N` tokens (they are not copied) |
| `--batch-sentences N`, `--batch-tokens N` | Runner batch limits (defaults 2000 records, 200000 tokens), to bound memory |
| `--checkpoint NEW_FILE` | Single-file mode: commit each finished batch, for resuming |
| `--resume-checkpoint OLD_FILE` | Resume a failed run; needs `--checkpoint` with a new path |
| `--manifest FILE` | JSON run manifest: resources, options, per-file counts, backend config without credentials |
| `--llm-trace-dir NEW_DIR` | LLM: trace every request, response and decision |
| `--ufal-trace NEW_FILE`, `--ufal-trace-previous FILE` | UFAL, single-file mode: trace every decision on a model-generated slot |

The output file is published only when the whole input succeeded. The full
contract is in [](../guides/input-output.md#token-slots).

```{literalinclude} ../examples/05-normalize-tokens.sh
:language: bash
```

```{literalinclude} ../examples/expected/05-normalize-tokens.out
:language: text
```

```{mlnorm-help} normalize-tokens
```

## `mlnorm normalize-dataset`

Normalize every file of one format in a directory tree, writing the results with
the same layout under the output directory.

```console
$ mlnorm normalize-dataset --lang en --backend mfr --backend-config mfr.yaml \
      --input-dir corpus --output-dir corpus-norm --file-format csv --text-field text
```

| Option | Meaning |
|---|---|
| `--input-dir DIR`, `--output-dir DIR` | Input and output trees (**required**) |
| `--file-format FORMAT` | `text`, `csv` or `conllu` (**required**). `vlsp-txt` is **experimental** |
| `--text-field NAME` | CSV: the column to normalize (default `text`) |
| `--token-level` | CoNLL-U: normalize the FORM column as token slots and rebuild `# text` |
| `--split-sentences` | Split long text into sentences first |
| `--save-alignment` | Write `<name>.alignment.jsonl` next to each output |

Text output is UTF-8 without a byte order mark; CSV and CoNLL-U output are UTF-8
**with** a byte order mark. See [](../guides/datasets.md).

```{mlnorm-help} normalize-dataset
```

## `mlnorm dict-build`

Build `<lang>.normdict.json` dictionaries for the MFR backend from annotated
data, user lexicons and vocabulary lists. See [](../guides/mfr.md).

```console
$ mlnorm dict-build --lang en --train data/en/train.norm --output dicts/en.normdict.json
$ mlnorm dict-build --all-langs --data-dir data/multilexnorm --output dicts/
```

Defaults: only the `train` and `dev` splits; `--observation-policy
context_free_v1` for flag-given sources; only the sources whose input you give.

```{mlnorm-help} dict-build
```

## `mlnorm dict-verify`

Check the build provenance and mapping distribution of dictionary artifacts.
Exits with status 1 if any artifact fails.

```console
$ mlnorm dict-verify dicts --strict --require-eval-independent
```

```{mlnorm-help} dict-verify
```

## `mlnorm evaluate`

Score one prediction `.norm` file against a gold `.norm` file. See
[](../guides/evaluation.md).

```console
$ mlnorm evaluate --gold test.norm --pred pred.norm --json
```

```{mlnorm-help} evaluate
```

## `mlnorm compare`

Score several prediction files against one gold file and print a table.
Labels are given as `LABEL:PATH`; use labels of at least two characters.

```console
$ mlnorm compare --gold test.norm --pred mfr:pred_mfr.norm ufal:pred_ufal.norm
```

```{mlnorm-help} compare
```

## `mlnorm download`

Download the pinned default UFAL checkpoints (and the base tokenizer) into the
cache, for offline use later.

```console
$ mlnorm download --backend ufal --lang de en
```

- `--backend ufal` is the supported use. Without `--lang`, all twelve default
  checkpoints are downloaded. `id`, `vi`, `ja`, `ko`, `th` are not downloaded by
  this command.
- `--resource NAME` and `--all` (managed data resources) are **not provided in
  0.1**: the command downloads nothing and exits with status 1.

```{mlnorm-help} download
```

## `mlnorm resources`

`resources list`
: Show installed resources (`--json`).

`resources verify`
: Check installed copies: `--backend ufal [--lang ...]`, `--resource NAME` or
  `--all`. Exits with 0 only when every entry is `verified`. A cached UFAL
  checkpoint is reported as `unverified` and the command exits with 1; see
  [](../guides/resources.md#what-resources-verify-reports).

`resources lock`
: Write `mlnorm-lock.json` with the pinned revisions.

```console
$ mlnorm resources verify --backend ufal --lang de en
```

```{mlnorm-help} resources list
```

```{mlnorm-help} resources verify
```

```{mlnorm-help} resources lock
```

## `mlnorm mfr-build`

Count `.norm` files into MFR lookup tables (`mfr_<lang>.json`) in the older
table format, which the MFR backend can also read (`table_paths`, `table_dir`).
This command is not described in the 0.1.2 README; use
[`dict-build`](#mlnorm-dict-build) for new dictionaries.

```{mlnorm-help} mfr-build
```
