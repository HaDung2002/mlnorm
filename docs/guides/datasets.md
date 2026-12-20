# Files and dataset directories

MLNorm has three ways to process files:

| Command | Python | Input | Path |
|---|---|---|---|
| `mlnorm normalize --input FILE` | {py:meth}`~mlnorm.Normalizer.normalize_batch` on the lines yourself | One text per line | Raw text |
| `mlnorm normalize-tokens` | {py:func}`~mlnorm.normalize_tokens_file`, {py:func}`~mlnorm.normalize_tokens_dir` | `.tokens.jsonl` files | Token slots |
| `mlnorm normalize-dataset` | {py:func}`~mlnorm.normalize_dataset` | A directory of text, CSV or CoNLL-U files | Raw text, or token slots for CoNLL-U with `--token-level` |

All of them need `--lang` and `--backend` (Python: a configured
{py:class}`~mlnorm.Normalizer`).

## Dataset directories

`mlnorm normalize-dataset` normalizes every file of the chosen format in a
directory tree and writes the results under the output directory with the same
layout and the same file names.

```{literalinclude} ../examples/08-normalize-dataset.sh
:language: bash
```

```{literalinclude} ../examples/expected/08-normalize-dataset.out
:language: text
```

The same from Python:

```{literalinclude} ../examples/09-dataset.py
:language: python
```

```{literalinclude} ../examples/expected/09-dataset.out
:language: text
```

### Formats

`--file-format` (Python: `file_format`) chooses the files and what is normalized:

| Format | Files | What is normalized | Output encoding |
|---|---|---|---|
| `text` | `*.txt` | Each line, as raw text | UTF-8 **without** a byte order mark |
| `csv` | `*.csv` | The column named by `--text-field` (default `text`), as raw text; other columns are kept | UTF-8 **with** a byte order mark |
| `conllu` | `*.conllu` | The `# text =` line of each sentence, as raw text; token rows are left unchanged | UTF-8 **with** a byte order mark |
| `conllu` with `--token-level` | `*.conllu` | The FORM column, as token slots; the `# text =` line is rebuilt afterwards | UTF-8 **with** a byte order mark |
| `vlsp-txt` | — | **Experimental**, not documented here | — |

Text output has no byte order mark whether or not the input had one. If a tool
downstream does not expect a BOM in CSV or CoNLL-U files, read them with an
encoding that removes it (in Python, `encoding="utf-8-sig"`).

### Options

- `--split-sentences` splits long text into sentences at `.`, `!` and `?` before
  normalization and joins the results back, which keeps each model input short.
- `--save-alignment` writes a token-level `<name>.alignment.jsonl` file next to
  each output file, with the per-token decisions before text reconstruction.
- Blank text lines and empty CSV cells are written back unchanged.

## Pre-tokenized directories

`mlnorm normalize-tokens --input-dir DIR --output-dir OUT` processes every
`*.tokens.jsonl` file under `DIR` (change the pattern with `--glob`) and mirrors
the layout under `OUT`. The token-slot contract of
[](input-output.md#token-slots) applies to each file.

- A missing input directory is an error. A directory where the pattern matches
  nothing is an error too, unless you pass `--on-no-match warn`.
- Input and output trees may not overlap, and no output may be written over an
  input file.
- Checkpoints (`--checkpoint`, `--resume-checkpoint`) work in single-file mode
  only.

## Run manifests

`normalize`, `normalize-tokens` and `evaluate` accept `--manifest FILE`, which
writes a JSON record of the run: the MLNorm version, the command and options,
the resources used (for MFR, the dictionary and its SHA-256), and per-file
counts; the exact content depends on the command. The `--backend-config` content is recorded without credentials.
