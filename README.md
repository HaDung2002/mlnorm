# MLNorm — Multilingual Lexical Normalization Toolkit

MLNorm turns noisy user-generated text into its normalized form — for example `u r late` → `you are late` — for 17 language varieties. One Python API and one command-line tool (`mlnorm`) put three normalization backends behind the same tokenization, reconstruction and evaluation:

- **MFR** — dictionary lookup (most frequent replacement) with a dictionary you build from annotated data;
- **UFAL** — ByT5 sequence-to-sequence models (the ÚFAL MultiLexNorm 2021 checkpoints, plus MLNorm's own checkpoints for five more languages);
- **LLM** — a large language model behind an OpenAI-compatible API, answering one normalization per token slot.

MLNorm normalizes raw text (a string, a batch, or a file with one text per line) as well as pre-tokenized data, where every input token gets exactly one output and record identity and order are kept. It can also score predictions against gold annotations.

This README describes MLNorm 0.1.2 ([Changes in 0.1.2](#changes-in-012)). The distribution is named `mlnorm-kit`; the Python package you import and the command you run are both `mlnorm` ([Installation](#installation)).

[Documentation](https://hadung2002.github.io/mlnorm/)

## Contents

- [What 0.1 supports](#what-01-supports)
- [Installation](#installation)
- [Quick start (offline, MFR)](#quick-start-offline-mfr)
- [Raw text and pre-tokenized input](#raw-text-and-pre-tokenized-input)
- [Backends](#backends): [MFR](#mfr) · [UFAL](#ufal) · [LLM](#llm)
- [Evaluation](#evaluation)
- [Network access and resources](#network-access-and-resources)
- [Known limitations](#known-limitations)
- [Changes in 0.1.2](#changes-in-012) · [Changes in 0.1.1](#changes-in-011)
- [Notes for users of pre-release versions](#notes-for-users-of-pre-release-versions)
- [Building dictionaries from a checkout (maintainers)](#building-dictionaries-from-a-checkout-maintainers)
- [Running tests](#running-tests)
- [Credits](#credits)
- [License](#license) · [Third-party resources](#third-party-resources)

## What 0.1 supports

| Backend | Status in 0.1 | Languages | What you provide |
|---|---|---|---|
| MFR | Supported | All 17 profiles | A normalization dictionary you build with `mlnorm dict-build` (none is shipped) |
| UFAL | Supported | All 17 profiles: twelve by default, `id`, `vi`, `ja`, `ko`, `th` with explicit configuration ([UFAL](#ufal)) | The `ufal` extra; checkpoints are downloaded from the Hugging Face Hub |
| LLM | Supported in **token mode** with the `openai` and `local` (OpenAI-compatible) providers | All 17 profiles | The `llm` extra, a model, an endpoint, an API key if needed, and the model's token limits |

The 17 profiles are 15 languages and two code-switched varieties. For every backend, support also depends on the kind of input ([Raw text and pre-tokenized input](#raw-text-and-pre-tokenized-input)):

| Input | `ja`, `ko`, `th` | The other 14 profiles |
|---|---|---|
| Token slots (pre-tokenized) | Supported | Supported |
| Raw text | Experimental: the segmentation has not been verified | Supported |

Support means that a profile works as documented, not that its output is equally good. Quality differs between languages, backends and models, and has not been reviewed by hand for each language ([Known limitations](#known-limitations)).

Every normalization names its language and its backend: there is no default backend and, unless you opt into detection, no language guessing.

### Language profiles

A profile sets the tokenizer and casing for a language and names its UFAL checkpoint. MFR and LLM use the same profiles for tokenization.

| Code | Language | Tokenizer | Lowercase | UFAL checkpoint | UFAL in 0.1 |
|------|----------|-----------|-----------|-----------------|-------------|
| en | English | whitespace_social | Yes | `ufal/byt5-small-multilexnorm2021-en` | Default |
| es | Spanish | whitespace_social | Yes | `ufal/byt5-small-multilexnorm2021-es` | Default |
| hr | Croatian | whitespace_social | Yes | `ufal/byt5-small-multilexnorm2021-hr` | Default |
| da | Danish | whitespace_social | No | `ufal/byt5-small-multilexnorm2021-da` | Default |
| de | German | whitespace_social | No | `ufal/byt5-small-multilexnorm2021-de` | Default |
| it | Italian | whitespace_social | No | `ufal/byt5-small-multilexnorm2021-it` | Default |
| nl | Dutch | whitespace_social | No | `ufal/byt5-small-multilexnorm2021-nl` | Default |
| sl | Slovenian | whitespace_social | Yes | `ufal/byt5-small-multilexnorm2021-sl` | Default |
| sr | Serbian | whitespace_social | Yes | `ufal/byt5-small-multilexnorm2021-sr` | Default |
| tr | Turkish | whitespace_social | No | `ufal/byt5-small-multilexnorm2021-tr` | Default |
| iden | Indonesian-English | whitespace_social | Yes | `ufal/byt5-small-multilexnorm2021-iden` | Default |
| trde | Turkish-German | whitespace_social | Yes | `ufal/byt5-small-multilexnorm2021-trde` | Default |
| id | Indonesian | whitespace_social | No | [`hadung1802/ufal-id`](https://huggingface.co/hadung1802/ufal-id) | Select the checkpoint |
| vi | Vietnamese | whitespace_social | No | [`hadung1802/ufal-vi`](https://huggingface.co/hadung1802/ufal-vi) | Select the checkpoint |
| ja | Japanese | ja_sudachi | No | [`hadung1802/ufal-ja`](https://huggingface.co/hadung1802/ufal-ja) | Select the checkpoint and declare its convention |
| ko | Korean | ko_eojeol | No | [`hadung1802/ufal-ko`](https://huggingface.co/hadung1802/ufal-ko) | Select the checkpoint and declare its convention |
| th | Thai | thai_newmm | No | [`hadung1802/ufal-th`](https://huggingface.co/hadung1802/ufal-th) | Select the checkpoint and declare its convention |

`iden` and `trde` are code-switched varieties: choose them explicitly, since nothing detects code-switching for you. Raw text in Japanese, Korean and Thai is experimental; for Japanese and Thai it also needs a segmenter extra (`japanese` or `japanese-sudachi`, `thai`). Pre-tokenized input needs no segmenter.

### Experimental

Available, but not yet settled or validated:
- **raw-text input in Japanese, Korean and Thai** (`ja`, `ko`, `th`) with any backend, because the segmentation has not been verified ([Known limitations](#known-limitations)); token slots in these languages are supported;
- **`scoring: slot_logprobs`** of the LLM backend, except with the one configuration it was checked with ([Scores](#scores));
- the **cascade** backend, which chains backends by confidence thresholds that are not calibrated across backends;
- language detection with `lang="auto"` / `--lang auto` (`auto` extra), which is unreliable on short, noisy or code-switched text;
- `--enhance`, `--merge-repair` and `--casing restore` (Python: `enhance=`, `merge_repair=`, `casing="restore"`);
- third-party backend plugins (entry-point group `mlnorm.backends`);
- the `vlsp-txt` format of `normalize-dataset`.

### Not supported in 0.1

These remain in the code but are outside the supported scope of this release:
- **LLM string mode and document context.** This covers `mode: string`, `--document`, `Normalizer.normalize_document` and `Normalizer.document_session`. When a request fails or a guard rejects its output, string mode falls back to another backend or to the unchanged input. Only a log message records this; the result itself does not mark the fallback.
- **The `anthropic` and `huggingface` LLM providers and the `llm-huggingface` extra.** They have not been verified against the real SDKs.
- **Dictionary validation in the UFAL backend.** This covers `--dict-validation`, `--dict-path`, `--freq-path`, `--lambda-freq` and `--oov-penalty`.
- **Downloading managed data resources** (`mlnorm download --resource`/`--all`). See [Network access and resources](#network-access-and-resources).
- **A public API for bulk UFAL processing.** For large files, use `mlnorm normalize-tokens` with `--checkpoint`.
- **Russian, and Windows.**

## Installation

MLNorm 0.1 supports **Linux** with **Python 3.10–3.12**. macOS and Python 3.13 are untested; Windows is not supported (run checkpoints rely on POSIX file locking).

Install the distribution `mlnorm-kit` with the extras for the backend you use:

```bash
python -m pip install 'mlnorm-kit[yaml]'         # MFR, with YAML files for the command line
python -m pip install 'mlnorm-kit[ufal,yaml]'    # UFAL; for a CPU-only machine, see below
python -m pip install 'mlnorm-kit[llm]'          # LLM; includes YAML support
```

`python -m pip install mlnorm-kit` installs the core package alone. It is enough for MFR from Python. The command line reads backend settings from a YAML file, which needs the `yaml` or `llm` extra.

To install from the source repository instead:

```bash
git clone https://github.com/HaDung2002/mlnorm.git
cd mlnorm
python -m pip install '.[yaml]'     # or other extras, as above
```

Or from a wheel file:

```bash
python -m pip install './mlnorm_kit-0.1.2-py3-none-any.whl[yaml]'
```

The core package depends only on `huggingface_hub`. Extras:

| Extra | Adds | Status |
|-------|------|--------|
| `ufal` | UFAL backend (PyTorch, Transformers, safetensors) | Supported |
| `llm` | LLM backend for OpenAI-compatible APIs (OpenAI SDK), with PyYAML for `--backend-config` | Supported |
| `yaml` | PyYAML for `--backend-config` and `dict-build --config` without an LLM extra | Supported |
| `eval` | sacrebleu, for chrF in `evaluate --mode string` | Supported |
| `thai`, `japanese`, `japanese-sudachi` | Segmenters for raw Thai and Japanese text; token slots do not need them | Experimental; see [Known limitations](#known-limitations) |
| `auto` | langdetect, for `lang="auto"` | Experimental |
| `llm-huggingface` | In-process Hugging Face models for the LLM backend | Not supported in 0.1 |
| `all` | `ufal`, `llm`, `auto`, `thai`, `japanese`, plus accelerate | — |
| `dev` | pytest, pytest-cov, jsonschema, sacrebleu (for running the tests) | — |

On Linux, the default PyTorch build from PyPI includes CUDA libraries and is large. If you do not need a GPU, install the CPU-only build from the PyTorch index before the `ufal` extra:

```bash
python -m pip install --upgrade pip    # older versions, such as 23.0.1, can fail on this index
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'mlnorm-kit[ufal,yaml]'
```

`Normalizer.check_requirements()` names any missing extra before work starts; `mlnorm normalize` runs it automatically. The message names the extra with its distribution, for example `pip install mlnorm-kit[llm]`. If you installed from a checkout or a wheel file, install the same extra from there (`'.[llm]'`).

### Versions tested

The ranges in `pyproject.toml` are lower bounds, not a list of tested versions. The checks in this section were made on 0.1.0; 0.1.1 changes only how a file in the Hugging Face cache is recognized by `mlnorm resources verify` and by the lookup of installed data resources ([Changes in 0.1.1](#changes-in-011)), and 0.1.2 changes the LLM backend and `cascade`, not how MFR and UFAL normalize ([Changes in 0.1.2](#changes-in-012)). The new LLM scores were checked separately ([Scores](#scores)). As of December 14, 2026, `mlnorm-kit` 0.1.0 built from commit `8c3f08f` has been checked in the following Linux environments:

| Package | Local CI: offline tests and wheel/sdist quickstarts | Installed-package smoke: wheel from TestPyPI |
|---------|--------------------------------------------------|---------------------------------------------|
| Python | 3.10, 3.11, 3.12 | 3.10.22, in a separate Conda environment |
| huggingface_hub | 2.7.0 | 2.7.0 |
| PyYAML | 6.0.4 | 6.0.4 |
| torch | 2.14.1+cpu (Python 3.10); 2.15.0+cpu (Python 3.11–3.12) | 2.14.1+cpu |
| transformers | 5.20.2 (Python 3.10); 5.27.1 (Python 3.11–3.12) | 5.20.2 |
| openai | 3.68.0 | 3.68.0 |

Local CI passed all 13 jobs: six core/extras test jobs, one build job, and six wheel/sdist installation jobs. Tests and quickstarts run offline without downloading model weights or making paid API requests. The same 13 jobs also passed on GitHub Actions for commit `30672c0`, which differs from `8c3f08f` only in this README; the dependency versions in the table are those of the local run.

CI starts from an empty cache, so it skips the seven tests that need the real ByT5 tokenizers. They passed separately on Python 3.10 and 3.12 with the versions above.

The TestPyPI installation was exercised outside the source checkout: MFR text, batch and token-slot APIs and the text CLI; dictionary building/verification; CSV and CoNLL-U dataset I/O; UFAL's English text and token-slot CLIs on CPU with a cached checkpoint; and OpenAI `gpt-6-luna` through the token-slot CLI and text/batch Python API, both using token mode. `evaluate` and `compare` were also checked with small synthetic oracle-mode fixtures, and the conversion script in [Evaluation](#evaluation) with a two-sentence MFR example. The five fine-tuned checkpoints (`id`, `vi`, `ja`, `ko`, `th`) were run through the token-slot CLI on CPU: on 15 sentences (824 slots), the output was identical to that of earlier reference runs. These checks show that the installed package works on small samples. They do not establish output quality for any language, and they do not cover raw-text segmentation for `ja`, `ko` and `th`.

Earlier evaluation/development runs on previous commits used torch 2.6.0, transformers 4.51.3/5.9.0, openai 2.41.1, huggingface_hub 0.36.2 and PyYAML 6.0.3. Those historical results are separate from the package checks above. Other versions or combinations within the declared bounds have not all been tested.

## Quick start (offline, MFR)

The MFR backend needs no network access and no model. The command-line examples read a YAML file, so install the `yaml` extra first (`python -m pip install 'mlnorm-kit[yaml]'`). Build a small dictionary from annotated data in the MultiLexNorm format — one `raw<TAB>normalized` pair per line, a blank line between sentences — and normalize with it:

```bash
printf 'u\tyou\nr\tare\nlate\tlate\n\nwanna\twant to\ngo\tgo\n\n' > train.norm
mlnorm dict-build --lang en --sources multilexnorm --train train.norm \
    --observation-policy context_free_v1 --output dicts/en.normdict.json
mlnorm dict-verify dicts --strict
```

### Python

```python
from mlnorm import Normalizer

nz = Normalizer(lang="en", backend="mfr",
                backend_config={"normdict_paths": {"en": "dicts/en.normdict.json"}})
result = nz.normalize("u r late, wanna go?")
print(result.text)                   # you are late, want to go?
for tok in result.edits():           # only the tokens that changed
    print(tok.raw, "->", tok.output, tok.op.value)
# u -> you SUB
# r -> are SUB
# wanna -> want to SPLIT
```

### Command line

```bash
printf 'normdict_dir: dicts\n' > mfr.yaml
printf 'u r late\nwanna go?\n' > posts.txt
mlnorm normalize --lang en --backend mfr --backend-config mfr.yaml --input posts.txt
# you are late
# want to go?
```

`--backend-config` reads YAML through PyYAML. The `llm` and `yaml` extras install it; `huggingface_hub` currently installs it too. Run `mlnorm --help` for the list of commands, and `mlnorm <command> --help` for their options.

## Raw text and pre-tokenized input

MLNorm accepts two kinds of input, and they behave differently.

| | Raw text | Pre-tokenized |
|---|---|---|
| Python | `Normalizer.normalize`, `Normalizer.normalize_batch` | `Normalizer.normalize_tokens`, `mlnorm.normalize_tokens_file`, `mlnorm.normalize_tokens_dir` |
| CLI | `mlnorm normalize`; `mlnorm normalize-dataset` | `mlnorm normalize-tokens`; `mlnorm normalize-dataset --token-level` (CoNLL-U) |
| Tokenization | The profile's tokenizer or segmenter splits the text, and the output text is rebuilt from the normalized tokens | Your tokens are used as they are: nothing is re-tokenized |
| Result | Normalized text, optionally with per-token details and character alignment | One output per input token |

Choose pre-tokenized input when your data is already tokenized, for example to score against gold annotations. Backends were trained on, or build dictionaries from, data tokenized in a particular way, so tokens that follow the same convention give the best results.

### Raw text

```python
results = nz.normalize_batch(["u r late", "wanna go?"])   # one backend call for the batch
print([r.text for r in results])                         # ['you are late', 'want to go?']
```

`mlnorm normalize --input FILE` reads one text per line and writes one normalized line per input line; blank lines are kept. Without `--output` it writes to standard output. `--format jsonl` writes one JSON object for each non-blank input line, with `text`, `lang`, `text_source` and, when backends report it, a `provenance` count; a blank input line stays a blank output line, so line numbers still match the input. Adding `--alignment` includes per-token details (`raw`, `output`, `op`, `score`, `backend`, `candidate_source`, `abstained`) and character spans. With the LLM setting `scoring: slot_logprobs` it also includes `score_kind` ([Scores](#scores)).

With `--output FILE`, the result goes to a temporary file in the same directory, which replaces `FILE` once the whole result has been written. An error in processing or writing, or Ctrl-C, before the replacement leaves `FILE` as it was, also if it is the input file. Existing contents remain visible until the replacement. `--manifest` is written after it: an error there does not restore the previous `FILE`. Standard output, devices and pipes are written directly and do not have this protection.

### Pre-tokenized: token slots

Input is JSON Lines: one sentence per line, with a `tokens` list of strings and, normally, an integer `sentence_idx`. With the dictionary and `mfr.yaml` from the quick start:

```bash
cat > posts.tokens.jsonl <<'EOF'
{"sentence_idx": 0, "tokens": ["u", "r", "late"]}
{"sentence_idx": 1, "tokens": ["wanna", "go", "?"]}
EOF
mlnorm normalize-tokens --lang en --backend mfr --backend-config mfr.yaml \
    --input posts.tokens.jsonl --output posts.norm.jsonl --require-ids
cat posts.norm.jsonl
# {"sentence_idx": 0, "tokens": ["you", "are", "late"]}
# {"sentence_idx": 1, "tokens": ["want to", "go", "?"]}
```

The token-slot contract:

- Each output record is its input record with `tokens` replaced by the normalized tokens; other fields are kept.
- Output records follow input order. A `sentence_idx` that is duplicated or goes backwards is an error; `--order sentence-idx` sorts on purpose instead.
- The number and order of slots never change. An expansion stays in its slot (`"wanna"` → `"want to"`), and a deletion is an empty string `""` in its slot.
- `--require-ids` refuses records without their own `sentence_idx`. Without it, missing ids are numbered from the record position.
- A slot that a backend could not answer fails the run; it is not silently filled with a copy of the input. The UFAL option `generation_failures: record` is the one exception. With it, a slot whose generation failed keeps its raw token, and the record gets a `slot_status` field marking the slot (see [Evaluation](#evaluation)).

The output file is written only when the whole input succeeds. For long runs, `--checkpoint NEW_FILE` records each finished batch; after a failure, rerun with `--resume-checkpoint OLD_FILE --checkpoint NEW_FILE` to continue without repeating the finished batches. `--input-dir`/`--output-dir` process every `*.tokens.jsonl` file of a directory tree (`--glob` changes the pattern). `--manifest FILE` writes a JSON record of the run, without credentials.

From Python:

```python
normalized, alignment = nz.normalize_tokens([["u", "r", "late"], ["wanna", "go", "?"]])
print(normalized)   # [['you', 'are', 'late'], ['want to', 'go', '?']]

from mlnorm import normalize_tokens_file
normalize_tokens_file(nz, "posts.tokens.jsonl", "posts.norm.jsonl", require_ids=True)
```

### Dataset directories

`mlnorm normalize-dataset` normalizes every file of the chosen format in a directory tree and writes the results under the output directory with the same layout. Like the other normalization commands, it needs `--lang` and `--backend`. With the dictionary and `mfr.yaml` from the quick start:

```bash
mkdir -p corpus && printf 'u r late\nwanna go?\n' > corpus/posts.txt
mlnorm normalize-dataset --lang en --backend mfr --backend-config mfr.yaml \
    --input-dir corpus --output-dir corpus-norm --file-format text
cat corpus-norm/posts.txt
# you are late
# want to go?
```

Formats (`--file-format`):

- `text` — `*.txt` files, one text per line (raw-text path);
- `csv` — the column named by `--text-field` (default `text`; raw-text path);
- `conllu` — the `# text =` lines (raw-text path), or with `--token-level` the FORM column as token slots, rebuilding `# text` afterwards;
- `vlsp-txt` — experimental.

Text output is plain UTF-8 without a byte order mark, whether or not the input had one. CSV and CoNLL-U output are written in UTF-8 with a byte order mark.

## Backends

### MFR

Most-frequent-replacement lookup in a normalization dictionary (`*.normdict.json`). MLNorm 0.1 ships no dictionary and downloads none. Build your own from annotated `.norm` data with `mlnorm dict-build`, as in the [quick start](#quick-start-offline-mfr), and point the backend at it with one of these settings:

- `normdict_paths` — a file per language;
- `normdict_dir` — a directory holding `<lang>.normdict.json` files.

Without a dictionary the backend stops with a message naming these settings. A dictionary you already installed under `MLNORM_RESOURCES_DIR` or in the Hugging Face cache is still used.

`dict-build` takes its sources as flags:
- `--train` or `--data-dir` for annotated data;
- `--wortschatz-dir`, `--hunspell-dir`, `--user-lexicon`, `--llm-dict-dir` for vocabulary;
- `--config` for a YAML recipe.

By default it uses only the `train` and `dev` splits.

**Evaluating with MFR.** A dictionary built from the split you evaluate on scores its own labels. For an independent MultiLexNorm(++) test score, build from train/dev only (the default), check the dictionary with `mlnorm dict-verify --strict --require-eval-independent`, and select each file with `normdict_paths` together with `require_eval_independence: true`.

### UFAL

ByT5 checkpoints at pinned revisions (`ufal` extra). The backend runs on CPU or GPU (`device`, CLI `--device cpu|cuda`; batch size via `batch_size` or `--batch-size`).

**Twelve default checkpoints.** For `da de en es hr it nl sl sr tr iden trde`, the profile's ÚFAL checkpoint is used without further configuration:

```python
nz = Normalizer(lang="de", backend="ufal")
```

Checkpoints are downloaded from the Hugging Face Hub on first use and cached. To work offline afterwards, fetch them first:

```bash
mlnorm download --backend ufal --lang de en    # without --lang: all twelve
```

**`id` and `vi`.** MLNorm declares the input/output convention of these checkpoints, but you select them explicitly:

```python
nz = Normalizer(lang="vi", backend="ufal", model_map={"vi": "hadung1802/ufal-vi"})
```

```bash
mlnorm normalize-tokens --lang vi --backend ufal --model-path hadung1802/ufal-vi \
    --input vi.tokens.jsonl --output vi.norm.jsonl
```

**`ja`, `ko` and `th`.** Select the checkpoint and declare its convention for the pinned revision in the backend configuration. The command line needs the `yaml` extra to read this file:

```yaml
# ufal-ja.yaml — for ko or th, use that checkpoint and its revision (table below)
compatibility_map:
  hadung1802/ufal-ja:
    revision: 187d13482f876be31cff1e75c8d34de0a0749e3e
    whitespace: spaced
    target_format: plain
    sentinel_id_0_model: 259
```

```bash
mlnorm normalize-tokens --lang ja --backend ufal --model-path hadung1802/ufal-ja \
    --backend-config ufal-ja.yaml --input ja.tokens.jsonl --output ja.norm.jsonl
```

In Python, pass the same mapping as `backend_config={"compatibility_map": {...}}` together with `model_map={"ja": "hadung1802/ufal-ja"}`.

| Checkpoint | Revision |
|------------|----------|
| `hadung1802/ufal-ja` | `187d13482f876be31cff1e75c8d34de0a0749e3e` |
| `hadung1802/ufal-ko` | `522e5dc46a8d82fd93498a39af67bccd2a259991` |
| `hadung1802/ufal-th` | `3bd67b5e7456c5aa95172aae8eac3b008fe7f513` |

All five checkpoints use the convention `whitespace: spaced`, `target_format: plain`, `sentinel_id_0_model: 259`. Licensing information for these checkpoints will be published later. `mlnorm download --backend ufal` does not fetch them yet: they are downloaded on their first use under the default network policy (`auto`). Run them once with network access before you work offline.

**Long inputs.** By default each sentence is encoded whole. Above the profile's encoder length this logs a warning, and memory grows with the square of the length. To split an over-long sentence into one bounded window per token instead, set `context_policy: bounded_target_window_v1` together with `max_encoded_length`. The limit is counted in ByT5 input IDs, about one per UTF-8 byte. The MLNorm evaluation runs used 200 for `id`, 256 for `vi`, 384 for `ja` and `ko`, and 648 for `th`.

**Conventions.** A checkpoint runs only with the convention declared for its exact revision: how whitespace sits around the input's sentinel tokens, the target format, and the model's `<extra_id_0>` ID. Nothing is inferred from the checkpoint's files. For a checkpoint MLNorm declares none for — a local directory given through `model_map`, or another revision — state it in `compatibility_map`. Give all three fields, plus the full commit SHA as `revision` for a Hub checkpoint; a branch or tag such as `main` is refused. A declaration that contradicts a shipped one is refused unless `allow_convention_override: true` is set, which the run manifest records.

### LLM

The LLM backend (`llm` extra) supports **token mode**: the model answers each token slot by its address, and a run with unanswered slots fails instead of copying them. It works with raw text too: `normalize` tokenizes first, then asks for each token. The CLI reads LLM settings only from a YAML file given with `--backend-config`; the Python API takes the same keys as `backend_config`.

**Required settings:**
- `provider` — `openai` or `local`;
- `model`;
- the model's limits, `context_window_tokens` and `max_output_tokens`. They are checked before any input is read; set them to what your endpoint actually serves.

**A local OpenAI-compatible server**, here Ollama. The settings are those of a verified configuration with a Qwen2.5 7B Instruct model served with an 8192-token context:

```bash
printf 'FROM qwen2.5:7b-instruct-q4_K_M\nPARAMETER num_ctx 8192\n' > Modelfile
ollama create qwen25-7b:ctx8192 -f Modelfile
```

```yaml
# llm-local.yaml — contains no credential
provider: local
endpoint: http://127.0.0.1:11434/v1   # required for provider: local
model: "qwen25-7b:ctx8192"
context_window_tokens: 8192           # the context the server gives the model (Ollama: num_ctx)
max_output_tokens: 1024
structured_output: json_schema        # opt-in for local servers that accept JSON Schema
scoring: none
seed: null
prompt_overhead_tokens: 128
```

```bash
export OPENAI_API_KEY=ollama   # the OpenAI client needs a key; Ollama ignores its value
mlnorm normalize-tokens --lang en --backend llm --backend-config llm-local.yaml \
    --input posts.tokens.jsonl --output posts.llm.jsonl
```

**The OpenAI API** (`provider: openai`) sends requests to `https://api.openai.com/v1` unless `endpoint` names another server. `OPENAI_BASE_URL` is not read.

```yaml
# llm-openai.yaml
provider: openai
model: <model id>
context_window_tokens: <the model's context window>
max_output_tokens: <the model's output limit>
structured_output: json_schema
scoring: none
```

**API keys.** Provide the key through the provider's environment variable (`OPENAI_API_KEY`) or `api_key_file: <path>`, never in a file you share or commit.
- An `endpoint` that carries credentials, such as `user:password@host` or a query parameter like `api_key=`, is refused.
- Run manifests, `normalize-tokens` checkpoints and LLM traces never record a key.
- If a provider rejects a request, the CLI shows only the error type and HTTP status, never the provider's message.

**Cost and privacy.**
- Every request sends your text to the configured endpoint. With a paid API, each request is billed, including retries and recovery requests.
- `batch_sentences` sets how many sentences share a request; `max_retries` and `recovery_retries` bound the extra calls.
- Try a small sample first.
- Completed responses are cached by default in `.mlnorm_llm_cache.sqlite` in the working directory, so a repeated identical request is answered from the cache instead of the API. The cache holds the model's output. Set `cache: none` to turn it off.

**Network.** Under `MLNORM_NETWORK_POLICY=offline` or `explicit`, only an endpoint whose host is `localhost` or a loopback IP is called. `0.0.0.0` is not a loopback host, so reach a server listening on all interfaces at `http://127.0.0.1:<port>`. A loopback endpoint is always called directly: proxy variables are not used for it, and a redirect fails the call instead of being followed.

**Tracing.** `normalize-tokens --llm-trace-dir NEW_DIR` records every request, raw response and decision of a run, for debugging. The trace holds your text and the model's output, but no credentials.

**Output quality** depends on the model you choose. Passing the structural checks means every slot was answered, not that every answer is right. Review a sample of the output for your language before relying on it.

#### Scores

`scoring` decides what the `score` of a slot is:

| `scoring` | Score of a slot |
|---|---|
| `logprobs` (default) | One number for the whole reply, the same for every slot the reply changed, and at most about 0.731. A slot left unchanged has 1.0. If any token of the reply has no log-probability, a changed slot has the fixed number 0.5 |
| `slot_logprobs` (new in 0.1.2) | One number for each slot, from the tokens of its own answer |
| `none` | No score. A changed slot has the fixed number 0.5, an unchanged one 1.0 |

`slot_logprobs` works in token mode with `provider: openai` or `provider: local`, and needs a server that returns the text and the log-probability of every token.

**What has been checked.** On December 24, 2026, five short sentences were sent to the OpenAI API with `gpt-4o-mini-2024-07-18` and `structured_output: none`. All 25 answers got a score, each score matched a separate calculation from the tokens the API returned, and a second run from the cache gave the same output and scores. Any other configuration is **experimental**: other models, local servers, `structured_output: json_schema` and deletions have not been checked against a real server.

**This model leaves the OpenAI API on January 14, 2027** ([OpenAI's schedule](https://developers.openai.com/api/docs/deprecations)). It is named here, and in the example below, as the configuration checked in December 2026. After that date, choose another model whose endpoint returns log-probabilities. MLNorm gets none from `gpt-6-luna`, the replacement OpenAI lists, and refuses `slot_logprobs` with it.

That check covers the calculation, not the usefulness of the scores. 24 of the 25 were above 0.99, so a threshold may separate very little, and whether a lower score goes with a wrong answer has not been measured.

**How it is calculated.** The score is `exp(S / n)`. `S` is the sum of the log-probabilities of the tokens that cover the answer in the model's JSON reply, quotes included; `n` is the number of those tokens that hold part of the answer itself. One token can hold part of the answer, or its closing quote, together with the JSON punctuation next to it; the whole log-probability of that token is counted.

**Before you use it:**
- It is not the probability that the answer is correct, and it is not calibrated. A wrong answer can have a high score.
- Do not compare scores between models, servers or `structured_output` settings.
- Read `score_kind` before `score`. `slot` is a score from the model. `unavailable` means that there is none, and its 0.0 is only a filler. `convention` is a number fixed by a rule, for a slot that does not use an answer of the model, such as punctuation.
- Choose thresholds again. An unchanged slot has the model's score instead of 1.0, and a slot without a score never meets a threshold, so `abstain_below` puts its input back.

```python
from mlnorm import Normalizer

# May call the OpenAI API; the key is read from OPENAI_API_KEY.
nz = Normalizer("en", backend="llm", backend_config={
    "provider": "openai",
    "model": "gpt-4o-mini-2024-07-18",
    "context_window_tokens": 128000,
    "max_output_tokens": 16384,
    "scoring": "slot_logprobs",
    "cache_path": "slot-scores.sqlite",
})
for token in nz.normalize("u wanna go").tokens:
    if token.score_kind == "unavailable":
        print(token.raw, "->", token.output, "(no score)")
    else:
        print(token.raw, "->", token.output, round(token.score, 3), token.score_kind)
```

**Where to find the scores:**
- `normalize()`: `score` and `score_kind` of each token in `result.tokens`.
- `normalize_tokens()`, and `mlnorm normalize --format jsonl --alignment`: `score_kind` next to `score` in each per-token record.
- `mlnorm normalize-tokens`: **the output file holds no scores.** With `--manifest FILE`, the run manifest counts the slots by kind (`slot_scores`); with `--llm-trace-dir NEW_DIR`, the trace records the score of each slot and how it was made ([example](https://hadung2002.github.io/mlnorm/guides/llm.html#reading-scores-from-a-trace)).

**Cache, errors and resuming.** Replies cached by 0.1.1 or with another `scoring` are not used for `slot_logprobs`, so the first run sends its requests again. The new entries go into a table of their own in the same file, with the log-probability of every token; use a separate `cache_path` if the existing file must not change. A valid reply without any log-probabilities stops the run with an error and is not cached. An interrupted `normalize-tokens` run cannot be resumed with another `scoring`.

## Evaluation

`mlnorm evaluate` scores one prediction file against gold annotations; `mlnorm compare` scores several and prints a table:

```bash
mlnorm evaluate --gold test.norm --pred pred.norm
mlnorm compare --gold test.norm --pred mfr:pred_mfr.norm ufal:pred_ufal.norm
```

**File format.** Both files use the `.norm` format: one `raw<TAB>normalized` line per token, a blank line between sentences. The raw column of the prediction must match the gold file token for token. A gold file without normalization labels is refused.

**Modes and output.**
- The default `--mode oracle` reports token-level LAI, accuracy, ERR, precision, recall and F1.
- `--mode string` compares whole sentences: exact match, CER, and chrF with the `eval` extra.
- `--json` prints the metrics as one JSON document.
- Text is compared exactly as it is in the files. `evaluate` and `compare` apply no case folding and no Unicode normalization, so a composed and a decomposed form of the same character count as different. The LLM backend returns the model's answers in the composed form (NFC).

**From token-slot output.** To score `normalize-tokens` output:
1. Write the gold file's raw tokens as JSONL records, each with its own `sentence_idx`.
2. Run `normalize-tokens --require-ids` on that file.
3. Pair each input token with its output.

Check the pairing before you score:
- Both files must hold the same records, in the same order, with the same number of slots.
- No slot may carry a recorded generation failure. The UFAL backend writes these into a `slot_status` field when configured with `generation_failures: record`. A failed slot holds its raw token, and `evaluate` would count that copy as correct whenever the gold token is unchanged.
- A `slot_status` field must be well formed: `{"version": 1, "values": [...]}` with exactly one value per token, each `ok`, `invalid_utf8` or `incomplete_generation`. A field that does not match is treated as an error, not as "no failures".

The script below stops, without writing `pred.norm`, if any check fails:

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

Rerun the failed sentences, or report them separately, before you score; `evaluate` itself has no notion of a failed slot. It does check that the raw column of `pred.norm` matches the gold file.

**Independence.** A score means little when the system has already seen the evaluated annotations. Typical cases are an MFR dictionary built from the test split, or a dictionary or model built from data that overlaps the evaluated set. For MFR, see [Evaluating with MFR](#mfr).

## Network access and resources

`MLNORM_NETWORK_POLICY` controls network access for model checkpoints:
- `auto` (default) downloads them on first use;
- `explicit` allows only explicit downloads such as `mlnorm download --backend ufal`;
- `offline` never uses the network.

Downloads go to the Hugging Face cache.

**Managed data resources are not provided in 0.1.** The data resources named in the registry (`normdict`, `wortschatz`, `hunspell`, `dict`, `multilexnorm++`) are never downloaded, whatever the policy; `mlnorm download --resource NAME` and `--all` say so and exit with status 1. Pass your own files instead:
- MFR: `normdict_paths` or `normdict_dir`;
- `dict-build`: `--data-dir`/`--train`, `--wortschatz-dir`, `--hunspell-dir`, `--llm-dict-dir`.

A copy already installed (under `MLNORM_RESOURCES_DIR` if set, otherwise in the Hugging Face cache) is still used.

**The `resources` command:**
- `mlnorm resources list` shows what is installed.
- `mlnorm resources verify` checks installed copies. It needs a target: `--backend ufal`, optionally with `--lang`, for checkpoints; `--resource NAME` for one data resource; or `--all`. For example, after `mlnorm download --backend ufal --lang de en`:

  ```bash
  mlnorm resources verify --backend ufal --lang de en
  ```

  This checks that the pinned revisions of those checkpoints, and of the base tokenizer, are in the Hugging Face cache. Each entry is reported as `verified`, `unverified` (present, but there is no hash to compare it with), `missing`, `partial` or `hash_mismatch`. The exit status is 0 only when every entry is `verified`. MLNorm 0.1 records no hashes for UFAL checkpoints, so a checkpoint that is present is reported as `unverified` and the command exits with status 1.

  A checkpoint counts as present when its `config.json` at the pinned revision is in the cache. `unverified` therefore does not mean that the weights were checked: their files are neither hashed nor checked for completeness. In 0.1.0 this command reported a cached checkpoint as `missing`; 0.1.1 fixes that ([Changes in 0.1.1](#changes-in-011)).
- `mlnorm resources lock` writes `mlnorm-lock.json` with the pinned revisions. Lockfile pins must be full commit SHAs.

## Known limitations

- **No manual review per language.** MLNorm 0.1 has had no systematic manual review of its output by speakers of each language, and quality is not equal across languages. Output from one `gpt-6-luna` configuration was screened with automatic checks and compared with annotated data. That screening found content errors, such as words rewritten in another script, and it cannot find every error; it says nothing about other models or settings. Review a sample for your language and data before relying on the output.
- **Raw text in Japanese, Korean and Thai is experimental.** It goes through a segmenter: fugashi/UniDic, falling back to SudachiPy, for `ja`; whitespace (eojeol) for `ko`; PyThaiNLP `newmm` for `th`. Its agreement with the tokenization of the training data has not been verified. Prefer token slots when your data is already tokenized that way.
- **What a resume does not check yet.** A `mlnorm normalize-tokens` checkpoint records the `--backend-config` file as written. An MFR dictionary is recorded by its path, not its content, and a cascade's stages without their defaults or their dictionaries' content. An LLM run started from the Python API does not record the Normalizer options (`bias`, `casing`, `abstain_below`, ...). Keep these unchanged between a failed attempt and its resume, or start a new run. The run manifest records the SHA-256 of each MFR dictionary as it was loaded.
- **Abstention.** `--abstain-below` and `--abstain-margin` (Python: `abstain_below`, `abstain_margin`) keep a token unchanged when the backend's score is low. Scores are on each backend's own scale, so a threshold does not carry over from one backend to another, nor from one `scoring` setting of the LLM backend to another ([Scores](#scores)).

## Changes in 0.1.2

0.1.2 adds an optional setting to the LLM backend and fixes three errors: in the output file of `mlnorm normalize`, in the LLM backend and in the experimental `cascade` backend. Apart from these cases, existing configurations give the same output and scores as 0.1.1, and their LLM caches and `normalize-tokens` checkpoints stay usable.

- **New: a score for each slot.** `scoring: slot_logprobs` gives every slot of the LLM backend a score from the tokens of its own answer, instead of one number for the whole reply. It is off by default, was checked with one OpenAI model, and is experimental with any other configuration ([Scores](#scores)).
- **New: `score_kind`** on the tokens of a result says what the LLM backend's `score` stands for. Files contain it only with the new setting.
- **Fixed: a failed `mlnorm normalize` no longer damages the output file.** In 0.1.1 `--output FILE` was emptied before the first backend call, so a run that failed or was stopped with Ctrl-C left `FILE` empty or incomplete. `FILE` is now replaced only after the whole result has been written ([Raw text](#raw-text)). This changes a few other things:
  - Existing contents of `FILE` remain visible until the replacement. It never shows partial results, and a failed run leaves none.
  - The directory of `FILE` must allow new files. If it does not, the command stops before the first backend call; 0.1.1 could still overwrite an existing file there.
  - Permission bits and symlinks are kept, but `FILE` becomes a new file: its other hard links keep the old content, and its owner and other attributes can differ.
  - A run stopped by SIGTERM, SIGKILL or a crash can leave a temporary file named `.FILE.*.tmp`, where `FILE` may be shortened.
  - `--manifest` is written after the replacement. An error there makes the command fail, but the new output stays in place.
- **Fixed: a token without a log-probability no longer stops the run with a `TypeError`.** This happened with `scoring: logprobs` when a server reported `null` for the log-probability of a token. Such a reply now counts as one without a score: a slot it changed has the fixed number 0.5, and in token mode a run with `abstain_below` stops with an error that says why.
- **Fixed: a `cascade` with a refused configuration keeps refusing it.** In 0.1.1 the first call raised the error, but a second call on the same `Normalizer` could return its input unchanged, or use only some of the stages.
- **Corrected: the threshold advice for an LLM stage** in the documentation of `cascade`. It suggested 0.6–0.9, although the default score never exceeds about 0.731.

## Changes in 0.1.1

0.1.1 is a patch release of 0.1.0. The supported scope, the experimental features and the limitations described above are unchanged.

- **Fixed: `mlnorm resources verify --backend ufal` recognizes a cached checkpoint.** In 0.1.0 it reported a checkpoint cached at its pinned revision as `missing`. 0.1.1 reports it as `unverified` and still exits with status 1, because MLNorm records no hashes for UFAL checkpoints; the weight files are not checked ([The `resources` command](#network-access-and-resources)). The lookup of installed data resources received the same correction; data resources are directories, so which installed copies it finds is unchanged. Normalization was not affected.
- **Clarified in this README:** `mlnorm normalize --format jsonl` turns a blank input line into a blank output line ([Raw text](#raw-text)); `normalize-dataset` writes CSV and CoNLL-U output with a byte order mark and text output without one ([Dataset directories](#dataset-directories)). This behavior is the same as in 0.1.0.

## Notes for users of pre-release versions

These changes affect code, configurations or checkpoints written for development versions of MLNorm:

- **Distribution name.** Earlier builds were installed as `mlnorm`; the distribution is now `mlnorm-kit`. Imports and the `mlnorm` command are unchanged. pip treats the two names as different packages, but both install the same `mlnorm` files, so remove the old one first: `python -m pip uninstall mlnorm`.
- **No default backend.** Earlier versions used UFAL when no backend was named. `Normalizer("en")` becomes `Normalizer("en", backend="ufal")`; CLI commands gain `--backend ufal`.
- **LLM configuration.**
  - `provider` and `model` are required, and token mode is the default.
  - A `normalize-tokens` checkpoint written with a configuration that left out `mode` recorded `mode: string`. To resume it, add `mode: string` to that configuration; `normalize-tokens` still uses the token protocol. Otherwise start a new run with a new checkpoint path.
- **LLM endpoints and credentials.**
  - An `endpoint` with credentials in it is refused.
  - `provider: local` must name its server; the old default was `http://localhost:8000/v1`.
  - `provider: openai` without an endpoint now goes to `https://api.openai.com/v1` instead of localhost.
  - A `normalize-tokens` checkpoint records the endpoint and resumes only with the same one. A checkpoint that recorded a credential cannot be resumed: start a new run, and delete or restrict that checkpoint, since it holds the key.
- **UFAL.**
  - A checkpoint without a declared convention is refused before its weights are loaded.
  - A `compatibility_map` entry must state all three fields.
  - `normalize-tokens` checkpoints written by earlier versions cannot be resumed.
- **Python API checkpoints.** A `normalize_tokens_file` checkpoint for MFR, UFAL or cascade now records the run's configuration, including each MFR dictionary's SHA-256. Older ones (`config: null`) cannot be resumed.
- **`dict-build`.**
  - Flag-given sources default to `--observation-policy context_free_v1`; pass `--observation-policy independent` for the old rules.
  - In a `--config` recipe, a `multilexnorm` source still defaults to `independent`.
  - A `--base` path that does not exist is an error.
  - Without `--sources`, only the sources whose input you give are used.
- **Managed data resources** are no longer downloaded on demand ([Network access and resources](#network-access-and-resources)).

## Building dictionaries from a checkout (maintainers)

Two scripts in the repository prepare general-purpose dictionaries. They are neither installed with the package nor included in its source distribution. Every location is chosen by the caller, and relative paths are resolved from the directory the command runs in.

```bash
# 1. Hunspell word lists into a directory you choose. Each set gets SOURCE.json
#    with the upstream repository and commit. Exit status 1 if any set failed.
bash scripts/download_hunspell.sh --dest work/hunspell        # add --include-ja for ja

# 2. Stage dictionaries with context_free_v1 from data in the MultiLexNorm format.
python scripts/rebuild_normdicts.py \
    --data-dir work/multilexnorm++ \
    --wortschatz-dir work/wortschatz --hunspell-dir work/hunspell \
    --allow-missing-vocab iden,trde \
    --output build/normdict --report build/normdict-report.json

# 3. Verify the staged artifacts.
mlnorm dict-verify build/normdict --strict
```

**Splits.**
- `rebuild_normdicts.py` uses `train,dev` and `context_free_v1` by default, and records the policy and input splits in provenance.
- `--include-test` adds test annotations. Use it only for a dictionary that will not be evaluated on that test set, and only with data whose terms allow it.

**Vocabulary.**
- Each language needs at least one valid word from a given Wortschatz or Hunspell source.
- `--allow-missing-vocab` names the languages that legitimately have none (`iden` and `trde` in MultiLexNorm++).
- A source that was given but cannot be read fails the build.

**Other options.** `--dry-run` builds and reports without writing an artifact. `--compare-to` reports differences from an existing artifact directory.

**Licenses.** `download_hunspell.sh` copies the upstream license and readme files it finds, but does not review them. Check each set's terms before redistributing a dictionary built from it. The Japanese set has no declared license.

## Running tests

The tests live in the repository only; they are not part of the installed package or of its source distribution. From the repository root:

```bash
python -m pip install -e '.[dev,auto,ufal,llm,yaml]' httpx    # some LLM tests import httpx themselves
MLNORM_NETWORK_POLICY=offline HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest tests/
```

**Offline by design.** The suite runs offline, with fake backends, and needs no corpus, checkpoint or installed resource.

**Skipped tests.**
- A test that needs an optional extra is skipped, and the skip reason names the extra to install. Treat such skips as missing evidence, not as passes.
- A few UFAL tests compare against the real pinned ByT5 tokenizers. Without them in the local Hugging Face cache, they are skipped with "tokenizer not available offline".

## Credits

MLNorm is developed by:

- [Ha Dung Nguyen](https://github.com/HaDung2002) — [dungngh@uit.edu.vn](mailto:dungngh@uit.edu.vn)
- [Anh Thi-Hoang Nguyen](https://github.com/AnhHoang0529) — [anhnth@uit.edu.vn](mailto:anhnth@uit.edu.vn)
- Van Kiet Nguyen — [kietnv@uit.edu.vn](mailto:kietnv@uit.edu.vn)

## License

MLNorm is released under the MIT License — see [LICENSE](https://github.com/HaDung2002/mlnorm/blob/main/LICENSE). The MIT License covers MLNorm's own code only. It does not extend to the third-party code, models and data named below, whose terms are set by their owners.

## Third-party resources

MLNorm does not bundle model weights or datasets. The resources below are downloaded from their publishers or provided by you.

| Resource | Used by | Source | License |
|----------|---------|--------|---------|
| ÚFAL MultiLexNorm 2021 ByT5 checkpoints (`ufal/byt5-small-multilexnorm2021-*`, 12 checkpoints) | UFAL backend (default checkpoints) | Hugging Face Hub, published by ÚFAL | Apache-2.0, as declared by their model cards at the pinned revisions. The cards ask users to cite Samuel & Straka (2021). |
| MLNorm fine-tuned checkpoints (`hadung1802/ufal-{id,vi,ja,ko,th}`) | UFAL backend (`id`, `vi`, `ja`, `ko`, `th`) | Hugging Face Hub. Fine-tuned by the MLNorm authors on MultiLexNorm++ training data | Licensing information for these checkpoints will be published later. |
| `google/byt5-small` tokenizer | UFAL backend, only when a checkpoint's own tokenizer files cannot be loaded | Hugging Face Hub | Apache-2.0, as declared by its model card |
| Annotated data, dictionaries and vocabulary lists (e.g. MultiLexNorm, Wortschatz, Hunspell) | MFR dictionaries, evaluation | Provided by you | Their publishers' terms; check them before redistributing anything built from them |
| LLM models | LLM backend | Chosen and accessed by you | The model provider's terms |

Parts of MLNorm's evaluation, postprocessing and UFAL inference code are adapted from the code of the ÚFAL MultiLexNorm 2021 system by David Samuel and Milan Straka ([ufal/multilexnorm2021](https://github.com/ufal/multilexnorm2021)). The Apache-2.0 declaration in the table is for the model checkpoints, not for that code. Python dependencies are installed separately under their own licenses.
