# Quickstart

This first run uses the **MFR** backend. It needs no network access, no model
and no data of your own: you create a tiny annotated file, build a dictionary
from it and normalize with it.

You need MLNorm with the `yaml` extra, because the command line reads backend
settings from a YAML file:

```console
$ python -m pip install 'mlnorm-kit[yaml]'
```

Work in a new, empty directory.

## 1. Build a dictionary

The MFR backend looks tokens up in a normalization dictionary. MLNorm ships
none, so you build one from annotated data in the **MultiLexNorm format**: one
`raw<TAB>normalized` pair per line and a blank line between sentences.

```{literalinclude} examples/01-quickstart-build.sh
:language: bash
```

`dict-build` reports what it built, and `dict-verify --strict` checks the
artifact's build provenance:

```{literalinclude} examples/expected/01-quickstart-build.out
:language: text
```

`dicts/en.normdict.json` now maps `u` → `you`, `r` → `are` and
`wanna` → `want to`. (The command also logs progress to standard error; it is
left out here.)

## 2. Normalize from Python

```{literalinclude} examples/02-quickstart.py
:language: python
```

Output:

```{literalinclude} examples/expected/02-quickstart.out
:language: text
```

What happened:

- {py:class}`~mlnorm.Normalizer` names the language (`"en"`) and the backend
  (`"mfr"`). Both are required. `backend_config` is passed to the backend; here
  it points MFR at the dictionary.
- {py:meth}`~mlnorm.Normalizer.normalize` tokenized the string, looked every
  token up, and rebuilt the text from the results. Punctuation and spacing are
  rebuilt around the new tokens.
- {py:meth}`result.edits() <mlnorm.NormalizationResult.edits>` lists only the
  tokens that changed. `op` says how: `SUB` replaced a token, `SPLIT` expanded
  one token into several words.

The backend is created on the first call and reused by later calls on the same
`Normalizer`.

## 3. Normalize from the command line

```{literalinclude} examples/03-quickstart-cli.sh
:language: bash
```

```{literalinclude} examples/expected/03-quickstart-cli.out
:language: text
```

`mlnorm normalize` reads one text per line and writes one normalized line per
input line, to standard output unless you pass `--output`. `normdict_dir` makes
the backend load `<lang>.normdict.json` from that directory.

## 4. Pre-tokenized data

If your data is already tokenized, pass the tokens instead of text. Each input
token gets exactly one output, in the same slot:

```{literalinclude} examples/05-normalize-tokens.sh
:language: bash
```

```{literalinclude} examples/expected/05-normalize-tokens.out
:language: text
```

The expansion `want to` stays in its slot, and the extra field `source` is kept.
See [](guides/input-output.md) for the whole contract.

## Where next

- Use your real data: [build a dictionary](guides/mfr.md) from your annotated
  `.norm` files, or switch to the [UFAL](guides/ufal.md) or [LLM](guides/llm.md)
  backend.
- Process whole directories: [](guides/datasets.md).
- Score the output against gold data: [](guides/evaluation.md).

:::{admonition} When you need more than this example
:class: tip

- **UFAL** downloads a checkpoint from the Hugging Face Hub on first use and
  needs the `ufal` extra (PyTorch). For `ja`, `ko` and `th` you also declare the
  checkpoint's convention.
- **LLM** needs the `llm` extra, a model, an endpoint, an API key where the
  endpoint requires one, and the model's token limits. Paid APIs bill every
  request.
- A **dictionary for real use** has to be built from annotated data that you
  are allowed to use; MLNorm 0.1 provides none.
:::
