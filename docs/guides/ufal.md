# UFAL backend

**Status: Supported**, all 17 language profiles: twelve by default; `id`, `vi`,
`ja`, `ko` and `th` with explicit configuration.

The UFAL backend runs ByT5 sequence-to-sequence checkpoints at pinned revisions:
the ÚFAL MultiLexNorm 2021 models, and MLNorm's own fine-tuned checkpoints for
five more languages. It needs the `ufal` extra (PyTorch, Transformers,
safetensors) and runs on CPU or GPU.

```console
$ python -m pip install 'mlnorm-kit[ufal,yaml]'
```

See [](../installation.md#cpu-only-pytorch) for a CPU-only PyTorch install.

:::{note}
The examples on this page need the `ufal` extra and a checkpoint, which is
downloaded from the Hugging Face Hub on first use. They were not run when these
pages were built, and no output is shown for them.
:::

## Twelve default checkpoints

For `da`, `de`, `en`, `es`, `hr`, `it`, `nl`, `sl`, `sr`, `tr`, `iden` and
`trde`, the language profile's ÚFAL checkpoint is used without further
configuration:

```python
from mlnorm import Normalizer

nz = Normalizer(lang="de", backend="ufal")
print(nz.normalize("...").text)
```

```console
$ mlnorm normalize --lang de --backend ufal --input posts.txt
```

The checkpoint names are listed in [](../reference/languages.md).

## `id` and `vi`

MLNorm declares the input/output convention of these checkpoints, but you select
them explicitly:

```python
nz = Normalizer(lang="vi", backend="ufal",
                model_map={"vi": "hadung1802/ufal-vi"})
```

```console
$ mlnorm normalize-tokens --lang vi --backend ufal --model-path hadung1802/ufal-vi \
      --input vi.tokens.jsonl --output vi.norm.jsonl
```

## `ja`, `ko` and `th`

Select the checkpoint **and** declare its convention for the pinned revision in
the backend configuration (the command line needs the `yaml` extra to read the
file):

```yaml
# ufal-ja.yaml (for ko or th, use that checkpoint and its revision below)
compatibility_map:
  hadung1802/ufal-ja:
    revision: 187d13482f876be31cff1e75c8d34de0a0749e3e
    whitespace: spaced
    target_format: plain
    sentinel_id_0_model: 259
```

```console
$ mlnorm normalize-tokens --lang ja --backend ufal --model-path hadung1802/ufal-ja \
      --backend-config ufal-ja.yaml --input ja.tokens.jsonl --output ja.norm.jsonl
```

In Python, pass the same mapping as `backend_config`:

```python
nz = Normalizer(
    lang="ja", backend="ufal",
    model_map={"ja": "hadung1802/ufal-ja"},
    backend_config={"compatibility_map": {
        "hadung1802/ufal-ja": {
            "revision": "187d13482f876be31cff1e75c8d34de0a0749e3e",
            "whitespace": "spaced",
            "target_format": "plain",
            "sentinel_id_0_model": 259,
        },
    }},
)
```

| Checkpoint | Revision |
|---|---|
| `hadung1802/ufal-ja` | `187d13482f876be31cff1e75c8d34de0a0749e3e` |
| `hadung1802/ufal-ko` | `522e5dc46a8d82fd93498a39af67bccd2a259991` |
| `hadung1802/ufal-th` | `3bd67b5e7456c5aa95172aae8eac3b008fe7f513` |

All five MLNorm checkpoints (`id`, `vi`, `ja`, `ko`, `th`) use the convention
`whitespace: spaced`, `target_format: plain`, `sentinel_id_0_model: 259`.

Raw text in `ja`, `ko` and `th` is **Experimental**; prefer token slots
(`normalize-tokens`, {py:meth}`~mlnorm.Normalizer.normalize_tokens`) for these
languages.

## Conventions

A checkpoint runs only with the convention declared for its **exact revision**:

- `whitespace`: how whitespace sits around the input's sentinel tokens
  (`spaced` or `legacy`);
- `target_format`: the target format (`plain` or `span`);
- `sentinel_id_0_model`: the model's ID for `<extra_id_0>`.

Nothing is inferred from the checkpoint's files. MLNorm ships declarations for
the twelve ÚFAL checkpoints and for `hadung1802/ufal-id` and
`hadung1802/ufal-vi` at their pinned revisions. For any other checkpoint, such
as a local directory given through `model_map` or another revision, declare the
convention in `compatibility_map`:

- give all three fields;
- for a Hub checkpoint, add `revision` as the **full 40-character commit SHA**:
  a branch or tag such as `main` is refused, because it can move to other weights;
- a declaration that contradicts a shipped one is refused, unless
  `allow_convention_override: true` is set. The run manifest records the
  override. Use it for experiments only.

A checkpoint without a declared convention is refused before its weights are
loaded.

## Checkpoint selection

| You set | Python | CLI |
|---|---|---|
| A different checkpoint for one language | `model_map={"vi": "hadung1802/ufal-vi"}` | `--model-path hadung1802/ufal-vi` |
| A local checkpoint directory | `model_map={"en": "/path/to/checkpoint"}` | `--model-path /path/to/checkpoint` |
| The device | `device="cpu"` or `"cuda"` (auto-detected if unset) | `--device cpu` |
| The inference batch size | `batch_size=32` | `--batch-size 32` |
| Where checkpoints are cached | `cache_dir=...` | (Hugging Face cache) |

`--model-path` applies to the language given with `--lang`.

## Download, cache and offline use

Checkpoints are downloaded from the Hugging Face Hub on first use (network policy
`auto`) and kept in the Hugging Face cache. To work offline afterwards, fetch the
default checkpoints first:

```console
$ mlnorm download --backend ufal --lang de en    # without --lang: all twelve
$ export MLNORM_NETWORK_POLICY=offline
```

- `mlnorm download --backend ufal` does **not** fetch the `id`, `vi`, `ja`, `ko`
  and `th` checkpoints. They are downloaded on their first use under the default
  policy (`auto`); run them once with network access before working offline.
- The base `google/byt5-small` tokenizer is used only when a checkpoint's own
  tokenizer files cannot be loaded.
- [](resources.md) describes `MLNORM_NETWORK_POLICY` and how to check the cache
  with `mlnorm resources verify`.

## Long inputs

By default each sentence is encoded whole. Above the profile's encoder length
this logs a warning, and memory grows with the square of the length. To split an
over-long sentence into one bounded window per token instead, set:

```yaml
context_policy: bounded_target_window_v1
max_encoded_length: 256
```

The limit is counted in ByT5 input IDs, about one per UTF-8 byte. The MLNorm
evaluation runs used 200 for `id`, 256 for `vi`, 384 for `ja` and `ko`, and 648
for `th`.

## Generation failures

In rare cases the model's selected output is not valid UTF-8, or does not finish
within the decoder budget. By default (`generation_failures: fail`) such a slot
fails the run. With `generation_failures: record`, the slot keeps its raw token,
its `candidate_source` is `fallback`, and token-slot output gets a `slot_status`
field marking it. Check that field before scoring
([](evaluation.md#scoring-token-slot-output)).

`normalize-tokens --ufal-trace NEW_FILE` writes every decision on a
model-generated slot to a JSONL trace, for debugging. The trace holds your text
and the model's output.

## Not supported in 0.1

- Dictionary validation of UFAL output: `--dict-validation`, `--dict-path`,
  `--freq-path`, `--lambda-freq`, `--oov-penalty`.
- A public Python API for bulk UFAL processing: for large files, use
  `mlnorm normalize-tokens` with `--checkpoint`.

## Licences

The twelve ÚFAL checkpoints are declared Apache-2.0 by their model cards at the
pinned revisions, which ask users to cite Samuel & Straka (2021). Licensing
information for the MLNorm checkpoints (`hadung1802/ufal-{id,vi,ja,ko,th}`) will
be published later. See [](../license.md).
