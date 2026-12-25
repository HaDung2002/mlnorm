# Changes in 0.1.2

0.1.2 adds an optional setting to the LLM backend and fixes three errors: in the
output file of `mlnorm normalize`, in the LLM backend and in the experimental
`cascade` backend. Apart from these cases, existing configurations give the same
output and scores as 0.1.1, and their LLM caches and `normalize-tokens`
checkpoints stay usable.

**New: a score for each slot.**
`scoring: slot_logprobs` gives every slot of the LLM backend a score from the
tokens of its own answer, instead of one number for the whole reply. It is off
by default, was checked with one OpenAI model, and is experimental with any
other configuration ([details](guides/llm.md#a-score-for-each-slot)).

**New: `score_kind`** on the tokens of a result says what the LLM backend's
`score` stands for. Files contain it only with the new setting.

**Fixed: a failed `mlnorm normalize` no longer damages the output file.**
In 0.1.1 `--output FILE` was emptied before the first backend call, so a run that
failed or was stopped with Ctrl-C left `FILE` empty or incomplete. `FILE` is now
replaced only after the whole result has been written. As a consequence, it shows
no partial results during a run, its directory must allow new files, and its other
hard links keep the old content
([details](guides/input-output.md#the-output-file)).

**Fixed: a token without a log-probability no longer stops the run with a
`TypeError`.**
This happened with `scoring: logprobs` when a server reported `null` for the
log-probability of a token. Such a reply now counts as one without a score: a
slot it changed has the fixed number 0.5, and in token mode a run with
`abstain_below` stops with an error that says why.

**Fixed: a `cascade` with a refused configuration keeps refusing it.**
In 0.1.1 the first call raised the error, but a second call on the same
`Normalizer` could return its input unchanged, or use only some of the stages.

The full release notes are on
[GitHub](https://github.com/HaDung2002/mlnorm/releases/tag/v0.1.2).

## Changes in 0.1.1

0.1.1 is a patch release of 0.1.0. The supported scope, the experimental
features and the limitations are unchanged. Normalization output is not
affected.

**Fixed: `mlnorm resources verify --backend ufal` recognizes a cached
checkpoint.**
In 0.1.0 it reported a checkpoint cached at its pinned revision as `missing`.
0.1.1 reports it as `unverified` and still exits with status 1, because MLNorm
records no hashes for UFAL checkpoints; the weight files are not checked
([details](guides/resources.md#what-resources-verify-reports)). The lookup of
installed data resources received the same correction; since data resources
are directories, which installed copies it finds is unchanged.

**Clarified in the documentation** (behaviour unchanged since 0.1.0):

- `mlnorm normalize --format jsonl` turns a blank input line into a blank output
  line ([](guides/input-output.md#line-oriented-files)).
- `normalize-dataset` writes CSV and CoNLL-U output with a UTF-8 byte order mark
  and text output without one ([](guides/datasets.md#formats)).

The full release notes are on
[GitHub](https://github.com/HaDung2002/mlnorm/releases/tag/v0.1.1).

## Upgrading from a pre-release version

These changes affect code, configurations or checkpoints written for
development versions of MLNorm:

- **Distribution name.** Earlier builds were installed as `mlnorm`; the
  distribution is now `mlnorm-kit`. Imports and the `mlnorm` command are
  unchanged. Uninstall the old one first: `python -m pip uninstall mlnorm`.
- **No default backend.** `Normalizer("en")` becomes
  `Normalizer("en", backend="ufal")`; CLI commands need `--backend`.
- **LLM configuration.** `provider` and `model` are required, and token mode is
  the default. `provider: local` must name its endpoint. `provider: openai`
  without an endpoint goes to `https://api.openai.com/v1`. An endpoint with
  credentials is refused.
- **UFAL.** A checkpoint without a declared convention is refused before its
  weights are loaded, and a `compatibility_map` entry must state all three
  fields.
- **Checkpoints.** `normalize-tokens` checkpoints written by earlier versions
  cannot be resumed, nor can Python API checkpoints recorded with `config: null`.
  A checkpoint that recorded a credential cannot be resumed: start a new run,
  and delete or restrict that checkpoint, since it holds the key.
- **`dict-build`.** Flag-given sources default to
  `--observation-policy context_free_v1` (pass `independent` for the old rules);
  a `--base` path that does not exist is an error; without `--sources`, only the
  sources whose input you give are used.
- **Managed data resources** are no longer downloaded on demand.

The README of the release has the complete list:
[Notes for users of pre-release versions](https://github.com/HaDung2002/mlnorm/blob/v0.1.1/README.md#notes-for-users-of-pre-release-versions).
