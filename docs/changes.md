# Changes in 0.1.1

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
