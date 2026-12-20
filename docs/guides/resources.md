# Network access, cache and resources

## Network policy

`MLNORM_NETWORK_POLICY` controls when MLNorm may use the network for model
checkpoints:

| Value | Behaviour |
|---|---|
| `auto` (default) | Checkpoints are downloaded on first use |
| `explicit` | Only explicit downloads, such as `mlnorm download --backend ufal`, may fetch; normalization uses local files only |
| `offline` | The network is never used |

```console
$ export MLNORM_NETWORK_POLICY=offline
```

Downloads go to the Hugging Face cache (by default under
`~/.cache/huggingface/`; the usual Hugging Face environment variables such as
`HF_HOME` move it). Setting `HF_HUB_OFFLINE=1` as well keeps `huggingface_hub`
itself offline.

For the LLM backend, under `offline` or `explicit` only an endpoint on
`localhost` or a loopback IP is called ([LLM guide](llm.md#network)).

## Managed data resources are not provided in 0.1

The resource registry names data resources (`normdict`, `wortschatz`,
`hunspell`, `dict`, `multilexnorm++`). MLNorm 0.1 **never downloads them**,
whatever the policy: `mlnorm download --resource NAME` and `--all` download
nothing and exit with status 1. Pass your own files instead:

- MFR: `normdict_paths` or `normdict_dir`;
- `dict-build`: `--data-dir`/`--train`, `--wortschatz-dir`, `--hunspell-dir`,
  `--llm-dict-dir`.

A copy you had already installed (under `MLNORM_RESOURCES_DIR` if that is set,
otherwise in the Hugging Face cache) is still found and used.

## `mlnorm download`

```console
$ mlnorm download --backend ufal --lang de en    # without --lang: all twelve default checkpoints
```

Downloads the pinned default UFAL checkpoints and the base tokenizer, so that
later runs can work offline. It does not fetch the `id`, `vi`, `ja`, `ko` and `th`
checkpoints; they are downloaded on first use under the `auto` policy. Options:
`--force` re-downloads, `--cache-dir DIR` overrides the cache directory.

## `mlnorm resources`

`mlnorm resources list`
: Shows which resources are installed (`--json` for a machine-readable list).

`mlnorm resources verify`
: Checks installed copies. It needs a target: `--backend ufal` (optionally with
  `--lang`), `--resource NAME`, or `--all`.

`mlnorm resources lock`
: Writes `mlnorm-lock.json` with the pinned revisions (`--output` to change the
  path). Lockfile pins must be full commit SHAs.

### What `resources verify` reports

```console
$ mlnorm download --backend ufal --lang de en
$ mlnorm resources verify --backend ufal --lang de en
```

This checks that the pinned revisions of those checkpoints, and of the base
tokenizer, are in the Hugging Face cache. Each entry is reported as one of:

| Status | Meaning |
|---|---|
| `verified` | Present and checked against a recorded hash |
| `unverified` | Present, but there is no recorded hash to compare it with |
| `missing` | Not found in the cache |
| `partial` | Only partly present |
| `hash_mismatch` | Present, but does not match the recorded hash |

The command exits with status 0 only when **every** entry is `verified`.

MLNorm 0.1 records no hashes for UFAL checkpoints. A checkpoint that is present
is therefore reported as `unverified` and the command **exits with status 1**.
This is the expected result for a correctly cached checkpoint in 0.1.1.

A checkpoint counts as present when its `config.json` at the pinned revision is
in the cache. `unverified` does **not** mean that the weights were checked:
their files are neither hashed nor checked for completeness. (In 0.1.0 this
command reported a cached checkpoint as `missing`; 0.1.1 fixes that.)

Without the checkpoints, the report looks like this:

```text
Resource                       Status               Message
--------------------------------------------------------------------------------
tokenizer.byt5-small           missing              Resource not found locally.
ufal.model.en                  missing              Resource not found locally.

Summary: {'missing': 2}
```

## Where things are written

| What | Where |
|---|---|
| UFAL checkpoints | The Hugging Face cache, or `cache_dir` / `--cache-dir` |
| LLM response cache | `.mlnorm_llm_cache.sqlite` in the working directory (`cache_path`, `cache: none`) |
| Checkpoints of `normalize-tokens` runs | The path you give with `--checkpoint` |
| Traces, manifests | The paths you give with `--llm-trace-dir`, `--ufal-trace`, `--manifest` |
