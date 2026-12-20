# MFR backend

**Status: Supported**, all 17 language profiles. Needs no extra, no network
access and no model.

MFR (*most frequent replacement*) looks each token up in a **normalization
dictionary** (`<lang>.normdict.json`) and returns the form that was most often
observed for it in annotated data. A token without an entry is copied
unchanged. MFR is deterministic and fast, and it is the standard MultiLexNorm
baseline.

MLNorm 0.1 **ships no dictionary and downloads none**. You build your own from
data you are allowed to use.

## Build a dictionary

`mlnorm dict-build` builds a dictionary from one or more sources, given as flags:

| Flag | Source | Input |
|---|---|---|
| `--train FILE ...` | `multilexnorm` | Annotated `.norm` files: `raw<TAB>normalized` per line, a blank line between sentences |
| `--data-dir DIR` | `multilexnorm` | A directory with `<lang>/train.norm`, `<lang>/dev.norm`, `<lang>/test.norm` |
| `--user-lexicon FILE` | `user_lexicon` | Hand-curated pairs: TSV (`raw<TAB>normalized`, `#` comments) or JSON (`{"raw": "normalized"}` or a list of `{"raw": ..., "norm": ...}`) |
| `--wortschatz-dir DIR` | `wortschatz` | Wortschatz word lists, used as a vocabulary of known words |
| `--hunspell-dir DIR` | `hunspell` | Hunspell dictionaries (`<lang>/<lang>.dic`), used as a vocabulary |
| `--llm-dict-dir DIR`, `--llm-dict FILE` | `llm_generated` | LLM-generated `<lang>.jsonl` candidate pairs |
| `--config FILE` | (several) | A YAML recipe, used instead of the source flags (needs the `yaml` extra) |

Without `--sources`, only the sources whose input you give are used.

```console
$ mlnorm dict-build --lang en --train data/en/train.norm data/en/dev.norm \
      --user-lexicon en-slang.tsv --output dicts/en.normdict.json
$ mlnorm dict-build --all-langs --data-dir data/multilexnorm --output dicts/
```

With `--all-langs`, `--output` is a directory and one `<lang>.normdict.json` is
written per language with data.

Vocabulary sources (Wortschatz, Hunspell) do not add mappings. They let MFR
mark a token without a mapping as a known word (`candidate_source="known"`,
score 1.0) instead of an unseen one (`copy`, score 0.0). This matters for
abstention and for the experimental cascade.

### Splits and evaluation independence

- By default, `--data-dir` uses only the `train` and `dev` splits.
- `--include-test` lets an annotated test split contribute mappings. A
  dictionary built this way has seen the test labels and cannot be used to score
  that test set. The choice is recorded in the build provenance.
- A `.norm` file without usable labels (for example a test split with withheld
  labels) is skipped with a warning; `--on-masked error` fails instead.

### Observation policy

`--observation-policy` decides which annotated observations may become lookup
rules:

- `context_free_v1` (the default for flag-given sources) withholds observations
  whose meaning depends on a neighbouring token, such as the two halves of a
  merge, and records each one in the build provenance. Every rule then holds for
  one token on its own.
- `independent` reads every labelled line on its own, merge halves included.
  Choose it explicitly, for example to extend a base dictionary built that way.

In a `--config` recipe, the `multilexnorm` source defaults to `independent`; set
`observation_policy` in the file.

### Incremental builds

`--base FILE_OR_DIR` merges new observations into an existing dictionary. The
base must exist and must have been built under the same observation policy. A
base whose build provenance is missing or failing is refused unless you pass
`--allow-dirty-base`; merging only adds observations, so it cannot clean a
contaminated base.

`--conflict weighted` (default) or `tier_priority` chooses how conflicting
mappings from different sources are resolved.

## Check a dictionary

```console
$ mlnorm dict-verify dicts --strict
```

`dict-verify` reads `.normdict.json` files (or directories of them), checks
their build provenance and mapping distribution, and exits with status 1 if any
artifact fails.

- `--strict` treats a missing build provenance as a failure.
- `--require-eval-independent` fails any artifact that counted a held-out split.
- `--max-empty-ratio R` fails when more than this share of entries map to the
  empty string (deletion and merge-tail labels).
- `--json` prints a machine-readable report.

## Use a dictionary

Point the backend at dictionaries with one of:

- `normdict_paths`: one file per language, `{"en": "dicts/en.normdict.json"}`;
- `normdict_dir`: a directory holding `<lang>.normdict.json` files.

```python
nz = Normalizer(lang="en", backend="mfr",
                backend_config={"normdict_dir": "dicts"})
```

```yaml
# mfr.yaml, for --backend-config
normdict_dir: dicts
```

An explicitly configured path always wins over an installed copy. Without any
dictionary, the backend stops with a message that names these settings. A
dictionary you had already installed under `MLNORM_RESOURCES_DIR` or in the
Hugging Face cache is still found and used.

### Policies

| Setting | Default | Effect |
|---|---|---|
| `require_provenance` | `false` | Refuse a dictionary whose build provenance is missing or fails verification |
| `require_eval_independence` | `false` | Refuse a dictionary that counted a held-out split |
| `require_observation_policy` | none | Refuse a dictionary not built entirely under this policy, e.g. `context_free_v1` |
| `empty_target_policy` | `allow` | `allow` emits an empty mapping as a deletion; `copy` never deletes and keeps the token (`candidate_source="empty_target_blocked"`), for data where every slot must keep its content |

All settings are listed in [](../reference/configuration.md#mfr).

## Evaluating with MFR

A dictionary built from the split you evaluate on scores its own labels. For an
independent MultiLexNorm(++) test score:

1. build from `train`/`dev` only (the default);
2. check it with `mlnorm dict-verify --strict --require-eval-independent`;
3. select each file with `normdict_paths`, together with
   `require_eval_independence: true`.

## Provenance and scores

| `candidate_source` | Meaning | Score |
|---|---|---|
| `lookup` | The dictionary has an entry | Share of observations for the chosen form |
| `known` | No entry, but the token is a known word from a vocabulary source | 1.0 |
| `copy` | No entry and not known: copied | 0.0 |
| `empty_target_blocked` | An empty mapping refused by `empty_target_policy: copy` | 0.0 |

## Licences of what you build

A dictionary is derived from the data it was built from. Check the terms of
each source (MultiLexNorm, Wortschatz, Hunspell sets, your own data) before you
redistribute a dictionary built from it.

`mlnorm mfr-build`, which writes frequency tables in an older table format, is
also available; the README documents `dict-build` for building dictionaries.
