# Installation

## Platforms

MLNorm 0.1 supports **Linux** with **Python 3.10, 3.11 and 3.12**.

- macOS and Python 3.13 are untested.
- Windows is not supported: run checkpoints rely on POSIX file locking.

The package metadata only sets a lower bound (`Python >=3.10`); it does not
widen the platforms listed here.

## Names: `mlnorm-kit` and `mlnorm`

| What | Name |
|---|---|
| Distribution on PyPI (what you `pip install`) | `mlnorm-kit` |
| Python package (what you `import`) | `mlnorm` |
| Command-line tool | `mlnorm` |

```python
import mlnorm
print(mlnorm.__version__)   # 0.1.2
```

If you used a development build installed as `mlnorm`, uninstall it first
(`python -m pip uninstall mlnorm`): pip treats the two distribution names as
different packages, but both install the same `mlnorm` files.

## Choose the extras for your backend

Install into a virtual environment, with the extra for the backend you use:

```console
$ python -m venv .venv && . .venv/bin/activate
$ python -m pip install 'mlnorm-kit[yaml]'         # MFR, with YAML files for the command line
$ python -m pip install 'mlnorm-kit[ufal,yaml]'    # UFAL (see "CPU-only PyTorch" below)
$ python -m pip install 'mlnorm-kit[llm]'          # LLM; includes YAML support
```

`python -m pip install mlnorm-kit` installs the core package alone. Its only
dependency is `huggingface_hub`. The core package is enough for **MFR from
Python**. The command line reads backend settings from a YAML file
(`--backend-config`), which needs PyYAML: the `yaml` or `llm` extra installs it.

| Extra | Adds | Status |
|---|---|---|
| `ufal` | The UFAL backend: PyTorch, Transformers, safetensors | Supported |
| `llm` | The LLM backend for OpenAI-compatible APIs (OpenAI SDK), with PyYAML | Supported |
| `yaml` | PyYAML, for `--backend-config` and `dict-build --config` without an LLM extra | Supported |
| `eval` | sacrebleu, for chrF in `mlnorm evaluate --mode string` | Supported |
| `thai`, `japanese`, `japanese-sudachi` | Segmenters for **raw** Thai and Japanese text; token slots do not need them | Experimental |
| `auto` | langdetect, for `lang="auto"` | Experimental |
| `llm-huggingface` | In-process Hugging Face models for the LLM backend | **Not supported in 0.1** |
| `all` | `ufal`, `llm`, `auto`, `thai`, `japanese`, plus accelerate | — |
| `dev` | pytest, pytest-cov, jsonschema, sacrebleu, for running the tests | — |

Extras can be combined: `'mlnorm-kit[ufal,llm,eval]'`.

### CPU-only PyTorch

On Linux, the default PyTorch wheel from PyPI includes CUDA libraries and is
large. If you do not need a GPU, install the CPU-only build from the PyTorch
index **before** the `ufal` extra:

```console
$ python -m pip install --upgrade pip    # older pip, such as 23.0.1, can fail on this index
$ python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
$ python -m pip install 'mlnorm-kit[ufal,yaml]'
```

## Installing from the repository or a wheel

```console
$ git clone --branch v0.1.2 https://github.com/HaDung2002/mlnorm.git
$ cd mlnorm
$ python -m pip install '.[yaml]'      # or other extras
```

```console
$ python -m pip install './mlnorm_kit-0.1.2-py3-none-any.whl[yaml]'
```

## Check that the extras are there

{py:meth}`Normalizer.check_requirements() <mlnorm.Normalizer.check_requirements>`
names any missing extra before work starts. `mlnorm normalize`,
`normalize-tokens` and `normalize-dataset` run the same check automatically:

```console
$ mlnorm normalize --lang en --backend ufal --input posts.txt
error: The UFAL backend requires torch and transformers. Install them with: pip install mlnorm-kit[ufal]
```

If you installed from a checkout or a wheel, install the named extra from there
(`'.[ufal]'`).

## What needs more than pip

| You want to | You also need |
|---|---|
| Normalize with **MFR** | A normalization dictionary: build one with `mlnorm dict-build` from annotated data you are allowed to use ([MFR guide](guides/mfr.md)). |
| Normalize with **UFAL** | Network access on first use, to download the checkpoint from the Hugging Face Hub, or a checkpoint already in the cache ([UFAL guide](guides/ufal.md)). For `ja`, `ko`, `th`: a declared convention in the backend configuration. |
| Normalize with **LLM** | A model and an OpenAI-compatible endpoint (the OpenAI API or a local server), an API key where the endpoint needs one, and the model's context and output limits ([LLM guide](guides/llm.md)). Paid APIs bill every request. |
| Score predictions | Gold annotations in the `.norm` format ([](guides/evaluation.md)). |

## Versions tested

The ranges in `pyproject.toml` are lower bounds, not a list of tested versions.
The release checks recorded in the [README](https://github.com/HaDung2002/mlnorm/blob/v0.1.2/README.md#versions-tested)
were made on Linux with Python 3.10–3.12, huggingface_hub 2.7.0, PyYAML 6.0.4,
CPU-only torch 2.14.1/2.15.0, transformers 5.20.2/5.27.1 and openai 3.68.0.
Other versions and combinations within the declared bounds have not all been
tested.
