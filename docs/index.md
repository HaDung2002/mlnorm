# MLNorm 0.1.2

MLNorm is an open-source Python toolkit for **multilingual lexical normalization
of social-media text**: it turns noisy user-generated text into its normalized
form, for example `u r late` → `you are late`, for 17 language varieties.

It gives you one Python API and one command-line tool, `mlnorm`, with three
interchangeable normalization backends behind the same tokenization,
reconstruction and evaluation:

- **MFR**: lookup in a normalization dictionary that you build from annotated data;
- **UFAL**: ByT5 sequence-to-sequence checkpoints from the Hugging Face Hub;
- **LLM**: a large language model behind an OpenAI-compatible API, one answer per token slot.

```console
$ python -m pip install 'mlnorm-kit[yaml]'
```

The distribution on PyPI is named `mlnorm-kit`. The package you import and the
command you run are both `mlnorm`.

:::{note}
These pages describe **MLNorm 0.1.2**, as published on PyPI
(`mlnorm-kit==0.1.2`) and tagged
[`v0.1.2`](https://github.com/HaDung2002/mlnorm/tree/v0.1.2) in the repository.
Features are labelled **Supported**, **Experimental** or **Not supported in
0.1**; see [](scope.md).
:::

## Where to start

[](overview.md)
: What MLNorm does, how the backends differ and which input path to use.

[](installation.md)
: Which extras to install for your backend.

[](quickstart.md)
: An offline, self-contained first run with the MFR backend.

[](guides/input-output.md)
: Raw text versus token slots, the output contract, alignment, scores and resuming long runs.

[Python API](reference/python-api.rst) and [command line](reference/cli.md)
: Every public function, class and command, with parameters and errors.

[](troubleshooting.md)
: Common errors and what to do about them.

```{toctree}
:hidden:
:caption: Getting started

overview
installation
quickstart
scope
```

```{toctree}
:hidden:
:caption: Guides

guides/input-output
guides/datasets
guides/mfr
guides/ufal
guides/llm
guides/evaluation
guides/resources
troubleshooting
```

```{toctree}
:hidden:
:caption: Reference

reference/python-api
reference/cli
reference/configuration
reference/languages
```

```{toctree}
:hidden:
:caption: Project

changes
license
```
