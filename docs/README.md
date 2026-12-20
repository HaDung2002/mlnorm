# MLNorm documentation sources

The user documentation for MLNorm 0.1.1, built with
[Sphinx](https://www.sphinx-doc.org/) and published at
<https://hadung2002.github.io/mlnorm/> once GitHub Pages is enabled. This file
is for maintainers; it is not part of the built site.

## Layout

| Path | Contents |
|---|---|
| `index.md`, `overview.md`, `installation.md`, `quickstart.md`, `scope.md`, `troubleshooting.md`, `changes.md`, `license.md` | Top-level pages (Markdown, MyST) |
| `guides/` | Task guides: data contract, datasets, the three backends, evaluation, resources |
| `reference/` | Python API (`python-api.rst`), CLI, configuration keys, language profiles |
| `examples/` | Every example shown in the pages, as runnable files |
| `examples/expected/` | Their expected standard output, also shown in the pages |
| `_scripts/check_examples.py` | Runs the examples offline and compares their output |
| `_scripts/release_check.py` | Checks that `import mlnorm` loads the installed release; used by `conf.py` and `check_examples.py` |
| `conf.py` | Sphinx configuration |
| `requirements.txt` | Build dependencies, separate from the package's runtime dependencies |

## Build and preview

Use a separate environment. It installs the released `mlnorm-kit==0.1.1` from
PyPI, so the API reference and the CLI help describe that release whatever the
checkout contains; `conf.py` stops the build if another version is installed.

A matching version is not enough, because a checkout has the same version.
`conf.py` also stops the build, and `check_examples.py` stops before running
any example, unless `import mlnorm` loads the files of that installed
distribution. Refused, also at version 0.1.1:

- a checkout or other copy of `mlnorm` reached first through `PYTHONPATH`, the
  current directory (for example running from `src/`) or a `.pth` file;
- an editable install (`pip install -e .`);
- an install from a local directory, archive file or VCS URL, which
  `direct_url.json` records (install from the index, as below);
- a distribution outside this interpreter's site directories, or one whose
  installed files no longer match the hashes in its `RECORD`.

The message names the module Python found, how it was reached and the fix. To
check an environment on its own, run `python docs/_scripts/release_check.py`.
The check shows that the build reads an unmodified, regularly installed
`mlnorm-kit` of the documented version; it does not show which package index
the distribution came from. The build also records which installation it
read, so a doctree cache made with another installation is read again, not
reused.

```bash
python3.12 -m venv .venv-docs
. .venv-docs/bin/activate
python -m pip install -r docs/requirements.txt

# 1. Run every documented example (offline, MFR only) and compare its output
python docs/_scripts/check_examples.py

# 2. Build the site; warnings are errors, and every reference must resolve
python -m sphinx -W --keep-going -n -b html -d docs/_build/doctrees docs docs/_build/html

# 3. Preview at http://127.0.0.1:8000/
python -m http.server --directory docs/_build/html 8000

# Optional: check external links (needs network access)
python -m sphinx -b linkcheck -d docs/_build/doctrees docs docs/_build/linkcheck
```

The build needs no network access once the dependencies are installed. It
imports `mlnorm` to read signatures and the CLI's `--help`; it constructs no
backend, loads no model and sends no request.

## Editing

- Change an example in `examples/`, then refresh its expected output with
  `python docs/_scripts/check_examples.py --update` and review the diff.
- Examples that need a UFAL checkpoint or an LLM endpoint are written inline in
  the pages and marked as not run; do not add them to `examples/`.
- Keep the support labels of the README: **Supported**, **Experimental**,
  **Not supported in 0.1**.
- The source docstrings are not rendered: `conf.py` drops them and the
  reference pages carry their own text. When a signature changes, update the
  page text with it.

## For a new release

1. Update `DOCUMENTED_VERSION` and `DOCUMENTED_TAG` in `conf.py`, and the
   `mlnorm-kit==` pin in `requirements.txt`, once the release is on PyPI.
   `_scripts/release_check.py` reads the version from `conf.py`.
2. Run the two checks above and update pages and expected output.
3. Merge to the default branch; the `Docs` workflow deploys it (see
   `.github/workflows/docs.yml`).
