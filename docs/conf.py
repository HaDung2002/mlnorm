"""Sphinx configuration for the MLNorm documentation.

These pages document MLNorm 0.1.1 and nothing newer. The API reference is read
from the installed ``mlnorm`` package, and the build stops unless that package
is exactly the version below, so it cannot silently follow a later checkout.
``docs/requirements.txt`` installs the released ``mlnorm-kit==0.1.1`` from PyPI
for this reason.

The version alone does not decide it: a checkout on ``PYTHONPATH`` or in the
current directory, or an editable install, has the same version. The build
also stops unless ``import mlnorm`` loads the files of the installed
``mlnorm-kit`` distribution itself (see ``_scripts/release_check.py``), and
the message names the module Python found and how to fix the environment.

Building imports ``mlnorm`` to read signatures. It constructs no Normalizer or
backend, loads no model, and sends no request.
"""

from __future__ import annotations

import importlib.util
import inspect
import os
import sys
from pathlib import Path

from sphinx.errors import ConfigError

# -- The documented release ------------------------------------------------

DOCUMENTED_VERSION = "0.1.1"
DOCUMENTED_TAG = "v0.1.1"
REPOSITORY = "https://github.com/HaDung2002/mlnorm"
SITE_URL = "https://hadung2002.github.io/mlnorm/"


def _load_release_check():
    path = Path(__file__).resolve().parent / "_scripts" / "release_check.py"
    spec = importlib.util.spec_from_file_location("mlnorm_docs_release_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Before anything imports mlnorm: the installed mlnorm-kit must be exactly
# DOCUMENTED_VERSION, installed from a package index into this interpreter's
# site directories (not editable, not from a local path or URL), unmodified,
# and "import mlnorm" must load its files. Otherwise the build stops here.
_release_check = _load_release_check()
try:
    _release = _release_check.verify_installed_release(DOCUMENTED_VERSION)
except _release_check.ReleaseCheckError as exc:
    raise ConfigError(str(exc)) from None

import mlnorm  # noqa: E402

if mlnorm.__version__ != DOCUMENTED_VERSION:
    raise ConfigError(
        f"mlnorm.__version__ is {mlnorm.__version__}, expected {DOCUMENTED_VERSION}"
    )


def _verify_loaded_modules():
    # Every imported mlnorm module must be a file of the checked installation.
    try:
        return _release.check_loaded_modules()
    except _release_check.ReleaseCheckError as exc:
        raise ConfigError(str(exc)) from None


_verify_loaded_modules()


def _check_loaded_modules(app, env):
    # Again after every page is read, for the modules that autodoc and the
    # mlnorm-help directive imported.
    from sphinx.util import logging

    logging.getLogger("mlnorm_docs").info(
        "mlnorm: %d modules imported, all from mlnorm-kit %s in %s",
        _verify_loaded_modules(), _release.version, _release.location,
    )


# Stored with the build environment, so that a doctree cache made from
# another mlnorm installation is not reused: when this changes, every page is
# read again.
mlnorm_docs_import_source = f"mlnorm-kit {_release.version} in {_release.location}"

# -- Project information ---------------------------------------------------

project = "MLNorm"
author = "Ha Dung Nguyen, Anh Thi-Hoang Nguyen, Van Kiet Nguyen"
copyright = "the MLNorm authors. Code released under the MIT License"
version = DOCUMENTED_VERSION
release = DOCUMENTED_VERSION

# -- General configuration -------------------------------------------------

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosectionlabel",
    "sphinx.ext.linkcode",
    "sphinx.ext.githubpages",
    "sphinx_copybutton",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
root_doc = "index"
exclude_patterns = ["_build", "README.md", "examples", "_scripts", "Thumbs.db", ".DS_Store"]
language = "en"

# Every cross-reference must resolve: with -W, an unresolved one fails the build.
nitpicky = True
nitpick_ignore_regex = [
    # Type hints in the signatures, and exceptions named in the text, that
    # refer to internal or typing objects without a page of their own.
    ("py:class", r"(typing\.)?(Optional|Sequence|Iterator|Any)"),
    ("py:(class|exc)", r"mlnorm\.(backend|runners|llm_trace|profiles)\..*"),
    # Internal types named by documented attributes and signatures.
    ("py:class", r"(Token|Candidate|FileReport)"),
]

# Section labels look like "guides/input-output:token slots".
autosectionlabel_prefix_document = True

myst_enable_extensions = ["colon_fence", "deflist", "fieldlist"]
myst_heading_anchors = 3

# -- API reference -----------------------------------------------------------
#
# Signatures come from the installed package. The prose comes from the pages
# themselves, not from the source docstrings: those are written for
# maintainers, refer to internal design notes, and describe parameters that
# are outside the supported scope of 0.1. The hook below drops them.

autodoc_typehints = "signature"
autodoc_member_order = "bysource"
autodoc_preserve_defaults = True
add_module_names = False
python_use_unqualified_type_names = True
python_display_short_literal_types = True


def _drop_source_docstring(app, what, name, obj, options, lines):
    lines[:] = []


def setup(app):
    app.connect("autodoc-process-docstring", _drop_source_docstring)
    app.add_config_value("mlnorm_docs_import_source", "", "env")
    app.connect("env-updated", _check_loaded_modules)


# "[source]" links point at the tagged release, never at a branch.
def linkcode_resolve(domain, info):
    if domain != "py" or not info.get("module"):
        return None
    obj = sys.modules.get(info["module"])
    for part in info["fullname"].split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    obj = inspect.unwrap(obj)
    if isinstance(obj, property):
        obj = obj.fget
    try:
        path = inspect.getsourcefile(obj)
        lines, start = inspect.getsourcelines(obj)
    except (TypeError, OSError):
        return None
    package_root = os.path.dirname(os.path.dirname(mlnorm.__file__))
    rel = os.path.relpath(path, package_root).replace(os.sep, "/")
    return f"{REPOSITORY}/blob/{DOCUMENTED_TAG}/src/{rel}#L{start}-L{start + len(lines) - 1}"


# -- HTML output -------------------------------------------------------------

html_theme = "furo"
html_title = f"MLNorm {DOCUMENTED_VERSION}"
html_baseurl = SITE_URL
html_show_sourcelink = False
html_copy_source = False
html_last_updated_fmt = None
html_theme_options = {
    "top_of_page_buttons": [],
    "footer_icons": [],
    "announcement": (
        f"Documentation for MLNorm {DOCUMENTED_VERSION} "
        f"(PyPI: <code>mlnorm-kit=={DOCUMENTED_VERSION}</code>)."
    ),
}

# Shell prompts and output are not copied with the copy button.
copybutton_prompt_text = r"\$ "
copybutton_prompt_is_regexp = True
copybutton_only_copy_prompt_lines = False

# -- linkcheck -----------------------------------------------------------------

linkcheck_timeout = 30
linkcheck_retries = 2
linkcheck_anchors = False
linkcheck_ignore = [
    # The site itself, before the first deployment.
    r"https://hadung2002\.github\.io/mlnorm/.*",
    # Loopback example endpoints in configuration samples.
    r"http://127\.0\.0\.1.*",
    r"http://localhost.*",
]


# -- "mlnorm-help": the installed command's own --help text ------------------
#
# The CLI reference shows each command's help as printed by the installed
# mlnorm 0.1.1, so it cannot drift from the release. Only the argument parser
# runs; no command is executed.

from docutils import nodes  # noqa: E402
from sphinx.util.docutils import SphinxDirective  # noqa: E402


class MlnormHelp(SphinxDirective):
    required_arguments = 0
    optional_arguments = 2

    def run(self):
        import contextlib
        import io

        from mlnorm.cli.main import main as cli_main

        argv = list(self.arguments) + ["--help"]
        out = io.StringIO()
        old = os.environ.get("COLUMNS")
        os.environ["COLUMNS"] = "88"
        try:
            with contextlib.redirect_stdout(out):
                try:
                    cli_main(argv)
                except SystemExit as exc:
                    if exc.code not in (0, None):
                        raise self.error(f"mlnorm {' '.join(argv)} exited with {exc.code}")
        finally:
            if old is None:
                os.environ.pop("COLUMNS", None)
            else:
                os.environ["COLUMNS"] = old
        text = out.getvalue().rstrip() + "\n"
        node = nodes.literal_block(text, text)
        node["language"] = "text"
        return [node]


_previous_setup = setup


def setup(app):  # noqa: F811
    _previous_setup(app)
    app.add_directive("mlnorm-help", MlnormHelp)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
