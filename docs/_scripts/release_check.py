"""Check that ``import mlnorm`` loads the installed mlnorm-kit release.

The documentation describes one release of MLNorm. Its API reference and CLI
help are read from the ``mlnorm`` package that Python imports, so that package
has to be the one the installed ``mlnorm-kit`` distribution provides. A
matching version number does not show this: a checkout or another directory
reached through ``PYTHONPATH``, the current directory or a ``.pth`` file can
provide an ``mlnorm`` with the same ``__version__``, and so can an editable
install.

`verify_installed_release` accepts the import only when

1. ``mlnorm-kit`` is installed with the documented version, and not from a
   direct URL: an editable install, or one from a local directory, an archive
   file or a VCS URL (all recorded in ``direct_url.json``), is refused;
2. its metadata is in one of this interpreter's site directories, not in a
   directory added through ``PYTHONPATH`` or a ``.pth`` file;
3. the file that ``import mlnorm`` loads is listed in that installation's
   ``RECORD``, and the package's search path is the installed package
   directory alone;
4. every file of the ``mlnorm`` package listed in ``RECORD`` still has the
   hash recorded there.

`InstalledRelease.check_loaded_modules` repeats point 3 for every ``mlnorm``
module imported later, for example by autodoc.

These checks are about the environment, not about provenance: they show that
the build reads an unmodified, regularly installed ``mlnorm-kit`` of the
documented version, not which package index it was downloaded from.

``docs/conf.py`` and ``docs/_scripts/check_examples.py`` use this module. Run
it directly to check an environment::

    python docs/_scripts/release_check.py

It imports only the standard library, and it locates ``mlnorm`` without
importing it.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import site
import sys
import sysconfig
from pathlib import Path

DISTRIBUTION = "mlnorm-kit"
PACKAGE = "mlnorm"
CONF = Path(__file__).resolve().parent.parent / "conf.py"
INSTALL = "python -m pip install -r docs/requirements.txt"


class ReleaseCheckError(RuntimeError):
    """``import mlnorm`` does not load the installed release."""


def _norm(path) -> str:
    """Absolute, symlink-free, case-normalized form of a path ('' is the cwd)."""
    return os.path.normcase(os.path.realpath(os.fspath(path) or os.curdir))


def _site_dirs() -> list[str]:
    """The directories this interpreter installs distributions into."""
    dirs = list(getattr(site, "getsitepackages", list)())
    if site.ENABLE_USER_SITE:
        dirs.append(site.getusersitepackages())
    paths = sysconfig.get_paths()
    dirs += [paths[key] for key in ("purelib", "platlib") if key in paths]
    unique: list[str] = []
    for directory in map(_norm, dirs):
        if directory not in unique:
            unique.append(directory)
    return unique


def _pythonpath() -> list[str]:
    if sys.flags.ignore_environment:
        return []
    return [_norm(p) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]


def _reached_through(directory: str) -> tuple[str, str]:
    """How Python reaches ``directory``, and how to stop it: (reason, fix)."""
    target = _norm(directory)
    for index, entry in enumerate(sys.path):
        if _norm(entry) != target:
            continue
        shown = entry or os.getcwd()
        if target in _pythonpath():
            return (f"sys.path entry {shown} comes from PYTHONPATH",
                    f"Unset PYTHONPATH, or remove {shown} from it.")
        if index == 0:
            return (f"sys.path[0] is {shown}: the script's directory, or the current "
                    "directory for 'python -m' and 'python -c'",
                    "Run the command from a directory that has no 'mlnorm' package, "
                    "such as the repository root.")
        if target in _site_dirs():
            return (f"{shown} is a site directory of this Python",
                    "Remove the other copy of 'mlnorm' from that directory.")
        return (f"sys.path entry {shown} was added by a .pth file or at run time",
                f"Remove {shown} from sys.path; look for a .pth file that adds it in "
                f"{', '.join(_site_dirs())}.")
    return ("no sys.path entry leads to it, so an import hook (such as the finder "
            "of an editable install) provides it",
            f"Remove the import hook: uninstall any editable install of {DISTRIBUTION}.")


def _hash(path: Path, mode: str) -> str:
    digest = hashlib.new(mode)
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return base64.urlsafe_b64encode(digest.digest()).rstrip(b"=").decode("ascii")


def _find_package():
    """The file ``import mlnorm`` would load and its search path, without importing it."""
    try:
        spec = importlib.util.find_spec(PACKAGE)
    except (ImportError, ValueError):
        spec = None
    if spec is None or not spec.has_location or not spec.origin:
        return None, None
    return spec.origin, spec.submodule_search_locations


def _import_root(origin: str, search_path) -> str:
    """The directory in which ``import mlnorm`` found ``origin``."""
    parent = os.path.dirname(origin)
    return os.path.dirname(parent) if search_path is not None else parent


class InstalledRelease:
    """The installed distribution that ``import mlnorm`` has been checked against."""

    def __init__(self, distribution, origin: str, owned: set[str]):
        self.distribution = distribution
        self.version = distribution.version
        self.location = _norm(distribution.locate_file(""))
        self.origin = origin
        self._owned = owned

    def check_loaded_modules(self) -> int:
        """Fail if an imported ``mlnorm`` module is not a file of the distribution.

        Returns the number of modules checked.
        """
        checked, foreign = 0, []
        for name, module in list(sys.modules.items()):
            if name != PACKAGE and not name.startswith(PACKAGE + "."):
                continue
            path = getattr(module, "__file__", None)
            if not path:
                continue
            checked += 1
            if _norm(path) not in self._owned:
                foreign.append(f"{name} from {path}")
        if foreign:
            listed = "\n".join(f"    {item}" for item in foreign[:10])
            raise ReleaseCheckError(
                f"{len(foreign)} 'mlnorm' module(s) were imported from outside the installed "
                f"{DISTRIBUTION} {self.version} in {self.location}:\n{listed}\n"
                "Something changed the import path while the build ran. Build in a "
                f"separate environment made with '{INSTALL}', without PYTHONPATH."
            )
        return checked


def verify_installed_release(version: str) -> InstalledRelease:
    """Check that ``import mlnorm`` would load the installed ``mlnorm-kit`` ``version``.

    Raises `ReleaseCheckError`, naming the module Python finds, the installed
    distribution and a fix, when it would not.
    """
    origin, search_path = _find_package()
    try:
        dist = importlib.metadata.distribution(DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        dist = None

    def refuse(problem: str, fix: str) -> ReleaseCheckError:
        lines = [f"The MLNorm {version} documentation must be built from the installed "
                 f"{DISTRIBUTION} {version}, but {problem}.",
                 f"  'import mlnorm' loads: {origin or '(no module found)'}"]
        if origin:
            lines.append(f"    because {_reached_through(_import_root(origin, search_path))[0]}")
        if dist is None:
            lines.append(f"  {DISTRIBUTION}: not installed")
        else:
            lines.append(f"  {DISTRIBUTION} {dist.version} found in: {dist.locate_file('')}")
        lines.append(f"  Python: {sys.executable}")
        lines.append(f"How to fix: {fix + ' ' if fix else ''}Build in a separate "
                     f"environment made with '{INSTALL}'.")
        return ReleaseCheckError("\n".join(lines))

    if dist is None:
        fix = _reached_through(_import_root(origin, search_path))[1] if origin else ""
        raise refuse(f"{DISTRIBUTION} is not installed", fix)
    if origin is None:
        raise refuse(f"{DISTRIBUTION} {dist.version} is installed and 'import mlnorm' "
                     "finds no regular package",
                     f"Reinstall it: 'python -m pip install --force-reinstall --no-deps "
                     f"{DISTRIBUTION}=={version}'.")

    direct = dist.read_text("direct_url.json")
    if direct is not None:
        try:
            direct = json.loads(direct)
        except ValueError:
            direct = {}
        url = direct.get("url", "an unknown location")
        if (direct.get("dir_info") or {}).get("editable"):
            raise refuse(f"{DISTRIBUTION} is an editable install of {url}, so 'import "
                         "mlnorm' reads that source tree instead of the release",
                         f"Do not use an editable install for the docs: run "
                         f"'python -m pip uninstall {DISTRIBUTION}' and reinstall.")
    if dist.version != version:
        raise refuse(f"{dist.version} is installed",
                     "Install the documented release.")
    if direct is not None:
        raise refuse(f"{DISTRIBUTION} {version} was installed from {url}, not from a "
                     "package index, so it can have been built from any checkout",
                     f"Run 'python -m pip uninstall {DISTRIBUTION}' and reinstall it from "
                     "the index.")

    location = _norm(dist.locate_file(""))
    if location not in _site_dirs():
        reason, fix = _reached_through(location)
        raise refuse(f"the {DISTRIBUTION} that Python finds is in {location}, not in a "
                     f"site directory of this Python ({', '.join(_site_dirs())}); {reason}",
                     fix)

    files = dist.files
    if files is None or dist.read_text("RECORD") is None:
        raise refuse(f"{DISTRIBUTION} {version} has no RECORD file, so the files it "
                     "installed cannot be identified",
                     f"Reinstall it: 'python -m pip install --force-reinstall --no-deps "
                     f"{DISTRIBUTION}=={version}'.")
    owned = {_norm(dist.locate_file(f)) for f in files}

    if _norm(origin) not in owned:
        raise refuse(f"'import mlnorm' loads {origin}, which is not a file of that "
                     "installation: another copy of 'mlnorm' shadows it",
                     _reached_through(_import_root(origin, search_path))[1])
    package_dir = _norm(os.path.dirname(origin))
    extra = [p for p in (search_path or []) if _norm(p) != package_dir]
    if extra:
        raise refuse("the search path of the 'mlnorm' package also includes "
                     f"{', '.join(extra)}, outside the installed package",
                     "Remove what extends mlnorm.__path__ (a .pth file or an import hook).")

    changed = []
    for f in files:
        if f.parts[:1] != (PACKAGE,) or f.hash is None:
            continue
        path = dist.locate_file(f)
        try:
            if _hash(path, f.hash.mode) != f.hash.value:
                changed.append(str(path))
        except OSError:
            changed.append(f"{path} (missing)")
    if changed:
        raise refuse(f"{len(changed)} installed file(s) of the 'mlnorm' package differ from "
                     f"the hashes in its RECORD, for example {changed[0]}",
                     f"Reinstall it: 'python -m pip install --force-reinstall --no-deps "
                     f"{DISTRIBUTION}=={version}'.")

    return InstalledRelease(dist, _norm(origin), owned)


def documented_version(conf: Path = CONF) -> str:
    """``DOCUMENTED_VERSION`` from ``docs/conf.py``, read without running the file."""
    tree = ast.parse(conf.read_text(encoding="utf-8"), filename=str(conf))
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "DOCUMENTED_VERSION"):
            return ast.literal_eval(node.value)
    raise ReleaseCheckError(f"DOCUMENTED_VERSION is not set in {conf}")


def main() -> int:
    try:
        release = verify_installed_release(documented_version())
    except ReleaseCheckError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"ok: 'import mlnorm' loads {release.origin}, a file of {DISTRIBUTION} "
          f"{release.version} installed in {release.location}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
