"""dict-build subcommand — build unified normalization dictionaries."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional


def _add_dict_build_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--lang", type=str, default=None,
                        help="Language code. Required unless --all-langs is used.")
    parser.add_argument("--all-langs", action="store_true",
                        help="Build dictionaries for all languages with available data.")
    parser.add_argument("--sources", type=str, default=None,
                        help="Comma-separated list of source names to use "
                             "(default: all available). "
                             "Available: multilexnorm, wortschatz, user_lexicon, "
                             "hunspell, llm_generated")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to YAML config file for source settings")
    parser.add_argument("--output", type=str, default=None,
                        help="Output file path (.normdict.json). "
                             "For --all-langs, treated as output directory.")
    parser.add_argument("--base", type=str, default=None,
                        help="Path to existing .normdict.json to merge into "
                             "(for incremental builds)")
    parser.add_argument("--conflict", type=str, default="weighted",
                        choices=["weighted", "tier_priority"],
                        help="Conflict resolution strategy (default: weighted)")
    # Source-specific options
    parser.add_argument("--data-dir", type=str, default=None,
                        help="MultiLexNorm data directory containing {lang}/ subdirs "
                             "with .norm files")
    parser.add_argument("--splits", type=str, default=None,
                        help="Comma-separated list of splits to include from data-dir "
                             "(e.g. train,dev). Default: train,dev. Use "
                             "--include-test to also include the test split.")
    parser.add_argument("--include-test", action="store_true",
                        help="Let the test split contribute mappings when it has "
                             "real gold labels, trading evaluation independence "
                             "for coverage. Off by default: a dictionary that has "
                             "seen the test split cannot be used to evaluate on "
                             "that same benchmark. Test files whose labels are "
                             "withheld are still rejected on their contents, so "
                             "this only picks up annotated test splits. The "
                             "choice is recorded in the build provenance.")
    parser.add_argument("--on-masked", type=str, default="skip",
                        choices=["skip", "error"],
                        help="What to do with a .norm file that has no usable gold "
                             "label: skip it with a warning (default) or fail the "
                             "build.")
    parser.add_argument("--one-column", type=str, default="missing",
                        choices=["missing", "identity", "error"],
                        help="How to read .norm lines with no target column: treat "
                             "them as unlabelled (default), as identity pairs, or "
                             "as a format error.")
    parser.add_argument("--observation-policy", type=str, default="independent",
                        choices=["independent", "context_free_v1"],
                        help="Which gold observations may become lookup rules. "
                             "'independent' (default) reads every labelled line on "
                             "its own. 'context_free_v1' withholds observations "
                             "whose meaning depends on a neighbouring slot — "
                             "merge-like head/tail groups and unpaired empty "
                             "targets — and records each in the build provenance. "
                             "Use it for dictionaries that normalize one slot at a "
                             "time, e.g. alignment-preserving UD/POS runs.")
    parser.add_argument("--allow-dirty-base", action="store_true",
                        help="Allow --base to point at a dictionary whose build "
                             "provenance is missing or failing. Merging only adds "
                             "observations, so this cannot clean a contaminated "
                             "base.")
    parser.add_argument("--train", type=str, nargs="+", default=None,
                        help="Explicit .norm file path(s) for multilexnorm source")
    parser.add_argument("--user-lexicon", type=str, default=None,
                        help="Path to user lexicon file (TSV or JSON)")
    parser.add_argument("--wortschatz-dir", type=str, default=None,
                        help="Wortschatz root directory (default: bundled resources)")
    parser.add_argument("--hunspell-dir", type=str, default=None,
                        help="Hunspell root directory containing {lang}/{lang}.dic "
                             "files (default: bundled resources/hunspell/)")
    parser.add_argument("--llm-dict-dir", type=str, default=None,
                        help="Directory containing LLM-generated {lang}.jsonl files "
                             "(default: bundled resources/dict/)")
    parser.add_argument("--llm-dict", type=str, default=None,
                        help="Explicit path to LLM-generated JSONL file "
                             "(requires --lang)")


def _run_dict_build(args: argparse.Namespace) -> None:
    from mlnorm.dictionary import NormDict
    from mlnorm.dict_build import build_dict, list_source_names
    from mlnorm.dict_provenance import ContaminatedArtifactError
    from mlnorm.norm_data import MaskedDataError
    # Building a source can also reject a wrong-typed option (e.g. a quoted
    # "false" for include_held_out), which must fail before anything is written.
    from mlnorm.dict_sources.multilexnorm import MultiLexNormSource
    from mlnorm.dict_sources.wortschatz import WortschatzFreqSource
    from mlnorm.dict_sources.user_lexicon import UserLexiconSource
    from mlnorm.dict_sources.hunspell_vocab import HunspellVocabSource
    from mlnorm.dict_sources.llm_generated import LlmGeneratedSource

    # --config takes priority: if provided, use it exclusively.
    if args.config:
        try:
            import yaml
        except ImportError:
            raise ImportError(
                "--config requires pyyaml. "
                "Install it with: pip install mlnorm[yaml]"
            )
        with open(args.config, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        from mlnorm.dict_build import build_dict_from_config

        if args.all_langs:
            print("error: --all-langs with --config requires explicit --lang for now",
                  file=sys.stderr)
            sys.exit(2)
        if not args.lang:
            print("error: --lang is required with --config", file=sys.stderr)
            sys.exit(2)
        base = _load_base(args, args.lang)
        try:
            nd = build_dict_from_config(
                args.lang, config, conflict=args.conflict,
                base=base, allow_dirty_base=args.allow_dirty_base,
            )
        except (ContaminatedArtifactError, MaskedDataError, TypeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            sys.exit(1)
        _save_dict(nd, args)
        return

    # Determine which sources to use
    requested = (
        args.sources.split(",") if args.sources
        else list_source_names()
    )

    # Build source instances from CLI args
    sources = []

    if "multilexnorm" in requested:
        mlnorm_kwargs = {}
        if args.data_dir:
            mlnorm_kwargs["data_dir"] = args.data_dir
        if args.splits:
            mlnorm_kwargs["splits"] = args.splits.split(",")
        if args.include_test:
            # Declares the intent and, absent an explicit --splits, widens
            # discovery to pick the test split up.
            mlnorm_kwargs["include_held_out"] = True
        if args.train and args.lang:
            mlnorm_kwargs["paths"] = {args.lang: list(args.train)}
        if mlnorm_kwargs:
            # Only meaningful alongside a data source, but always recorded.
            mlnorm_kwargs["on_masked"] = args.on_masked
            mlnorm_kwargs["one_column"] = args.one_column
            mlnorm_kwargs["observation_policy"] = args.observation_policy
        requested_splits = mlnorm_kwargs.get("splits")
        if args.include_test:
            print("note: --include-test — annotated test splits will contribute "
                  "mappings. The resulting dictionary must NOT be used to "
                  "evaluate on that benchmark. This is recorded in the build "
                  "provenance.", file=sys.stderr)
        elif requested_splits and "test" in requested_splits:
            print("error: --splits names the test split but --include-test was "
                  "not given. Pass --include-test to record the choice in the "
                  "build provenance; the build is refused rather than writing "
                  "an artifact that leaks held-out data.", file=sys.stderr)
            sys.exit(2)
        if not mlnorm_kwargs:
            print("warning: 'multilexnorm' source requested but no --data-dir "
                  "or --train provided. MultiLexNorm .norm files will not be "
                  "included. Use --data-dir to point to the directory "
                  "containing {lang}/ subdirs with .norm files.",
                  file=sys.stderr)
        else:
            try:
                sources.append(MultiLexNormSource(**mlnorm_kwargs))
            except (TypeError, ValueError) as exc:
                print(f"error: {exc}", file=sys.stderr)
                sys.exit(2)

    if "wortschatz" in requested:
        ws_kwargs = {}
        if args.wortschatz_dir:
            ws_kwargs["wortschatz_dir"] = args.wortschatz_dir
        sources.append(WortschatzFreqSource(**ws_kwargs))

    if "user_lexicon" in requested:
        if args.user_lexicon and args.lang:
            sources.append(UserLexiconSource(paths={args.lang: args.user_lexicon}))
        elif args.user_lexicon and not args.lang:
            print("warning: --user-lexicon requires --lang to be set.",
                  file=sys.stderr)
        else:
            # user_lexicon requested but no --user-lexicon flag — only warn
            # if it was explicitly listed in --sources (not auto-included)
            if args.sources and "user_lexicon" in args.sources:
                print("warning: 'user_lexicon' source requested but no "
                      "--user-lexicon path provided. Skipping.",
                      file=sys.stderr)

    if "hunspell" in requested:
        hs_kwargs = {}
        if args.hunspell_dir:
            hs_kwargs["hunspell_dir"] = args.hunspell_dir
        sources.append(HunspellVocabSource(**hs_kwargs))

    if "llm_generated" in requested:
        lg_kwargs = {}
        if args.llm_dict_dir:
            lg_kwargs["dict_dir"] = args.llm_dict_dir
        if args.llm_dict and args.lang:
            lg_kwargs["paths"] = {args.lang: args.llm_dict}
        sources.append(LlmGeneratedSource(**lg_kwargs))

    if not sources:
        print("error: no sources configured. Provide --data-dir, --train, "
              "--user-lexicon, or --config.", file=sys.stderr)
        sys.exit(2)

    # Determine languages to build
    if args.all_langs:
        all_langs: set[str] = set()
        for s in sources:
            all_langs.update(s.available_languages())
        langs = sorted(all_langs)
    elif args.lang:
        langs = [args.lang]
    else:
        print("error: --lang or --all-langs is required", file=sys.stderr)
        sys.exit(2)

    # Build for each language
    for lang in langs:
        base = _load_base(args, lang)

        try:
            nd = build_dict(
                lang, sources, conflict=args.conflict, base=base,
                allow_dirty_base=args.allow_dirty_base,
            )
        except (ContaminatedArtifactError, MaskedDataError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            sys.exit(1)

        if not nd.entries and not nd.known_words:
            print(f"  {lang}: no data found, skipping.")
            continue

        _save_dict(nd, args, lang=lang, multi=len(langs) > 1)

    if len(langs) > 1:
        print(f"\nDone. Built dictionaries for {len(langs)} language(s).")


def _load_base(args: argparse.Namespace, lang: str) -> Optional["NormDict"]:
    """Load a ``--base`` dictionary for *lang*, if one was requested."""
    if not args.base:
        return None
    from mlnorm.dictionary import NormDict

    base_path = args.base
    if os.path.isdir(args.base):
        base_path = os.path.join(args.base, f"{lang}.normdict.json")
    if not os.path.isfile(base_path):
        return None
    return NormDict.load(base_path)


def _save_dict(
    nd: "NormDict",
    args: argparse.Namespace,
    lang: Optional[str] = None,
    multi: bool = False,
) -> None:
    """Save a NormDict and print summary."""
    lang = lang or nd.lang
    if args.output and not multi:
        output_path = args.output
    elif args.output:
        os.makedirs(args.output, exist_ok=True)
        output_path = os.path.join(args.output, f"{lang}.normdict.json")
    else:
        output_path = f"{lang}.normdict.json"

    nd.save(output_path)

    n_identity = sum(1 for raw, e in nd.entries.items() if raw == e.norm)
    n_norm = len(nd.entries) - n_identity
    stats = nd.audit()
    independent = nd.eval_independent()
    print(f"  {lang}: {len(nd.entries)} entries "
          f"({n_norm} normalizations, {n_identity} identity), "
          f"{len(nd.known_words)} vocab words")
    print(f"       {int(stats['empty_target'])} entries map to the empty string "
          f"({stats['empty_target_ratio']:.1%} — merge-tail/deletion labels)")

    prov = nd.provenance
    if prov is not None:
        print(f"       splits used: {', '.join(prov.splits_used) or '(none)'}"
              f" — evaluation-independent: "
              f"{'yes' if independent else 'NO (includes held-out data)'}")
        skipped = [f for f in prov.files if not f.accepted]
        if skipped:
            print(f"       skipped {len(skipped)} source file(s):")
            for f in skipped:
                print(f"         - {f.path} ({f.reason})")
        verdict = nd.verify()
        if not verdict.ok:
            print(f"       provenance: {verdict.describe()}")
    print(f"  Saved to: {output_path}")
