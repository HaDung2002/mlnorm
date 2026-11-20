#!/usr/bin/env bash
# Download Hunspell dictionaries for the MultiLexNorm languages into a
# directory the caller chooses.
#
# Sources (shallow clone of the current upstream HEAD; the commit is recorded):
#   - wooorm/dictionaries (GitHub): en, es, hr, da, de, it, nl, sl, sr, tr
#   - LibreOffice/dictionaries (GitHub): id, vi, ko, th
#   - Ajatt-Tools/hunspell-ja (GitHub): ja, only with --include-ja. A community
#     dictionary without a declared license: its redistribution rights are
#     unverified.
#
# Usage:
#   bash scripts/download_hunspell.sh --dest DIR [--include-ja]
#
# For each set the script writes DIR/{lang}/{lang}.dic and {lang}.aff, the
# upstream license/readme files it finds next to them, and SOURCE.json
# (repository, commit, upstream paths, license files copied). A set replaces
# DIR/{lang}/ only once its .dic/.aff pair is complete; when anything fails,
# the pair already there is kept. Copying license files is not a license
# review: check each set's terms before redistributing it.
#
# Exit status: 0 when every requested set was installed, 1 when any failed,
# 2 for usage errors. Checkouts go to a private temporary directory.

set -u  # undefined variables are errors; failures are handled per set

usage() {
  echo "usage: $0 --dest DIR [--include-ja]" >&2
}

DEST=""
INCLUDE_JA=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest)
      if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
        echo "error: --dest needs a directory" >&2; usage; exit 2
      fi
      DEST="$2"; shift 2 ;;
    --dest=*)
      DEST="${1#--dest=}"
      if [[ -z "$DEST" ]]; then echo "error: --dest needs a directory" >&2; usage; exit 2; fi
      shift ;;
    --include-ja) INCLUDE_JA=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "$DEST" ]]; then
  echo "error: --dest is required" >&2; usage; exit 2
fi
if ! command -v git >/dev/null 2>&1; then
  echo "error: git is required" >&2; exit 2
fi
if ! mkdir -p "$DEST" || ! DEST="$(cd "$DEST" && pwd)"; then
  echo "error: cannot use --dest '$DEST'" >&2; exit 2
fi
if ! WORK="$(mktemp -d "${TMPDIR:-/tmp}/mlnorm-hunspell.XXXXXX")"; then
  echo "error: cannot create a temporary directory" >&2; exit 2
fi

# Remove this run's checkouts and staging directories; put back any set that
# was moved aside but not replaced (an interrupted swap).
cleanup() {
  rm -rf "$WORK"
  local d lang
  for d in "$DEST"/.stage-*."$$".*; do
    [[ -e "$d" ]] && rm -rf "$d"
  done
  for d in "$DEST"/.old-*."$$"; do
    [[ -e "$d" ]] || continue
    lang="${d##*/.old-}"; lang="${lang%."$$"}"
    if [[ -e "$DEST/$lang" ]]; then rm -rf "$d"; else mv "$d" "$DEST/$lang"; fi
  done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

INSTALLED=()
FAILED=()

fail() {  # LANG REASON
  echo "  [FAIL] $1 — $2"
  FAILED+=("$1")
}

json_str() {
  local s="$1"
  s="${s//\\/\\\\}"; s="${s//\"/\\\"}"
  printf '"%s"' "$s"
}

# clone NAME URL [SPARSE_DIR...]: sets REPO_DIR and REPO_SHA, or returns 1.
clone() {
  local name="$1" url="$2"; shift 2
  local dir="$WORK/$name" log="$WORK/$name.log"
  git clone --quiet --depth 1 --filter=blob:none --sparse "$url" "$dir" >"$log" 2>&1 || return 1
  if [[ $# -gt 0 ]]; then
    git -C "$dir" sparse-checkout set "$@" >>"$log" 2>&1 || return 1
  fi
  REPO_SHA="$(git -C "$dir" rev-parse HEAD 2>>"$log")" || return 1
  [[ -n "$REPO_SHA" ]] || return 1
  REPO_DIR="$dir"
}

# install_set LANG URL SHA REPO_DIR DIC AFF: DIC/AFF are paths inside REPO_DIR.
# The new set is staged completely, then swapped in for the old one.
install_set() {
  local lang="$1" url="$2" sha="$3" repo="$4" dic="$5" aff="$6"
  if [[ ! -f "$repo/$dic" || ! -f "$repo/$aff" ]]; then
    fail "$lang" "upstream .dic/.aff pair not found ($dic, $aff)"; return
  fi
  local stage
  if ! stage="$(mktemp -d "$DEST/.stage-$lang.$$.XXXXXX")"; then
    fail "$lang" "cannot create a staging directory in $DEST"; return
  fi
  if ! cp "$repo/$dic" "$stage/$lang.dic" || ! cp "$repo/$aff" "$stage/$lang.aff"; then
    rm -rf "$stage"; fail "$lang" "could not copy the .dic/.aff pair"; return
  fi

  # Upstream license and readme files next to the pair.
  local licenses=() f base
  shopt -s nocasematch
  for f in "$repo/$(dirname "$dic")"/*; do
    [[ -f "$f" ]] || continue
    base="$(basename "$f")"
    case "$base" in
      *licen[cs]e*|*copying*|readme*|notice*|*authors*)
        if [[ "$base" != "$lang.dic" && "$base" != "$lang.aff" ]] && cp "$f" "$stage/$base"; then
          licenses+=("$base")
        fi ;;
    esac
  done
  shopt -u nocasematch

  local files="" sep=""
  for f in ${licenses[@]+"${licenses[@]}"}; do files+="$sep$(json_str "$f")"; sep=", "; done
  if ! {
    printf '{\n'
    printf '  "source": "hunspell",\n'
    printf '  "lang": %s,\n' "$(json_str "$lang")"
    printf '  "repository": %s,\n' "$(json_str "$url")"
    printf '  "commit": %s,\n' "$(json_str "$sha")"
    printf '  "dic": %s,\n' "$(json_str "$dic")"
    printf '  "aff": %s,\n' "$(json_str "$aff")"
    printf '  "license_files": [%s],\n' "$files"
    printf '  "license_reviewed": false,\n'
    printf '  "retrieved_utc": %s\n' "$(json_str "$(date -u +%Y-%m-%dT%H:%M:%SZ)")"
    printf '}\n'
  } >"$stage/SOURCE.json"; then
    rm -rf "$stage"; fail "$lang" "could not write SOURCE.json"; return
  fi

  local old=""
  if [[ -e "$DEST/$lang" ]]; then
    old="$DEST/.old-$lang.$$"
    if ! mv "$DEST/$lang" "$old"; then
      rm -rf "$stage"; fail "$lang" "could not move the existing set aside"; return
    fi
  fi
  if mv "$stage" "$DEST/$lang"; then
    [[ -n "$old" ]] && rm -rf "$old"
    echo "  [OK]   $lang (${sha:0:12})"
    INSTALLED+=("$lang")
  else
    [[ -n "$old" ]] && mv "$old" "$DEST/$lang"
    rm -rf "$stage"; fail "$lang" "could not install; the existing set is kept"
  fi
}

# -----------------------------------------------------------------------
# wooorm/dictionaries — 10 European languages and Turkish
# -----------------------------------------------------------------------
WOOORM_URL="https://github.com/wooorm/dictionaries.git"
WOOORM_LANGS=(en es hr da de it nl sl sr tr)
SPARSE=()
for lang in "${WOOORM_LANGS[@]}"; do SPARSE+=("dictionaries/$lang"); done

echo "==> wooorm/dictionaries"
if clone wooorm "$WOOORM_URL" "${SPARSE[@]}"; then
  for lang in "${WOOORM_LANGS[@]}"; do
    install_set "$lang" "$WOOORM_URL" "$REPO_SHA" "$REPO_DIR" \
      "dictionaries/$lang/index.dic" "dictionaries/$lang/index.aff"
  done
else
  for lang in "${WOOORM_LANGS[@]}"; do fail "$lang" "could not clone $WOOORM_URL"; done
fi

# -----------------------------------------------------------------------
# LibreOffice/dictionaries — id, vi, ko, th
# -----------------------------------------------------------------------
LO_URL="https://github.com/LibreOffice/dictionaries.git"
echo ""
echo "==> LibreOffice/dictionaries"
if clone libreoffice "$LO_URL" id vi ko_KR th_TH; then
  install_set id "$LO_URL" "$REPO_SHA" "$REPO_DIR" id/id_ID.dic id/id_ID.aff
  install_set vi "$LO_URL" "$REPO_SHA" "$REPO_DIR" vi/vi_VN.dic vi/vi_VN.aff
  install_set ko "$LO_URL" "$REPO_SHA" "$REPO_DIR" ko_KR/ko_KR.dic ko_KR/ko_KR.aff
  install_set th "$LO_URL" "$REPO_SHA" "$REPO_DIR" th_TH/th_TH.dic th_TH/th_TH.aff
else
  for lang in id vi ko th; do fail "$lang" "could not clone $LO_URL"; done
fi

# -----------------------------------------------------------------------
# Japanese — opt-in community dictionary, no declared license
# -----------------------------------------------------------------------
JA_URL="https://github.com/Ajatt-Tools/hunspell-ja.git"
echo ""
if $INCLUDE_JA; then
  echo "==> Ajatt-Tools/hunspell-ja (redistribution rights unverified)"
  if clone ja "$JA_URL"; then
    install_set ja "$JA_URL" "$REPO_SHA" "$REPO_DIR" ja_JP.dic ja_JP.aff
  else
    fail ja "could not clone $JA_URL"
  fi
else
  echo "==> ja not requested (pass --include-ja)"
fi

# -----------------------------------------------------------------------
# Summary: the sets of this run only
# -----------------------------------------------------------------------
echo ""
echo "=== Summary ==="
echo "Installed (${#INSTALLED[@]}): ${INSTALLED[*]-}"
echo "Failed (${#FAILED[@]}): ${FAILED[*]-}"
echo "Destination: $DEST"
echo "Licenses: copied where found, not reviewed (see each SOURCE.json)."
if [[ ${#FAILED[@]} -gt 0 ]]; then
  exit 1
fi
exit 0
