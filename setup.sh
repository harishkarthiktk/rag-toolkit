#!/usr/bin/env bash
# One-time toolkit setup: build the venv, install deps, create the ~/.rag-toolkit
# symlink and the global state directories.
#
# The ambient interpreter is deliberately ignored. torch/txtai wheels are not
# reliably available for the newest CPython, so the venv is pinned to 3.12.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PY_PIN="3.12"
LINK="$HOME/.rag-toolkit"
CONFIG_DIR="$HOME/.config/rag-toolkit"
CACHE_DIR="$HOME/.cache/rag-toolkit"

cd "$REPO"

# --- venv -------------------------------------------------------------------
if command -v uv >/dev/null 2>&1; then
  echo "setup: uv found, provisioning Python $PY_PIN"
  uv venv --python "$PY_PIN" .venv
  VENV_PY="$REPO/.venv/bin/python"
  uv pip install --python "$VENV_PY" -r requirements.txt
elif command -v python3.12 >/dev/null 2>&1 || command -v python3.10 >/dev/null 2>&1; then
  FALLBACK="$(command -v python3.12 || command -v python3.10)"
  echo "setup: uv not found, falling back to $FALLBACK"
  "$FALLBACK" -m venv .venv
  ./.venv/bin/python -m pip install --upgrade pip
  ./.venv/bin/python -m pip install -r requirements.txt
else
  cat >&2 <<'MSG'
setup: no usable Python found.

This toolkit needs Python 3.10-3.12. Torch and txtai wheels are not reliably
published for newer CPython, so the ambient interpreter is not used.

Install one of:
  brew install uv          # preferred, fetches the pinned interpreter itself
  brew install python@3.12

Then re-run ./setup.sh
MSG
  exit 1
fi

# --- OpenMP dedupe ----------------------------------------------------------
# torch and faiss each vendor their own libomp.dylib. Loading both aborts the
# process on macOS ("OMP: Error #15"), which makes `import txtai` fail outright.
# Collapse to a single runtime by pointing every other copy at torch's.
# The usual workaround, KMP_DUPLICATE_LIB_OK=TRUE, is documented as unsafe and
# can silently produce wrong results, so it is deliberately not used here.
SITE="$(./.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
TORCH_OMP="$SITE/torch/lib/libomp.dylib"
if [ -f "$TORCH_OMP" ]; then
  while IFS= read -r omp; do
    [ "$omp" = "$TORCH_OMP" ] && continue
    [ -L "$omp" ] && continue
    echo "setup: deduping OpenMP runtime -> ${omp#$SITE/}"
    ln -sf "$TORCH_OMP" "$omp"
  done < <(find "$SITE" -name "libomp.dylib" -not -path "*/torch/lib/*" 2>/dev/null)
fi

# --- global state -----------------------------------------------------------
mkdir -p "$CONFIG_DIR" "$CACHE_DIR"

if [ ! -f "$CONFIG_DIR/defaults.yaml" ]; then
  cp "$REPO/rag_toolkit/templates/defaults.yaml" "$CONFIG_DIR/defaults.yaml"
  echo "setup: wrote $CONFIG_DIR/defaults.yaml"
fi

# --- entry point ------------------------------------------------------------
chmod +x "$REPO/rag"

if [ -L "$LINK" ]; then
  CURRENT="$(readlink "$LINK")"
  if [ "$CURRENT" != "$REPO" ]; then
    echo "setup: repointing $LINK ($CURRENT -> $REPO)"
    ln -sfn "$REPO" "$LINK"
  fi
elif [ -e "$LINK" ]; then
  echo "setup: ERROR $LINK exists and is not a symlink. Refusing to overwrite." >&2
  echo "setup: move it aside, then re-run ./setup.sh" >&2
  exit 1
else
  ln -s "$REPO" "$LINK"
  echo "setup: linked $LINK -> $REPO"
fi

cat <<MSG

setup: done.
  entry point   $LINK/rag
  model cache   $CACHE_DIR
  user config   $CONFIG_DIR/defaults.yaml

Add to your shell rc:
  alias rag='$LINK/rag'
MSG
