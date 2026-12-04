#!/usr/bin/env bash
# Start StreamScreen. Extra args go to `python -m streamscreen` (default: run).
# Python: $STREAMSCREEN_PYTHON, else a conda env named "streamscreen", else python3 on PATH.
set -euo pipefail
cd "$(dirname "$0")"
PY="${STREAMSCREEN_PYTHON:-}"
for c in "$HOME/miniconda3/envs/streamscreen/bin/python" "$HOME/anaconda3/envs/streamscreen/bin/python" \
         "${CONDA_PREFIX:-/nonexistent}/bin/python" "$(command -v python3 || true)"; do
  [ -z "$PY" ] && [ -x "$c" ] && PY="$c"
done
exec "$PY" -m streamscreen "${@:-run}"
