#!/usr/bin/env bash
# Start StreamScreen with the project's conda env. Extra args go to `python -m streamscreen`.
set -euo pipefail
cd "$(dirname "$0")"
exec "$HOME/miniconda3/envs/streamscreen/bin/python" -m streamscreen "${@:-run}"
