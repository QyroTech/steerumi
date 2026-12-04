#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$ROOT/../.." && pwd)"
if [[ -n "${DAGGER_ENV_FILE:-}" && "$DAGGER_ENV_FILE" != /* ]]; then
  export DAGGER_ENV_FILE="$PWD/$DAGGER_ENV_FILE"
fi

if [[ -n "${ONE_SERVER_PYTHON:-}" ]]; then
  PY="$ONE_SERVER_PYTHON"
  if [[ "$PY" == */* && "$PY" != /* ]]; then PY="$PWD/$PY"; fi
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
elif [[ -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
  PY="$PROJECT_ROOT/.venv/bin/python"
else
  PY=python3
fi
if [[ "$PY" != */* ]]; then PY="$(command -v "$PY" || true)"; fi
if [[ -z "$PY" || ! -x "$PY" ]]; then
  printf 'Python not found. Run uv sync --locked or set ONE_SERVER_PYTHON.\n' >&2
  exit 1
fi

cd "$ROOT"
export PYTHONPATH="$ROOT/..${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" -m server.src "$@"
