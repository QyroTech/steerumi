#!/usr/bin/env bash
# Start or manage a UMI pi05 HTTP policy service.
# Configure model paths and inference settings through environment variables.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE="$ROOT/code"
PY="${VENV_PY:-$ROOT/env/venv/bin/python}"
ENTRY="${ENTRY:-policy/pi05_dagger_service.py}"
LOG="$ROOT/logs/service_${PORT:-18790}.log" PID="$ROOT/logs/service_${PORT:-18790}.pid"
export CKPT="${CKPT:-$ROOT/ckpt/mt18post_rtc_d24/epoch_4}"
export CONFIG="${CONFIG:-pi05_umi_dual_mt18post_rtc_d24}"
export OPENPI_ROOT="${OPENPI_ROOT:-$CODE/openpi_mt18post_rtc_d24}"
export UMI_INFER="${UMI_INFER:-$ROOT/policy/umi_inference}"
export NORM_STATS="${NORM_STATS:-$CKPT/assets/umi_dual_mt18_20d/norm_stats.json}"
export HOST="${HOST:-127.0.0.1}" PORT="${PORT:-18790}"
export PROMPT="${PROMPT:-Fold the cloths.}" N_SAMPLES="${N_SAMPLES:-10}"
# RTC prefill requires a committed action prefix; it is disabled by default.
export STATE_DROPOUT_PROB="${STATE_DROPOUT_PROB:-0}" INCLUDE_INTER_GRIPPER="${INCLUDE_INTER_GRIPPER:-0}"
export RTC_ACTION_CONDITIONING="${RTC_ACTION_CONDITIONING:-1}" RTC_PREFILL_STEPS="${RTC_PREFILL_STEPS:-0}"
export CKPT_ASSETS=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONPATH="$CODE/vendor/python_deps:$OPENPI_ROOT/src:$OPENPI_ROOT/packages/openpi-client/src:$UMI_INFER:$CODE/lerobot${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$ROOT/logs"
case "${1:-bg}" in
  fg) exec "$PY" "$ROOT/$ENTRY" ;;
  bg)
    if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then echo "already running pid $(cat "$PID")"; exit 0; fi
    (setsid nohup "$PY" "$ROOT/$ENTRY" > "$LOG" 2>&1 & echo $! > "$PID")
    echo "started pid $(cat "$PID"), log $LOG; wait for [ready]" ;;
  stop) [ -f "$PID" ] && kill "$(cat "$PID")" 2>/dev/null && echo stopped || echo "not running" ;;
  status) curl -s -m 3 "http://$HOST:$PORT/health" || echo "down"; echo ;;
  *) echo "usage: $0 [bg|fg|stop|status]"; exit 2 ;;
esac
