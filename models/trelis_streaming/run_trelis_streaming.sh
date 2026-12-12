#!/bin/bash
# Benchmark Trelis/streaming-transcription-1 on the Indic ASR leaderboard (Hindi and Indian English).
# Usage:  bash models/trelis_streaming/run_trelis_streaming.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

VENV="${VENV:-${SCRIPT_DIR}/.venv}"
if [[ ! -x "${VENV}/bin/python" ]]; then
    uv venv "${VENV}" --python "${PYTHON_VERSION:-3.11}"
    uv pip install --python "${VENV}/bin/python" --torch-backend="${TORCH_BACKEND:-auto}" -r "${SCRIPT_DIR}/requirements.txt"
fi
PY="${VENV}/bin/python"

MODEL_ID="${MODEL_ID:-Trelis/streaming-transcription-1}"
BATCH_SIZE="${BATCH_SIZE:-32}"
DATASETS="${DATASETS:-ringg_asr vaani}"
DEVICE="${DEVICE:-cuda:0}"
RESULTS_DIR="${RESULTS_DIR:-${REPO_ROOT}/results}"
EXTRA_ARGS=()
[[ -n "${MAX_SAMPLES:-}" ]] && EXTRA_ARGS+=(--max_samples "${MAX_SAMPLES}")

"${PY}" "${SCRIPT_DIR}/run_eval.py" \
    --model_id "${MODEL_ID}" \
    --datasets ${DATASETS} \
    --batch_size "${BATCH_SIZE}" \
    --device "${DEVICE}" \
    --results_dir "${RESULTS_DIR}" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} "$@"

"${PY}" -m indic_asr.score --results_dir "${RESULTS_DIR}"
