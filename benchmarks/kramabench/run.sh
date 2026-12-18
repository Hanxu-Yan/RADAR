#!/usr/bin/env bash
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# Optional machine-local credentials and evaluation settings.
if [[ -f "${SCRIPT_DIR}/run.local.env" ]]; then
    source "${SCRIPT_DIR}/run.local.env"
fi
KRAMABENCH_DIR="${KRAMABENCH_DIR:-${REPO_ROOT}/Kramabench}"

HARNESS_PARENT="$(cd "$(dirname "${KRAMABENCH_DIR}")" && pwd)"
export PYTHONPATH="${REPO_ROOT}:${HARNESS_PARENT}${PYTHONPATH:+:${PYTHONPATH}}"

export OPENAI_API_KEY OPENAI_BASE_URL JUDGE_API_KEY JUDGE_BASE_URL
EVAL_MODEL="${EVAL_MODEL:-deepseek-v4-flash}"
export EXPLORE_MODEL="${EXPLORE_MODEL:-${EVAL_MODEL}}"
export AGENT_MODEL="${AGENT_MODEL:-${EVAL_MODEL}}"

export AGENT_MAX_STEPS="${AGENT_MAX_STEPS:-25}"
export AGENT_MAX_LATENCY_SEC="${AGENT_MAX_LATENCY_SEC:-1200}"
export EVAL_WORKERS="${EVAL_WORKERS:-4}"
export KRAMABENCH_DIR SUT_NAME ORACLE

exec python -m benchmarks.kramabench.runner "$@"
