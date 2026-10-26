#!/usr/bin/env bash
set -euo pipefail

# WorldSense Experiment 11: o3 medium planner with live Qwen caption/QA tools.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/mnt/ceph_rbd/applications/anaconda3/envs/react-avqa-dspy/bin/python}"
MODEL_CONFIG="${MODEL_CONFIG:-${REPO_DIR}/DSPy/dspy_avqa/yamls/config_AVUT_qwen_api_latest.yaml}"
INPUT_JSONL="${INPUT_JSONL:-/mnt/ceph_rbd/data/avqa_project/WorldSense/worldsense_test_cut_over5min_379.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/ceph_rbd/data/avqa_project/WorldSense/worldsense_over5min_qwen38omni_flash/experiment_11_o3_basic_tools}"

if [ -f "${ENV_FILE:-${REPO_DIR}/.env}" ]; then
  set -a
  source "${ENV_FILE:-${REPO_DIR}/.env}"
  set +a
fi
: "${ELM_API_KEY:?Set ELM_API_KEY for the GPT o3 planner.}"
export PLANNER_API_KEY="${ELM_API_KEY}"
unset DEEPSEEK_API_KEY DEEPSEEK_TOKEN DEEPSEEK_BASE_URL DEEPSEEK_API_BASE PLANNER_API_BASE

# Read credentials without copying them into sampling YAMLs or the command line.
mapfile -d '' -t qwen_connection < <("${PYTHON_BIN}" -c '
import sys, yaml
m = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))["model"]
sys.stdout.buffer.write(("\0".join(str(m[k]) for k in ("qwen_model", "qwen_base_url", "qwen_api_key")) + "\0").encode())
' "${MODEL_CONFIG}")
if [ "${#qwen_connection[@]}" -ne 3 ] || [ -z "${qwen_connection[2]}" ]; then
  echo "Qwen model connection is missing in ${MODEL_CONFIG}" >&2
  exit 1
fi
export QWEN_MODEL="${qwen_connection[0]}" QWEN_BASE_URL="${qwen_connection[1]}" QWEN_API_KEY="${qwen_connection[2]}"
export QWEN_MEDIA_URL_MODE=data_url
unset QWEN_REPETITION_PENALTY
export PERCEPTION_MODEL=qwen CAPTIONER_MODEL=qwen
export DSPY_AVQA_ALLOWED_TOOLS=ask_caption,ask_perception

[ "$(wc -l < "${INPUT_JSONL}")" -eq 379 ] || { echo "Expected 379 questions in ${INPUT_JSONL}" >&2; exit 1; }
mkdir -p "${OUTPUT_DIR}"
cd "${REPO_DIR}"
exec "${PYTHON_BIN}" DSPy/avqa_dspy_impl.py \
  --input-jsonl "${INPUT_JSONL}" \
  --output-jsonl "${OUTPUT_DIR}/output_test.jsonl" \
  --output-dir "${OUTPUT_DIR}" \
  --max-turns 6 \
  --inference-num-threads "${INFERENCE_NUM_THREADS:-4}" \
  --inference-batch-size "${INFERENCE_BATCH_SIZE:-4}" \
  --planner-config-yaml "${REPO_DIR}/DSPy/dspy_avqa/yamls/reasoner_elm_o3_medium.yaml" \
  --perception-model qwen \
  --perception-config-yaml "${REPO_DIR}/DSPy/dspy_avqa/yamls/config_worldsense_qwen38_qa.yaml" \
  --captioner-config-yaml "${REPO_DIR}/DSPy/dspy_avqa/yamls/config_worldsense_qwen38_captioner.yaml" \
  --prompt-yaml "${REPO_DIR}/DSPy/dspy_avqa/yamls/daily_qa_prompt_v8_free_react_caption_in_task.yaml" \
  --allowed-tools ask_caption,ask_perception \
  --ignore-audio-caption-dir \
  --signature-in-system-prompt \
  --caption-placement task \
  --print-config
