#!/usr/bin/env bash
set -euo pipefail

# Daily planner jobs run concurrently with one WorldSense planner job.
# This keeps WorldSense's total active question workers at or below three.
# All Experiment 11 jobs finish before any Experiment 12 job starts.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/mnt/ceph_rbd/applications/anaconda3/envs/react-avqa-dspy-gepa0027/bin/python}"
ENV_FILE="${ENV_FILE:-${REPO_DIR}/.env}"
if [[ -f "${ENV_FILE}" ]]; then
  set -a
  source "${ENV_FILE}"
  set +a
fi
[[ -x "${PYTHON_BIN}" ]] || { echo "Python not executable: ${PYTHON_BIN}" >&2; exit 1; }
: "${GEMINI_API_KEY:?Set GEMINI_API_KEY for the Gemini planner and tools}"

QWEN_CONNECTION_YAML="${QWEN_CONNECTION_YAML:-${REPO_DIR}/DSPy/dspy_avqa/yamls/config_AVUT_qwen_api_latest.yaml}"
[[ -f "${QWEN_CONNECTION_YAML}" ]] || { echo "Missing ${QWEN_CONNECTION_YAML}" >&2; exit 1; }
# Keep credentials out of argv, generated YAML, and logs.
mapfile -d '' -t qwen_connection < <("${PYTHON_BIN}" -c '
import sys, yaml
model = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))["model"]
sys.stdout.buffer.write(("\0".join(str(model[k]) for k in ("qwen_model", "qwen_base_url", "qwen_api_key")) + "\0").encode())
' "${QWEN_CONNECTION_YAML}")
[[ ${#qwen_connection[@]} -eq 3 && -n ${qwen_connection[2]} ]] || { echo "Qwen connection incomplete" >&2; exit 1; }
[[ ${qwen_connection[1]} == "https://dashscope-intl.aliyuncs.com/compatible-mode/v1" ]] || {
  echo "Qwen base URL differs from the requested DashScope international endpoint" >&2; exit 1;
}
[[ ${qwen_connection[0]} == qwen3.8-omni-flash ]] || { echo "Unexpected Qwen model in config" >&2; exit 1; }

DAILY_INPUT="${DAILY_INPUT:-/mnt/ceph_rbd/data/avqa_project/daily_omni/daily_omni_cuts_selectedVal125.jsonl}"
WORLDSENSE_INPUT="${WORLDSENSE_INPUT:-/mnt/ceph_rbd/data/avqa_project/WorldSense/worldsense_test_cut_over5min_379.jsonl}"
DAILY_CACHE="${DAILY_CACHE:-/mnt/ceph_rbd/data/avqa_project/daily_omni/daily_omni_caption_cache_v8_gemini_from3repeats}"
WORLDSENSE_CACHE="${WORLDSENSE_CACHE:-/mnt/ceph_rbd/data/avqa_project/WorldSense/worldsense_caption_gemini25flash_whole_video_timestamp3/caption_cache}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_DIR}/artifacts/results/omni_planners_val125_worldsense379}"
LOG_ROOT="${LOG_ROOT:-${REPO_DIR}/scripts/logs/omni_planners_val125_worldsense379}"
DAILY_WORKERS="${DAILY_WORKERS:-6}"
WORLDSENSE_WORKERS="${WORLDSENSE_WORKERS:-3}"
MAX_TURNS="${MAX_TURNS:-6}"

for value in "${DAILY_WORKERS}" "${WORLDSENSE_WORKERS}" "${MAX_TURNS}"; do
  [[ "${value}" =~ ^[1-9][0-9]*$ ]] || { echo "Workers and max turns must be positive integers" >&2; exit 2; }
done
(( WORLDSENSE_WORKERS <= 3 )) || { echo "WORLDSENSE_WORKERS must be <= 3" >&2; exit 2; }

check_input() {
  local input=$1 expected=$2 actual
  [[ -f "${input}" ]] || { echo "Missing input: ${input}" >&2; exit 1; }
  actual=$(awk 'NF { n++ } END { print n+0 }' "${input}")
  [[ ${actual} -eq ${expected} ]] || { echo "Expected ${expected} rows, found ${actual}: ${input}" >&2; exit 1; }
}
check_input "${DAILY_INPUT}" 125
check_input "${WORLDSENSE_INPUT}" 379
for file in "${DAILY_CACHE}/manifest.json" "${WORLDSENSE_CACHE}/manifest.json" \
  "${REPO_DIR}/DSPy/dspy_avqa/yamls/daily_qa_prompt_v8_free_react_caption_in_task.yaml" \
  "${REPO_DIR}/DSPy/dspy_avqa/yamls/daily_qa_prompt_v10_free_react_omni_clip_perceive_in_task.yaml"; do
  [[ -f "${file}" ]] || { echo "Missing required file: ${file}" >&2; exit 1; }
done

run_job() (
  set -euo pipefail
  local exp=$1 planner=$2 benchmark=$3 input cache workers planner_yaml output_dir log_file tools prompt
  if [[ ${benchmark} == daily ]]; then
    input=${DAILY_INPUT}; cache=${DAILY_CACHE}; workers=${DAILY_WORKERS}
  else
    input=${WORLDSENSE_INPUT}; cache=${WORLDSENSE_CACHE}; workers=${WORLDSENSE_WORKERS}
  fi
  export GEMINI_API_BACKEND=legacy GEMINI_BASE_URL=https://api.openlux.ai
  export GEMINI_MODEL=gemini-2.5-flash CAPTIONER_GEMINI_MODEL=gemini-2.5-flash
  export GEMINI_RESPONSE_ERROR_SENSITIVE=false
  export PERCEPTION_MODEL=gemini CAPTIONER_MODEL=gemini
  export DSPY_PLANNER_LM_BACKEND=native_litellm
  unset DEEPSEEK_API_KEY DEEPSEEK_TOKEN DEEPSEEK_BASE_URL DEEPSEEK_API_BASE
  if [[ ${planner} == gemini38 ]]; then
    planner_yaml=${REPO_DIR}/DSPy/dspy_avqa/yamls/reasoner_gemini38_flash.yaml
    export PLANNER_API_KEY=${GEMINI_API_KEY} PLANNER_API_BASE=https://api.openlux.ai
  else
    planner_yaml=${REPO_DIR}/DSPy/dspy_avqa/yamls/reasoner_qwen38_omni_flash.yaml
    export PLANNER_API_KEY=${qwen_connection[2]} PLANNER_API_BASE=${qwen_connection[1]}
  fi
  cd "${REPO_DIR}"
  if [[ ${exp} == 11 ]]; then
    tools=ask_caption,ask_perception
    prompt=${REPO_DIR}/DSPy/dspy_avqa/yamls/daily_qa_prompt_v8_free_react_caption_in_task.yaml
  else
    tools=ask_caption,ask_perception,omni_clip_perception
    prompt=${REPO_DIR}/DSPy/dspy_avqa/yamls/daily_qa_prompt_v10_free_react_omni_clip_perceive_in_task.yaml
  fi
  output_dir=${OUTPUT_ROOT}/${benchmark}/${planner}/experiment_${exp}
  log_file=${LOG_ROOT}/${benchmark}_${planner}_experiment_${exp}.log
  cmd=("${PYTHON_BIN}" DSPy/avqa_dspy_impl.py
    --input-jsonl "${input}" --output-jsonl "${output_dir}/output_test.jsonl"
    --output-dir "${output_dir}" --max-turns "${MAX_TURNS}"
    --inference-num-threads "${workers}" --inference-batch-size "${workers}"
    --planner-config-yaml "${planner_yaml}"
    --perception-model gemini
    --perception-config-yaml "${REPO_DIR}/DSPy/dspy_avqa/yamls/config_gemini25_flash_env.yaml"
    --captioner-config-yaml "${REPO_DIR}/DSPy/dspy_avqa/yamls/config_gemini25_flash_env.yaml"
    --prompt-yaml "${prompt}" --allowed-tools "${tools}"
    --caption-cache-dir "${cache}" --caption-cache-scope first_call_only
    --ignore-audio-caption-dir --gemini-api-backend legacy
    --signature-in-system-prompt --caption-placement task --print-config)
  echo "${benchmark}/${planner}/experiment_${exp}: ${workers} workers; output ${output_dir}"
  if [[ ${DRY_RUN:-false} == true ]]; then
    printf 'Command:'; printf ' %q' "${cmd[@]}"; printf '\n'
  else
    mkdir -p "${output_dir}" "${LOG_ROOT}"
    "${cmd[@]}" 2>&1 | tee "${log_file}"
  fi
)

for exp in 11 12; do
  pids=()
  labels=()
  for planner in gemini38 qwen38; do
    run_job "${exp}" "${planner}" daily &
    pids+=("$!")
    labels+=("daily/${planner}")
  done
  status=0
  for planner in gemini38 qwen38; do
    if run_job "${exp}" "${planner}" worldsense; then
      echo "Completed experiment ${exp}: worldsense/${planner}"
    else
      echo "Failed experiment ${exp}: worldsense/${planner}" >&2
      status=1
    fi
  done
  for i in "${!pids[@]}"; do
    if wait "${pids[i]}"; then
      echo "Completed experiment ${exp}: ${labels[i]}"
    else
      echo "Failed experiment ${exp}: ${labels[i]}" >&2
      status=1
    fi
  done
  (( status == 0 )) || exit "${status}"
done
