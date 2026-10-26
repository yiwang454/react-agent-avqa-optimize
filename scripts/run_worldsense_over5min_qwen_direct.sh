#!/usr/bin/env bash
set -euo pipefail

# WorldSense Experiment D: one direct Qwen answer per >5-minute question.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/mnt/ceph_rbd/applications/anaconda3/envs/react-avqa-dspy/bin/python}"
MODEL_CONFIG="${MODEL_CONFIG:-${REPO_DIR}/DSPy/dspy_avqa/yamls/config_AVUT_qwen_api_latest.yaml}"
INPUT_JSONL="${INPUT_JSONL:-/mnt/ceph_rbd/data/avqa_project/WorldSense/worldsense_test_cut_over5min_379.jsonl}"
OUTPUT_JSONL="${OUTPUT_JSONL:-/mnt/ceph_rbd/data/avqa_project/WorldSense/worldsense_over5min_qwen38omni_flash/experiment_D_direct/output_test.jsonl}"

"${PYTHON_BIN}" - "${REPO_DIR}" "${MODEL_CONFIG}" "${INPUT_JSONL}" "${OUTPUT_JSONL}" <<'PY'
import json
import os
from pathlib import Path
import re
import sys
import time

import yaml

repo, model_config, input_jsonl, output_jsonl = map(Path, sys.argv[1:])
sys.path.insert(0, str(repo / 'DSPy'))
from dspy_avqa.data import build_input_state
from dspy_avqa.qwen3omni_api import parse_qwen_content
from dspy_avqa.runner import load_perception_config_yaml
from dspy_avqa.tools import call_qwen_perception, consume_last_perception_metadata

model = yaml.safe_load(model_config.read_text(encoding='utf-8'))['model']
for source, target in (('qwen_model', 'QWEN_MODEL'), ('qwen_base_url', 'QWEN_BASE_URL'), ('qwen_api_key', 'QWEN_API_KEY')):
    os.environ[target] = str(model[source])
os.environ['QWEN_MEDIA_URL_MODE'] = 'data_url'
os.environ.pop('QWEN_REPETITION_PENALTY', None)
load_perception_config_yaml(repo / 'DSPy/dspy_avqa/yamls/config_worldsense_qwen38_qa.yaml')

cuts = [json.loads(line) for line in input_jsonl.open(encoding='utf-8') if line.strip()]
if len(cuts) != 379:
    raise SystemExit(f'Expected 379 questions; found {len(cuts)}')
output_jsonl.parent.mkdir(parents=True, exist_ok=True)
completed = set()
if output_jsonl.exists():
    completed = {str(json.loads(line)['question_id']) for line in output_jsonl.open(encoding='utf-8') if line.strip()}

for index, cut in enumerate(cuts, 1):
    state = build_input_state(cut, None)
    question_id = state['question_id']
    if question_id in completed:
        continue
    prompt = ('Your task is to accurately answer the multiple-choice question based on the video.\n'
              f"Question: {state['question']}\nChoices:\n"
              + '\n'.join(map(str, state['options']))
              + '\nYour answer should be a single capital letter: A, B, C, or D.')
    result = {'question_id': question_id, 'model': model['qwen_model']}
    started = time.monotonic()
    try:
        response = call_qwen_perception(state['video_path'], state['audio_path'], prompt)
        _, prediction = parse_qwen_content(response)
        metadata = consume_last_perception_metadata()
        result.update(response=response, prediction=prediction or None,
                      token_usage=metadata.get('token_usage'),
                      status='complete' if prediction else 'invalid_answer')
    except Exception as exc:
        # Provider exceptions can contain credential-bearing connection details.
        result.update(status='error', error_type=type(exc).__name__)
    answer = cut['supervisions'][0]['custom'].get('answer')
    match = re.search(r'\b([ABCD])\b', str(answer).upper())
    result['gold_answer'] = match.group(1) if match else answer
    result['correct'] = result.get('prediction') == result['gold_answer']
    result['latency_seconds'] = round(time.monotonic() - started, 3)
    with output_jsonl.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(result, ensure_ascii=False) + '\n')
    print(f"{index}/379 {question_id}: {result['status']}", flush=True)
PY
