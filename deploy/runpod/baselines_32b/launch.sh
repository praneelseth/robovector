#!/bin/bash
set -eu -o pipefail
cd /workspace/project
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HOME=/workspace/hf
export UV_CACHE_DIR=/tmp/rv-uv-cache
export PYTHONPATH=/workspace/project/src:/workspace/project
MODEL=Qwen/Qwen3-VL-32B-Instruct
REV=0cfaf48183f594c314753d30a4c4974bc75f3ccb
snap=/workspace/model-cache/models--Qwen--Qwen3-VL-32B-Instruct/snapshots/$REV
uv venv --python 3.11 --managed-python /tmp/rv-env
PY=/tmp/rv-env/bin/python
uv run --no-project --python "$PY" --with huggingface-hub==0.34.3 python -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download(sys.argv[1],revision=sys.argv[2],cache_dir="/workspace/model-cache")' "$MODEL" "$REV" > /workspace/prefetch.log 2>&1 &
prefetch=$!
uv pip install --python "$PY" -r deploy/runpod/requirements.txt
wait "$prefetch"
"$PY" -c 'from robot_refusal.model_setup import setup_model; import sys; setup_model(sys.argv[1],"/workspace/model-cache",sys.argv[2])' "$MODEL" "$REV"
"$PY" baseline.py /workspace/results
