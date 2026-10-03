#!/bin/bash
set -euo pipefail

# The image contains SM121 extensions; the pinned launcher supplies its Python overlays.
SOURCE_COMMIT=6f7d1590ad49a2b8995188e45d7b9db31e677452
SOURCE_SHA256=9c404eed26a33211b7f2a35a1aea5f0eb4104595013a1df53df5ee302caaad9f
SOURCE_URL="https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-EXL3-2x-DGX-Sparks/archive/$SOURCE_COMMIT.tar.gz"
TMP_DIR=$(mktemp -d)
trap 'rm -rf -- "$TMP_DIR"' EXIT
curl --fail --silent --show-error --location "$SOURCE_URL" --output "$TMP_DIR/source.tar.gz"
printf '%s  %s\n' "$SOURCE_SHA256" "$TMP_DIR/source.tar.gz" | sha256sum --check --status
tar -xzf "$TMP_DIR/source.tar.gz" -C "$TMP_DIR" --strip-components=1
mkdir -p /opt/dsv41
cp "$TMP_DIR"/overlay/*.py /opt/dsv41/
cp "$TMP_DIR/files/chat_template.jinja" "$TMP_DIR/files/exl3_k_map.json" /opt/dsv41/

SITE=$(python3 -c 'import importlib.util; print(next(iter(importlib.util.find_spec("vllm").submodule_search_locations)))')
export GLM53_DETOKENIZER_PY="$SITE/v1/engine/detokenizer.py"
export GLM53_SCHEDULER_PY="$SITE/v1/core/sched/scheduler.py"
export GLM53_SPINWAIT_TARGET="$SITE/distributed/device_communicators/shm_broadcast.py"
export GLM53_XGRAMMAR_BACKEND_PY="$SITE/v1/structured_output/backend_xgrammar.py"
export GLM53_XGRAMMAR_MANAGER_PY="$SITE/v1/structured_output/__init__.py"
export GLM53_SUPPRESS_STOPS_IN_REASONING=1
export GLM53_MIXED_PREFILL_CHUNK=0
export GLM53_INDEXER_WORKSPACE=stock
export GLM53_SPINWAIT_MS=stock
cp /opt/dsv41/exl3.py "$SITE/model_executor/layers/quantization/exl3.py"
for patch in patch_model_overrides patch_exl3_packed_names patch_exl3_lm_head \
    patch_engram_secondary patch_engram_file patch_suppress_stops_in_reasoning \
    patch_scheduler_decode_floor patch_xgrammar_termination patch_spinwait \
    patch_responses_content_types patch_h2d_stage patch_sm120_block64 patch_memory_log; do
    python3 "/opt/dsv41/$patch.py"
done

python3 - <<'PY'
import torch
import exllamav3_ext
import exl3_fat_moe_ext
from pathlib import Path
assert hasattr(exllamav3_ext, "exl3_moe"), "SM121 EXL3 MoE extension missing"
assert int(exl3_fat_moe_ext.exl3_fat_moe_abi()) == 2, "incompatible grouped MoE ABI"
assert Path('/opt/dsv41/librow_store.so').is_file(), "Engram row-store extension missing"
print('[deepseek-v41-exl3] pinned overlays and compiled extensions ready')
PY
