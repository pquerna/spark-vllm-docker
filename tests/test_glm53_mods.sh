#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(dirname "$(realpath "$0")")"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

TOPK_PATCH="$PROJECT_DIR/mods/glm53-sm121-topk/patch_topk.py"
HOST_MEMORY_MOD="$PROJECT_DIR/mods/glm53-host-memory/run.sh"

make_topk_fixture() {
    local root="$1"
    mkdir -p "$root/model_executor/layers"
    cat > "$root/model_executor/layers/sparse_attn_indexer_kpool.py" << 'PY'
class Indexer:
    def choose_topk(self, current_platform, select_k, torch):
        if (
            current_platform.is_cuda()
            and select_k in (512, 1024, 2048)
        ):
            return "persistent"
        return "fallback"
PY
}

fixture="$TMP_DIR/vllm"
make_topk_fixture "$fixture"
VLLM_PACKAGE_ROOT="$fixture" python3 "$TOPK_PATCH"
patched="$fixture/model_executor/layers/sparse_attn_indexer_kpool.py"
if [ "$(grep -Fc 'multi_processor_count >= 78' "$patched")" -ne 1 ]; then
    echo "[FAIL] top-k patch did not add exactly one SM-count guard" >&2
    exit 1
fi
VLLM_PACKAGE_ROOT="$fixture" python3 "$TOPK_PATCH" | grep -Fq 'already applied'
python3 -m py_compile "$patched"

singleline_fixture="$TMP_DIR/singleline-vllm"
mkdir -p "$singleline_fixture/model_executor/layers"
cat > "$singleline_fixture/model_executor/layers/sparse_attn_indexer_kpool.py" << 'PY'
class Indexer:
    def choose_topk(self, current_platform, select_k, torch):
        if current_platform.is_cuda() and select_k in (512, 1024, 2048):
            return "persistent"
        return "fallback"
PY
VLLM_PACKAGE_ROOT="$singleline_fixture" python3 "$TOPK_PATCH"
singleline_patched="$singleline_fixture/model_executor/layers/sparse_attn_indexer_kpool.py"
if [ "$(grep -Fc 'multi_processor_count >= 78' "$singleline_patched")" -ne 1 ]; then
    echo "[FAIL] top-k patch did not guard the pinned image's one-line source" >&2
    exit 1
fi
python3 -m py_compile "$singleline_patched"
VLLM_PACKAGE_ROOT="$singleline_fixture" python3 "$TOPK_PATCH" |
    grep -Fq 'already applied'

echo '[PASS] top-k patch is guarded and idempotent'

changed_fixture="$TMP_DIR/changed-vllm"
mkdir -p "$changed_fixture/model_executor/layers"
printf 'def choose_topk():\n    return "changed"\n' > \
    "$changed_fixture/model_executor/layers/sparse_attn_indexer_kpool.py"
if VLLM_PACKAGE_ROOT="$changed_fixture" python3 "$TOPK_PATCH" >/dev/null 2>&1; then
    echo "[FAIL] top-k patch accepted unknown source" >&2
    exit 1
fi

echo '[PASS] top-k patch rejects unknown source'

swappiness="$TMP_DIR/swappiness"
printf '60\n' > "$swappiness"
swaps="$TMP_DIR/swaps"
printf 'Filename\tType\tSize\tUsed\tPriority\n/swap.img\tfile\t16777212\t0\t-2\n' > "$swaps"
SWAPS_PATH="$swaps" SWAPPINESS_PATH="$swappiness" "$HOST_MEMORY_MOD" |
    grep -Fq 'active swap and vm.swappiness=0 verified'
if [ "$(cat "$swappiness")" != "0" ]; then
    echo "[FAIL] host-memory mod did not set swappiness to zero" >&2
    exit 1
fi
SWAPS_PATH="$swaps" SWAPPINESS_PATH="$swappiness" "$HOST_MEMORY_MOD" >/dev/null

echo '[PASS] host-memory preflight verifies active swap and swappiness'

no_swap="$TMP_DIR/no-swap"
printf 'Filename\tType\tSize\tUsed\tPriority\n' > "$no_swap"
if SWAPS_PATH="$no_swap" SWAPPINESS_PATH="$swappiness" \
    "$HOST_MEMORY_MOD" >/dev/null 2>&1; then
    echo "[FAIL] host-memory preflight accepted disabled swap" >&2
    exit 1
fi

echo '[PASS] host-memory preflight rejects disabled swap'

if SWAPS_PATH="$swaps" SWAPPINESS_PATH="$TMP_DIR/missing" \
    "$HOST_MEMORY_MOD" >/dev/null 2>&1; then
    echo "[FAIL] host-memory preflight accepted a missing sysctl" >&2
    exit 1
fi

echo '[PASS] host-memory preflight fails closed'
