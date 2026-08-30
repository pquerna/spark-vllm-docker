#!/bin/bash
set -euo pipefail

SWAPPINESS_PATH="${SWAPPINESS_PATH:-/proc/sys/vm/swappiness}"
SWAPS_PATH="${SWAPS_PATH:-/proc/swaps}"
if [ ! -r "$SWAPS_PATH" ]; then
    echo "[glm53-host-memory] cannot read $SWAPS_PATH" >&2
    exit 1
fi

active_swap=""
{
    IFS= read -r _
    IFS= read -r active_swap || true
} < "$SWAPS_PATH"
if [ -z "$active_swap" ]; then
    echo "[glm53-host-memory] active swap is required for GLM-5.3 marlin repacking" >&2
    exit 1
fi

if [ ! -r "$SWAPPINESS_PATH" ]; then
    echo "[glm53-host-memory] cannot read $SWAPPINESS_PATH" >&2
    exit 1
fi

current="$(cat "$SWAPPINESS_PATH")"
if [ "$current" != "0" ]; then
    if ! printf '0\n' > "$SWAPPINESS_PATH"; then
        echo "[glm53-host-memory] vm.swappiness must be 0; launch the recipe with the default privileged containers" >&2
        exit 1
    fi
fi

current="$(cat "$SWAPPINESS_PATH")"
if [ "$current" != "0" ]; then
    echo "[glm53-host-memory] vm.swappiness is $current after update; refusing to launch" >&2
    exit 1
fi

echo "[glm53-host-memory] active swap and vm.swappiness=0 verified"
