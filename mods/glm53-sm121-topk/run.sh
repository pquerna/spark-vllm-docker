#!/bin/bash
set -euo pipefail

MOD_DIR="$(cd "$(dirname "$0")" && pwd)"
python3 "$MOD_DIR/patch_topk.py"
