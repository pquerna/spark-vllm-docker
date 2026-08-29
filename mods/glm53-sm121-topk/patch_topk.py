#!/usr/bin/env python3
"""Route vLLM persistent top-k away from 48-SM GB10 devices."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path


def vllm_package_root() -> Path:
    override = os.environ.get("VLLM_PACKAGE_ROOT")
    if override:
        return Path(override)

    spec = importlib.util.find_spec("vllm")
    locations = spec.submodule_search_locations if spec is not None else None
    if not locations:
        raise SystemExit("[glm53-sm121-topk] vLLM package not found")
    return Path(next(iter(locations)))


target = (
    vllm_package_root()
    / "model_executor"
    / "layers"
    / "sparse_attn_indexer_kpool.py"
)
if not target.is_file():
    raise SystemExit(f"[glm53-sm121-topk] target not found: {target}")

source = target.read_text()
device_guard = (
    "            and torch.cuda.get_device_properties(0).multi_processor_count >= 78\n"
)
if device_guard in source:
    print("[glm53-sm121-topk] SM-count guard already applied")
    raise SystemExit(0)

multiline_needle = (
    "            and select_k in (512, 1024, 2048)\n"
    "        ):"
)
singleline_needle = (
    "        if current_platform.is_cuda() and select_k in (512, 1024, 2048):"
)
match_count = source.count(multiline_needle) + source.count(singleline_needle)
if match_count != 1:
    raise SystemExit(
        "[glm53-sm121-topk] unexpected persistent_topk source; refusing to patch"
    )

if multiline_needle in source:
    replacement = (
        "            and select_k in (512, 1024, 2048)\n"
        + device_guard
        + "        ):"
    )
    source = source.replace(multiline_needle, replacement)
else:
    replacement = (
        "        if (\n"
        "            current_platform.is_cuda()\n"
        "            and select_k in (512, 1024, 2048)\n"
        + device_guard
        + "        ):"
    )
    source = source.replace(singleline_needle, replacement)
target.write_text(source)
print(f"[glm53-sm121-topk] applied SM-count guard to {target}")
