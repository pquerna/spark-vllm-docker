# Recipes

Recipes provide a **one-click solution** for deploying models with pre-configured settings. Each recipe is a YAML file that specifies:

- HuggingFace model to download
- Container image and build arguments
- Required mods/patches
- Default parameters (port, host, tensor parallelism, etc.)
- Environment variables
- The vLLM serve command

## Quick Start

```bash
# List available recipes
./run-recipe.sh --list

# Run a recipe in solo mode (single node)
./run-recipe.sh glm-4.7-flash-awq --solo

# Full setup: build container + download model + run
./run-recipe.sh glm-4.7-flash-awq --solo --setup

# Run with overrides
./run-recipe.sh glm-4.7-flash-awq --solo --port 9000 --gpu-mem 0.8

# First cluster deployment: discover once, then run from saved configuration
./run-recipe.sh --discover
./run-recipe.sh minimax-m2-awq --setup
```

## Cluster Node Discovery

Autodiscovery is the default way to configure cluster nodes:

```bash
# Auto-discover nodes and save to .env
./run-recipe.sh --discover

# Run recipe (uses nodes from .env automatically)
./run-recipe.sh minimax-m2-awq --setup
```

When you run `--discover`, it:
1. Detects active CX7 interfaces and determines mesh vs. standard topology.
2. Scans the network for peers that are both SSH-reachable **and** have an NVIDIA GB10 GPU.
3. In mesh mode, separately discovers `COPY_HOSTS` on the direct IB-attached interfaces.
4. Prompts for per-node confirmation for `CLUSTER_NODES` and `COPY_HOSTS`.
5. Saves the full configuration (including mesh NCCL settings if applicable) to `.env`.

Future recipe runs automatically use nodes from `.env`. Do not pass IP addresses
with `-n` unless you were specifically instructed to use a manual node list or
the network topology prevents autodiscovery from working.

When distributing the container image or model files, the runner uses `COPY_HOSTS` from `.env` (which may differ from `CLUSTER_NODES` in mesh mode) to ensure transfers go over the fastest available path.

## Workflow Modes

### Solo Mode (Single Node)
```bash
# Explicitly run in solo mode
./run-recipe.sh glm-4.7-flash-awq --solo
```

### Cluster Mode (Multiple Nodes)
```bash
# Discover nodes and network topology on first use
./run-recipe.sh --discover  # First time only

# Deploy using the saved .env automatically
./run-recipe.sh minimax-m2-awq --setup
```

Manual `-n` / `--nodes` input is a fallback for explicitly instructed or
non-discoverable network topologies, not the normal cluster workflow.

When using cluster mode with `--setup`:
- Container is built locally and copied to all worker nodes
- Model is downloaded locally and copied to all worker nodes

### Cluster-Only Recipes

Some models are too large to run on a single node. These recipes have `cluster_only: true` and will fail with a helpful error if you try to run them in solo mode:

```bash
$ ./run-recipe.sh minimax-m2-awq --solo
Error: Recipe 'MiniMax-M2-AWQ' requires cluster mode.
This model is too large to run on a single node.

Options:
  1. Auto-discover and save:  ./run-recipe.sh --discover
     Then run:                ./run-recipe.sh minimax-m2-awq
  2. If autodiscovery cannot support the topology, specify nodes as instructed.
```

## Setup Options

| Flag | Description |
|------|-------------|
| `--setup` | Full setup: build (if missing) + download (if missing) + run |
| `--build-only` | Only build/copy the container, don't run |
| `--download-only` | Only download/copy the model, don't run |
| `--force-build` | Rebuild even if container exists |
| `--force-download` | Re-download even if model exists |
| `--dry-run` | Show what would happen without executing |

## DeepSeek V4.1 Flash EXL3 2.9bpw on Two DGX Sparks

`deepseek-v4.1-flash-exl3-2.9bpw.yaml` uses Mia's pinned ARM64 SM121 runtime,
not the standard vLLM or GLM image. Its checksum-pinned runtime mod installs
the matching Python overlays, chat template, per-tensor quantization map, and
Responses API tokenizer fix before either rank starts.

The recipe downloads the pinned EXL3 checkpoint (about 196 GiB) and only four
files from the original checkpoint: Engram shards 47/48, config, and index
(about 189 GiB). Both ranks read Engram rows directly from their local Hub
cache; the native tables are neither loaded wholesale into RAM nor duplicated
into a separate staging directory. Allow at least 450 GiB free per node for
assets and runtime overhead. No NFS server or second cluster launcher is used.

Run from the head Spark, using its existing discovered `.env`:

```bash
./run-recipe.sh deepseek-v4.1-flash-exl3-2.9bpw --dry-run
# Prepare without replacing a currently served model:
./run-recipe.sh deepseek-v4.1-flash-exl3-2.9bpw --build-only
./run-recipe.sh deepseek-v4.1-flash-exl3-2.9bpw --download-only
# Stop the previous model and its supervisor before launching:
./run-recipe.sh deepseek-v4.1-flash-exl3-2.9bpw --daemon
```

First-boot defaults: TP2, text-only, 131,072-token context, two sequences,
1 GiB explicit KV pool, 1,536-token prefill chunks, and checkpoint-native
DSpark with three draft tokens. KV dtype is deliberately left to the runtime;
do not copy GLM's FP8 MLA setting. The runtime's advertised 600k context is
not a validation claim for this recipe.

Engram row cache and resident scales are explicitly disabled, and EXL3
auxiliary CUDA streams are serialized: omitting these settings can exhaust
unified memory or deadlock the shared kernel lock buffer. Model weights alone
occupy roughly 100 GiB per rank; both nodes need about 112 GiB available before
loading. Downloads can remain staged while another model serves, but do not
load both engines concurrently. The external runtime is AGPL-3.0; review its
and both checkpoints' licenses before use.

The API serves `DeepSeek-v4.1-Flash-EXL3` on port 8000 by default. Increase
context/concurrency only after measuring long-prefill memory on the target
cluster. See [the runtime mod](../mods/deepseek-v41-exl3/README.md).

Validated on two GB10 nodes with this pinned image, overlays and recipe:

- SM121 EXL3 GPU kernel and Engram dequantization checks on both nodes;
- arithmetic generation, automatic tool calls, and Responses `input_text`;
- retrieval from a 125,496-token chat prompt;
- two concurrent independent 120,024-token chat prompts;
- live DSpark draft counters incrementing.

The engine reported 98.9 GiB of model memory per rank and a 265,251-token KV
capacity with the explicit 1 GiB pool. These are observations for this pinned
runtime, not guarantees for different contexts, concurrency, quantizations,
or checkpoints. Serving is started in daemon mode; the recipe does not install
a host boot-time supervisor or change an existing model's systemd unit.

## GLM-5.3-Flash NVFP4 + DFlash2 on Two DGX Sparks

`glm-5.3-flash-nvfp4-dflash2.yaml` runs the current GLM-5.3-Flash
NVFP4 checkpoint with DFlash2 speculative decoding across exactly two GB10
nodes. It uses native vLLM multiprocessing, FP8 E4M3 KV cache, a 262,144-token
maximum context, and a profiler-sized KV pool.

The recipe pins every external artifact:

- target: `RedHatAI/GLM-5.3-Flash-NVFP4` at
  `36c184c6cda000a481711306df5adde42f63321a`
  (compressed-tensors NVFP4; its model card does not declare a license, so
  verify the terms for your use);
- DFlash2 draft: `incoai/GLM-5.3-Flash-DFlash2` at
  `dc77ff1c99eeb2df044ee3d4f0094eb033fee410`
  (CC-BY-NC-ND-4.0; verify that your use is non-commercial and otherwise
  complies with the model license);
- community runtime:
  `ghcr.io/tonyd2wild/vllm-glm53-flash:sm121-v11-dflash2` at manifest
  `sha256:4def0ef644cb2e9814136dcffd5e385e21bc594f48f3b292234051904abe85a6`.

The runtime image is maintained outside this repository. It contains the
GLM/SM121 and DFlash2 engine patches, but no weights. The recipe adds a
fail-closed GB10 top-k guard at launch. It also requires active swap, verifies
and reapplies `vm.swappiness=0` on both hosts before the engine starts, and
refuses to launch when either condition is absent. This requires the default
privileged containers and is repeated on every launch because the kernel
setting does not survive a reboot. The existing cache-drop mod remains active
during model loading.

The target uses compressed-tensors NVFP4 instead of the legacy ModelOpt
checkpoint. This avoids the intermittent invalid byte-token IDs tracked in
vLLM issue #54150 and reduces the weight file count from 120 to 10. The
checkpoint's `chat_template.jinja` includes the image and video placeholders
required by vLLM's multimodal processor.

The pinned runtime's multimodal processor opens `processor_config.json` from a
filesystem path rather than resolving a HuggingFace repository ID. The serve
command therefore uses exact commit snapshot paths inside the launcher's
standard HuggingFace cache mount for both target and draft. No custom model
bind mount is required.

### Prepare and launch

Discover and save the two-node topology once:

```bash
./run-recipe.sh --discover
```

Inspect the complete image, download, mod, network, and vLLM command without
changing either node:

```bash
./run-recipe.sh glm-5.3-flash-nvfp4-dflash2 --dry-run
```

On the first deployment, pull and copy the pinned image, download and copy both
model snapshots, then launch:

```bash
./run-recipe.sh glm-5.3-flash-nvfp4-dflash2 --setup
```

Later launches can reuse the prepared artifacts:

```bash
./run-recipe.sh glm-5.3-flash-nvfp4-dflash2
```

The target weights are approximately 182 GiB and the current draft snapshot is
approximately 2.34 GB. The compressed-tensors target has 10 large weight
shards instead of the legacy checkpoint's 120; the first inference also
JIT-compiles DFlash kernels. DFlash drafting is text-only: multimodal requests
still run, but are not speculated.

### Verify the live server

Use `/health` for readiness. `/v1/models` can return successfully before the
engine is usable.

```bash
until curl -fsS http://HEAD_NODE_IP:8000/health >/dev/null; do sleep 20; done

curl -fsS http://HEAD_NODE_IP:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "glm-5.3-flash",
    "messages": [{"role": "user", "content": "Explain why 17 * 23 is 391."}],
    "max_tokens": 256,
    "temperature": 0
  }'
```

Thinking is on by default. The recipe uses the checkpoint's multimodal chat
template and vLLM's `glm45` reasoning parser, so verify that the response
contains a separated reasoning field and final content. It uses the `glm47`
tool parser; verify one structured tool call before routing agent traffic.

Do not add `--kv-cache-memory`. The pinned runtime's explicit KV sizes bypass
activation-peak subtraction and can survive warmup but fail on long prompts.
The recipe keeps `--gpu-memory-utilization 0.85` and lets every rank profile;
inspect both rank logs for available-memory and KV-pool values before trusting
long-context capacity. The upstream source reports 581,040 profiler-sized KV
tokens and survival of a 28,818-token prompt, but those are source-reported
observations, not capacity guarantees.

The upstream project reports 46.9 tok/s for one warm code prompt at 74.1% draft
acceptance, 47.5 aggregate tok/s at concurrency four, and a 56.2 tok/s peak at
concurrency five in its 400-token sweep. This recipe's thinking-on,
checkpoint-template default differs from that benchmark profile, and the
upstream run did not record its exact weight revisions. Treat those numbers as
context, not a reproducible promise.

The recipe intentionally does not import the upstream host OOM watchdog, fixed
NIC names, fixed node IPs, or unlicensed custom chat template. Repository
autodiscovery owns interfaces and addresses. Keep `--enforce-eager`; CUDA graph
operation was not the validated DFlash2 lane.

## Recipe Format

```yaml
# Required fields
recipe_version: "2"                # Use "1" only without schema-v2 artifact fields
name: Human-readable name
container: docker-image-name
command: |
  vllm serve model/name \
      --port {port} \
      --host {host}

# Optional fields
description: What this recipe does
model: org/model-name              # HuggingFace model ID for --setup downloads

# Schema v2 supports multiple immutable model artifacts
additional_models:
  - org/draft-model
model_revisions:
  org/model-name: 0123456789abcdef0123456789abcdef01234567
  org/draft-model: 89abcdef0123456789abcdef0123456789abcdef
model_files:                       # Optional, schema v2: omitted models download in full
  org/draft-model:
    - config.json
    - weights/model.safetensors
cluster_only: false                # Set to true if model requires cluster mode
build_args:                        # Extra args for build-and-copy.sh
  - --exp-mxfp4                    # e.g., for MXFP4 Dockerfile
mods:
  - mods/some-patch
defaults:
  port: 8000
  host: 0.0.0.0
  tensor_parallel: 2
  gpu_memory_utilization: 0.85
  max_model_len: 32000
env:
  SOME_VAR: "value"
```

### Immutable and Selective Model Assets (Schema v2)

Set `recipe_version: "2"` when using `additional_models`, `model_revisions`,
or `model_files`; these fields are rejected by schema v1. `model_revisions`
must map every declared primary and additional model, and no other models, to
an immutable 40-character lowercase Hugging Face commit SHA.

`model_files` is an optional mapping from a declared model ID to a non-empty
list of exact relative filenames within that model's pinned snapshot. Models
omitted from this mapping download in full. Absolute paths, empty paths or
components, `.`/`..` traversal, backslashes, and glob patterns are rejected.
Nested filenames such as `weights/model.safetensors` are supported.

Setup and download-only operations use the existing Hugging Face cache and
worker distribution path. Each selected filename becomes a repeated
`hf-download.sh --include` argument, then one `hf download --include` file list
alongside `--revision`. No separate launcher or cache mount is required.
A selected snapshot is considered cached only when every selected filename
resolves to a regular file; missing files, directories, and broken symlinks
trigger a download. Dry-run output includes the selected filenames, including
when an already-cached snapshot would only be synced to workers.


### Build Arguments

The `build_args` field passes flags to `build-and-copy.sh`:

| Flag | Description |
|------|-------------|
| `--exp-mxfp4` | Use MXFP4 Dockerfile (for MXFP4 quantized models) |
| `--exp-b12x` | Use the B12X image profile, which defaults to the `vllm-node-b12x` tag |
| `--use-wheels` | Build the runner image from prebuilt or local wheels instead of pulling `eugr/spark-vllm:latest` |
| `--prebuilt-runner-image <ref>` | Pull and locally tag an explicit prebuilt runner; incompatible with source/wheel image builds |

### Parameter Substitution

Use `{param_name}` in the command to substitute values from defaults or CLI overrides. `{model}` and, for schema v2, `{model_revision}` are reserved values from recipe artifact metadata:

```yaml
defaults:
  port: 8000
  tensor_parallel: 2

command: |
  vllm serve my/model \
      --port {port} \
      -tp {tensor_parallel}
```

Override at runtime:
```bash
./run-recipe.sh my-recipe --port 9000 --tp 4
```

## CLI Reference

```
Usage: ./run-recipe.sh [OPTIONS] [RECIPE]

Cluster discovery:
  --discover                  Auto-detect cluster nodes and save to .env
  --show-env                  Show current .env configuration
  --config FILE               Path to .env configuration file (default: .env in repo directory)

Recipe overrides:
  --port PORT                 Override port
  --host HOST                 Override host
  --tensor-parallel, --tp N   Override tensor parallelism
  --gpu-memory-utilization N  Override GPU memory utilization (--gpu-mem)
  --max-model-len N           Override max model length

Setup options:
  --setup                     Full setup: build + download + run
  --build-only                Only build/copy container, don't run
  --download-only             Only download/copy model, don't run
  --force-build               Rebuild even if container exists
  --force-download            Re-download even if model exists

Launch options:
  --solo                      Run in solo mode (single node, no Ray)
  --ray                       Opt into Ray for multi-node vLLM
  --no-ray                    Default multi-node no-Ray mode (accepted for compatibility)
  -n, --nodes IPS             Manual fallback/override: comma-separated node IPs
                              (first = head)
  -d, --daemon                Run in daemon mode
  -t, --container IMAGE       Override container from recipe
  --name NAME                 Override container name
  --nccl-debug LEVEL          NCCL debug level (VERSION, WARN, INFO, TRACE)
  --apply-mod PATH            Apply an extra mod directory or zip (repeatable)
  --apply-vllm-pr PR_OR_URL   Apply a vLLM PR number or full GitHub PR URL
                              (repeatable, runtime-only, ordered with --apply-mod)
  -p, --publish HOST:CONTAINER
                              Publish a container port in solo mode (repeatable)
  -v, --volume LOCAL:CONTAINER
                              Map a volume using Docker syntax (repeatable)
  --master-port PORT          Cluster coordination port: Ray head port or PyTorch
                              distributed master port (default: 29501).
                              Alias: --head-port
  --eth-if IFACE              Override Ethernet interface
  --ib-if IFACE               Override InfiniBand interface
  -e VAR=VALUE                Pass environment variable to container (repeatable)
  -j N                        Number of parallel build jobs
  --no-cache-dirs             Do not mount ~/.cache/vllm, ~/.cache/flashinfer, ~/.cache/b12x, ~/.triton, ~/.tilelang
  --keep-entrypoint           Keep the Docker image entrypoint
  --earlyoom                  Run earlyoom as the container foreground process
  --earlyoom-args ARGS        Arguments passed to earlyoom
  --non-privileged            Run container without --privileged
  --mem-limit-gb N            Memory limit in GB (only with --non-privileged)
  --mem-swap-limit-gb N       Memory+swap limit in GB (only with --non-privileged)
  --pids-limit N              Process limit (only with --non-privileged)
  --shm-size-gb N             Shared memory size in GB (only with --non-privileged)

Extra vLLM arguments:
  -- ARGS...                  Pass additional arguments directly to vLLM

Other:
  --dry-run                   Show what would be executed
  --list, -l                  List available recipes
```

`--earlyoom` uses the same optional monitor as `launch-cluster.sh`. The default arguments are `-M 524288,102400 -s 100 -r 60`; override them with `--earlyoom-args "..."` or `VLLM_SPARK_EARLYOOM_ARGS`. `-M` values are KiB, so the default sends SIGTERM below 512 MiB available memory and SIGKILL below 100 MiB. For example:

```bash
./run-recipe.sh minimax-m2-awq --solo \
  --earlyoom --earlyoom-args "-M 786432,196608 -s 100 -r 120"
```

`--apply-vllm-pr` is a launch option, including when combined with `--setup`.
It creates an ephemeral runtime mod and does not pass the PR to the image build.
Bare numbers select PRs from `vllm-project/vllm`. A full public
`https://github.com/OWNER/REPO/pull/NUMBER` URL downloads the PR from the named
repository instead.
It accepts Python/package-only changes under `vllm/`; tests, docs, CI files,
and `setup.py` are ignored. The container must already provide dependencies
declared by an ignored `setup.py` change. PRs that modify native code or other
build/source-tree files must use `build-and-copy.sh --apply-vllm-pr` instead.
Recipe-declared mods are applied first, then command-line `--apply-mod` and
`--apply-vllm-pr` layers in their specified order:

```bash
./run-recipe.sh my-recipe --solo \
  --apply-mod mods/use-official-vllm \
  --apply-vllm-pr https://github.com/local-inference-lab/vllm/pull/669 \
  --apply-mod mods/my-followup-fix
```

## Environment Variables and Volumes

Both `run-recipe.sh` and `launch-cluster.sh` accept repeatable `-e VAR=VALUE`
container environment variables and repeatable `-v LOCAL:CONTAINER` Docker
volume mappings. Put `launch-cluster.sh` options before `exec`.

```bash
./run-recipe.sh my-recipe --solo \
  -e VLLM_LOGGING_LEVEL=DEBUG \
  -v "$HOME/models:/models"

./launch-cluster.sh --solo \
  -e VLLM_LOGGING_LEVEL=DEBUG \
  -v "$HOME/models:/models" \
  exec vllm serve /models/my-model --port 8000
```

In cluster mode, each volume mapping is applied to every node. Ensure the local
path exists with suitable contents and permissions on each host.

For a gated Hugging Face model, export the token for host-side downloads and
also pass it to the container:

```bash
export HF_TOKEN="YOUR_TOKEN"
./run-recipe.sh my-recipe -e HF_TOKEN="$HF_TOKEN" --setup
```

Avoid printing or sharing the expanded command because it contains the token.

## Extra vLLM Arguments

Use the Unix-style `--` separator to pass additional arguments directly to vLLM. Any arguments after `--` are appended verbatim to the vLLM command.

```bash
# Override load format
./run-recipe.sh my-recipe --solo -- --load-format safetensors

# Set a custom served model name
./run-recipe.sh my-recipe --solo -- --served-model-name my-api-name

# Configure CUDA graph mode
./run-recipe.sh my-recipe --solo -- -cc.cudagraph_mode=PIECEWISE

# Multiple extra arguments
./run-recipe.sh my-recipe --solo -- --load-format auto --enforce-eager --seed 42
```

These arguments are appended to the end of the generated vLLM command after all template substitutions. If an option occurs more than once, vLLM uses its last occurrence.

**Duplicate Detection**: If you pass an argument that conflicts with a CLI override (e.g., `--port` when you also used `--port`), the runner warns that the later extra argument wins. Prefer the built-in `--port`, `--host`, `--tp`, `--gpu-mem`, and `--max-model-len` overrides when they cover the setting you need.

## Creating a Recipe

1. Create a new `.yaml` file in `recipes/`
2. Specify required fields: `recipe_version`, `name`, `container`, `command`
3. Add `build_args` if your model needs special build options
4. Add `mods` if your model needs patches
5. Set `cluster_only: true` if model is too large for single node
6. Set sensible `defaults`
7. Add `env` variables if needed

Example:
```yaml
name: My Model
description: My custom model setup
container: vllm-node

# New recipes should use the default vllm-node image and omit legacy TF5 build args.

mods:
  - mods/my-fix

defaults:
  port: 8000
  host: 0.0.0.0
  tensor_parallel: 1
  gpu_memory_utilization: 0.85

command: |
  vllm serve org/my-model \
      --port {port} \
      --host {host} \
      -tp {tensor_parallel} \
      --gpu-memory-utilization {gpu_memory_utilization}
```

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│  autodiscover.sh                                        │
│  - Interface detection (standard / mesh topology)       │
│  - GB10 peer verification via SSH                       │
│  - CLUSTER_NODES and COPY_HOSTS discovery               │
│  - Interactive .env save with per-node confirmation     │
└──────────────────────────┬──────────────────────────────┘
                           │ sourced by
                           ▼
┌─────────────────────────────────────────────────────────┐
│  run-recipe.sh / run-recipe.py                          │
│  - Parses YAML recipe                                   │
│  - Loads / triggers cluster discovery (--discover)      │
│  - Handles --setup (build + download + run)             │
│  - Generates launch script from template                │
│  - Applies CLI overrides                                │
└──────────┬────────────────────────┬─────────────────────┘
           │ calls (for build)      │ calls (for download)
           ▼                        ▼
┌──────────────────────┐  ┌───────────────────────────────┐
│  build-and-copy.sh   │  │  hf-download.sh               │
│  - Docker build      │  │  - HuggingFace model download │
│  - Copy to COPY_HOSTS│  │  - Rsync to COPY_HOSTS        │
└──────────────────────┘  └───────────────────────────────┘
           │
           │ then calls (for run)
           ▼
┌─────────────────────────────────────────────────────────┐
│  launch-cluster.sh                                      │
│  - Cluster orchestration                                │
│  - Container lifecycle (trimmed to required node count) │
│  - Mod application                                      │
│  - Launch script execution                              │
└─────────────────────────────────────────────────────────┘
```

This separation follows the Unix philosophy: `run-recipe.sh` provides convenience, while the underlying scripts remain focused on their specific tasks.
