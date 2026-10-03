# DeepSeek V4.1 EXL3 runtime initialization

Used by `recipes/deepseek-v4.1-flash-exl3-2.9bpw.yaml` with the pinned Mia
ARM64 image. This mod is not an EXL3 backend for ordinary vLLM images.

The mod verifies the SHA-256 of Mia's source archive at
`6f7d1590ad49a2b8995188e45d7b9db31e677452`, installs its Python overlays,
chat template and per-tensor K map, and applies the launcher initialization
patches. Failure aborts cluster startup. The image supplies the compiled SM121
ExLlamaV3 and grouped MoE ABI2 extensions and native Engram row store; the mod
does not compile CUDA or run Mia's cluster launcher.

The Responses content-types patch is applied as well as the model, loader,
Engram, stream, sparse-indexer and allocator patches. Initialization is repeated
on each fresh container before vLLM imports the model in worker processes.
Startup needs HTTPS access to GitHub for the checksum-pinned source archive.

Keep the recipe's memory and stream environment settings. In particular,
`DSV41_CACHE_GIB=0`, `DSV41_RESIDENT_SCALES=0`,
`VLLM_DISABLE_SHARED_EXPERTS_STREAM=1` and `DSV41_EXL3_SERIAL_STREAMS=1`
are required for the intended two-GB10 memory/locking behavior.

Engram reads the original pinned snapshot's config/index and selected two
shards directly through the standard Hugging Face cache mount. The full native
model is not downloaded; the original index can retain mappings for absent
non-Engram shards because the file-backed runtime looks up only the Engram
embedding keys. No weights are copied or modified by this mod.

External source and image:
https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-EXL3-2x-DGX-Sparks
(AGPL-3.0; see the upstream license).
