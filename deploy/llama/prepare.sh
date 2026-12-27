#!/usr/bin/env bash
# Make the weights file for llama.cpp from the Hugging Face snapshot HIORI already has.  CPU only; nothing is downloaded
# and nothing outside OUT is written.  Needs about 31 GB free in OUT while it runs (7 GB afterwards).
#
#   prepare.sh SNAPSHOT_DIR LLAMA_SOURCE_DIR LLAMA_BIN_DIR PYTHON OUT
#
# PYTHON must have torch and transformers (HIORI's own environment does).
set -euo pipefail
[ $# = 5 ] || { sed -n '2,8p' "$0"; exit 2; }
snapshot=$(realpath "$1"); source=$(realpath "$2"); bin=$(realpath "$3"); python=$4; out=$5
revision=$(basename "$snapshot")
[[ $revision =~ ^[0-9a-f]{40}$ ]] || { echo "the snapshot directory must be named by its revision" >&2; exit 1; }
[ -f "$snapshot/config.json" ] || { echo "no config.json in $snapshot" >&2; exit 1; }
mkdir -p "$out"; out=$(realpath "$out")
[ ! -e "$out/model.gguf" ] || { echo "$out/model.gguf exists; not replacing it" >&2; exit 1; }
trap 'rm -f "$out/full.gguf" "$out/model.gguf.part"' EXIT
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' "$python" "$source/convert_hf_to_gguf.py" "$snapshot" --outtype bf16 --outfile "$out/full.gguf"
CUDA_VISIBLE_DEVICES='' LD_LIBRARY_PATH="$bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$bin/llama-quantize" "$out/full.gguf" "$out/model.gguf.part" Q4_K_M
mv "$out/model.gguf.part" "$out/model.gguf"
echo "revision $revision"
sha256sum "$out/model.gguf"
