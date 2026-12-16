#!/bin/bash
# Build SGLang at a pinned upstream commit into its own venv, leaving the image's /opt/sglang untouched.
# Follows SGLang's docker/Dockerfile CUDA 13.0 path (PyPI sglang-kernel); torch resolves to PyPI's cu132 build.
#
#   bash build_sglang.sh /scratch/sglang-main && /scratch/sglang-main/venv/bin/python serve.py ...
set -euo pipefail
W=${1:?usage: build_sglang.sh <dir>}
SHA=${SGLANG_SHA:-ae320d33ece3e9df38b74895810b3fc8642cabc8}
mkdir -p "$W"
cd "$W"
export PATH=$HOME/.cargo/bin:$PATH UV_CACHE_DIR=$W/uv-cache
[ -d sglang ] || git clone -q --filter=blob:none --no-checkout https://github.com/sgl-project/sglang
git -C sglang fetch -q origin "$SHA"
git -C sglang checkout -q --detach "$SHA"
[ "$(git -C sglang rev-parse HEAD)" = "$SHA" ]
[ -x venv/bin/python ] || uv venv -q -p 3.12 venv
P=venv/bin/python
uv pip install -q -p $P sglang-kernel==0.4.12 --no-deps
uv pip install -q -p $P --no-sources --extra-index-url https://download.pytorch.org/whl/cu130 \
  --index-strategy unsafe-best-match -e sglang/python "cryptography<51"
uv pip install -q -p $P flashinfer-cubin==0.7.7 --index-url https://flashinfer.ai/whl
uv pip install -q -p $P sglang-router==0.3.2
# Fail unless the resolved stack is the one measured: SGLang at $SHA, torch 2.15.0 built for CUDA 13.2.
$P - "$SHA" <<'PY'
import importlib.metadata as m, sys, torch, sglang.srt.managers.req
sha = sys.argv[1]
seen = (m.version("sglang"), torch.__version__, torch.version.cuda)
print("sglang", seen[0], "torch", seen[1], "cuda", seen[2])
if not (seen[0].endswith("+g" + sha[:9]) and seen[1].startswith("2.15.0") and seen[2] == "13.2"):
    sys.exit(f"resolved stack {seen} differs from the measured one")
PY
uv pip freeze -p $P > freeze.txt
