#!/bin/bash
# Rebuild the GENERIC flagship training stack on the new pod (x0e863sm2w0ern, 2x B300) after an /opt wipe.
# usage: bash setup_generic.sh <phase>      phases: venv | cuda13 | te | dg | code | all
# Everything goes under /opt (scratch). Sources: PyPI, download.pytorch.org, github (DeepGEMM), the Epode pod via /workspace.
# Versions reconstruct the original /opt/te-venv (bench/RESULTS_zh.md rounds 7-9, deps/te_env.sh, deps/dg_env.sh):
#   python 3.12, torch 2.14.0+cu130 (cuDNN ${POD_IP}, NCCL 2.30.7, triton 3.8), Transformer Engine 2.21.0,
#   FA4 = flash-attn-4 4.0.0b37 + nvidia-cutlass-dsl 4.8.1 (same as the Epode pod omni-tide venv), DeepGEMM built from source
#   with a pip CUDA 13.0 toolchain in deps/cuda13_pkgs, installed as an overlay (deps/te_overlay) on PYTHONPATH.
set -euo pipefail
PH=${1:-all}
V=/opt/te-venv; PY=$V/bin/python; D=/opt/pretrain_next/deps
mkdir -p $D /opt/pretrain_next/rebuild_logs
export UV_CACHE_DIR=/opt/uv_cache UV_HTTP_TIMEOUT=300

venv() {
  [ -x $PY ] || uv venv --python /usr/bin/python3.12 $V
  uv pip install --python $PY --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple \
     --index-strategy unsafe-best-match "torch==2.14.0+cu130"
  uv pip install --python $PY "flash-attn-4==4.0.0b37" "nvidia-cutlass-dsl==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" \
     "quack-kernels==0.6.5" "apache-tvm-ffi==0.1.15.post2" torch-c-dlpack-ext einops numpy tokenizers pyyaml packaging \
     ninja pybind11 setuptools wheel psutil pytest
  $PY -c "import torch,triton;print('torch',torch.__version__,'triton',triton.__version__,'cuda',torch.version.cuda,'cudnn',torch.backends.cudnn.version())"
}

cuda13() {   # CUDA 13.0 toolchain from pip (nvcc/nvvm/crt/cccl/headers), never installed into the system
  uv pip install --target $D/cuda13_pkgs "nvidia-cuda-nvcc==13.0.88" "nvidia-cuda-crt==13.0.88" "nvidia-nvvm==13.0.88" \
     "nvidia-cuda-cccl==13.0.85" "nvidia-cuda-runtime==13.0.96" "nvidia-cuda-nvrtc==13.0.88" "nvidia-cublas==${POD_IP}" \
     "nvidia-nvjitlink==13.0.88" "nvidia-cuda-cupti==13.0.85" "nvidia-nvtx==13.0.85" "nvidia-cusparse" "nvidia-curand" "nvidia-cusolver" "nvidia-cufft"
  ls $D/cuda13_pkgs/nvidia/cu13/bin
}

te() {       # Transformer Engine 2.21.0: core lib wheel (cu13) + torch extension built against torch 2.14
  . $D/te_env.sh
  export CUDA_HOME=$D/cuda13_pkgs/nvidia/cu13 PATH=$D/cuda13_pkgs/nvidia/cu13/bin:$PATH
  export CPATH=$V/lib/python3.12/site-packages/nvidia/cu13/include:$V/lib/python3.12/site-packages/nvidia/cudnn/include${CPATH:+:$CPATH}
  export NVTE_FRAMEWORK=pytorch NVTE_CUDA_ARCHS="100a;103a" MAX_JOBS=64 NVTE_BUILD_THREADS_PER_JOB=4
  uv pip install --python $PY "transformer-engine==2.21.0" "transformer-engine-cu13==2.21.0"
  uv pip install --python $PY --no-build-isolation "transformer-engine-torch==2.21.0"
  # the TE 2.21 cu13 core wheel needs cuBLASLt grouped-matrix symbols that torch's cuBLAS ${POD_IP} lacks
  uv pip install --python $PY "nvidia-cublas==${POD_IP}"
  $PY -c "import transformer_engine.pytorch as te; print('TE ok', te.__file__)"
}

dg() {       # DeepGEMM from source into the overlay dir (env as dg_env.sh)
  . $D/dg_env.sh
  # libdw / libelf headers+libs from Ubuntu .debs unpacked into deps/sysroot (never installed into the system)
  mkdir -p $D/debs; ( cd $D/debs; ls *.deb >/dev/null 2>&1 || { apt-get update -qq || true; apt-get download libdw-dev libelf-dev libdw1t64 libelf1t64 libzstd-dev liblzma-dev zlib1g-dev; } )
  for f in $D/debs/*.deb; do dpkg -x $f $D/sysroot; done
  SR=$D/sysroot/usr; export CPATH=$SR/include:$CPATH LIBRARY_PATH=$SR/lib/x86_64-linux-gnu${LIBRARY_PATH:+:$LIBRARY_PATH} \
     LD_LIBRARY_PATH=$SR/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH LDFLAGS="-L$SR/lib/x86_64-linux-gnu"
  [ -d $D/DeepGEMM ] || git clone --recursive https://github.com/deepseek-ai/DeepGEMM.git $D/DeepGEMM
  cd $D/DeepGEMM; git log -1 --format='%H %cd' > $D/DeepGEMM.commit
  export TORCH_CUDA_ARCH_LIST="10.0a" MAX_JOBS=32
  L=$D/cuda13_pkgs/nvidia/cu13/lib; [ -e $L/libcudart.so ] || ln -s $L/libcudart.so.13 $L/libcudart.so   # pip ships only .so.13
  $PY -m pip --version >/dev/null 2>&1 || uv pip install --python $PY pip
  $PY -m pip install --no-build-isolation --no-deps --target $D/te_overlay . 2>&1 | tail -5
  cd /; $PY -c "import deep_gemm; print('deep_gemm', deep_gemm.__file__)"
}

case $PH in
  venv) venv;; cuda13) cuda13;; te) te;; dg) dg;;
  all) venv; cuda13; te; dg;;
  *) echo "unknown phase $PH"; exit 2;;
esac
