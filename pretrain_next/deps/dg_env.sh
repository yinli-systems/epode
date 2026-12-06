# DeepGEMM in /opt/te-venv: CUDA 13 home from pip packages (deps/cuda13_pkgs) for the runtime JIT, overlay on PYTHONPATH
. /opt/pretrain_next/deps/te_env.sh
export CUDA_HOME=/opt/pretrain_next/deps/cuda13_pkgs/nvidia/cu13
export PATH=$CUDA_HOME/bin:$PATH
export CPATH=/opt/te-venv/lib/python3.12/site-packages/nvidia/cu13/include${CPATH:+:$CPATH}
export PYTHONPATH=/opt/pretrain_next/deps/te_overlay${PYTHONPATH:+:$PYTHONPATH}
export DG_JIT_CACHE_DIR=/opt/pretrain_next/deps/deepgemm_jit_cache
# rebuild 2026-11-30: libdw/libelf (from Ubuntu .debs, deps/sysroot) for DeepGEMM's JIT / _C.so at run time
export LD_LIBRARY_PATH=/opt/pretrain_next/deps/sysroot/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
