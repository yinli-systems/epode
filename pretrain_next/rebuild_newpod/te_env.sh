# Environment for /opt/te-venv (Transformer Engine 2.21, torch 2.14 cu130) on the new pod, without modifying the venv.
# The system has an old cuDNN 9.8 in /usr/lib that TE finds first; point TE at the venv's own cuDNN 9.24 and cuBLAS 13.
SP=/opt/te-venv/lib/python3.12/site-packages/nvidia
export CUDNN_HOME=$SP/cudnn
export LD_LIBRARY_PATH=$SP/cu13/lib:$SP/cudnn/lib:$SP/nccl/lib:$SP/nvshmem/lib:$SP/cusparselt/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
TE_PY=/opt/te-venv/bin/python
