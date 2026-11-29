# common environment of the layer_redundancy workstream (Epode pod). source it.
# GPU jobs: wrap in `flock /opt/pretrain_next/.epode_gpu_lock` (shared with expert_transplant), <= ~20 min each.
export W=/opt/pretrain_next/layer_redundancy R=/opt/keyframe-v12-20261106
export PYTHONPATH=$W/code:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_HOME=/opt/hf17 FASTMC_ENGINE=/opt/t18ev/fused PYTHONUNBUFFERED=1
export TORCHINDUCTOR_CACHE_DIR=$W/.inductor TRITON_CACHE_DIR=$W/.triton
export PY=/opt/omni-tide-20261102/.venv/bin/python
export X24Q=/opt/saga_import/x24q/x24q.f16.pt
export LK=/opt/pretrain_next/.epode_gpu_lock
# every GPU step: take the shared lock, run, release, then wait 30 s so that other lines' waiting jobs can take it (flock is not FIFO)
lockrun() { flock $LK "$@"; local rc=$?; sleep 30; return $rc; }
echo "[layer_redundancy] $(date -u +%FT%TZ) pid $$ $*"
