# common environment of this workstream (Epode pod). source it.
export W=/opt/pretrain_next/saga_expand20b R=/opt/keyframe-v12-20261106
export PYTHONPATH=$W/code:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_HOME=/opt/hf17 FASTMC_ENGINE=/opt/pretrain_next/saga_expand20b/engine PYTHONUNBUFFERED=1
export PY=/opt/omni-tide-20261102/.venv/bin/python
echo "[saga_expand20b] $(date -u +%FT%TZ) pid $$ $*"
