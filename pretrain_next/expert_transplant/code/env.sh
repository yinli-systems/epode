# common environment of the expert_transplant workstream (Epode pod). source it.
export W=/opt/pretrain_next/expert_transplant R=/opt/keyframe-v12-20261106 XW=/opt/pretrain_next/saga_expand20b
export PYTHONPATH=$W/code:$XW/code:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/opt/hf17 PYTHONUNBUFFERED=1
export QWEN=/workspace/epode_pod_backup_20261129/other_projects/root_erag/models/Qwen3-30B-A3B-Instruct-2507
export PY=/opt/omni-tide-20261102/.venv/bin/python
echo "[expert_transplant] $(date -u +%FT%TZ) pid $$ $*"
