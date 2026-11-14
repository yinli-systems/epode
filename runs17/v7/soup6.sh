#!/bin/bash
# The average of the two three-step averages: mean3_21500_22000_22500 (/workspace) and soup_25000_25500_26000 -> six
# steps from 21,500 to 26,000 (both workers each), then avg8 + CSQA (fast MoE path) and MMLU on it.
R=/opt/keyframe-v12-20261106; X=/opt/t18/xw23; O=/opt/t18/ev23_26000/soup6; mkdir -p $O; cd $R
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 KF_MOE_GROUPED=1
PY=/opt/omni-tide-20261102/.venv/bin/python; ulimit -n 524288
SF=$X/soup6_21500_26000.f16.pt
[ -s $SF ] || { $PY xw20.py mean $SF.part /workspace/saga_checkpoints/mean3_21500_22000_22500.f16.pt $X/soup_25000_25500_26000.f16.pt 2>&1 | tail -1 && mv $SF.part $SF; }
[ -s $SF ] || { echo "SOUP6 mean failed"; exit 1; }
echo "$(date -u +%T) SOUP6_READY"
q() { n=$1; f=$2; shift 2; $PY runs17/fulleval7b.py --ckpt $SF --out $O/$n --mem-frac $f --specs "$@" > $O/$n.log 2>&1 < /dev/null & sleep 3; }
q core 0.11 arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq,commonsense_qa:0:32
q hs 0.10 hellaswag:0:32
q mmlu 0.11 mmlu:5:16
wait
for l in $O/*.log; do grep -q '^FULLEVAL_ALL_DONE' $l && echo "ok $(basename $l)" || echo "FAILED $(basename $l)"; done
echo "$(date -u +%T) SOUP6_DONE"
