#!/bin/bash
# avg8_prelude.sh: Prelude-1B-Base through OUR avg8 harness (lm-eval 0.4.13, 0-shot, full sets, acc_norm; WinoGrande/BoolQ acc) so the
# comparison with the 1B dense is exact (its card used lm-eval 0.4.9 and has no SciQ). GPU0, shared with training.
D=/opt/pretrain_next/dense1b_20261202; mkdir -p $D/avg8
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRITON_CACHE_DIR=/opt/cache/triton
cd /opt/tmp; PY=/opt/omni-tide-20261102/.venv/bin/python
CUDA_VISIBLE_DEVICES=0 $PY /opt/pretrain_next/evalsci/valsuite/main_eval/run_sdp_safe.py /opt/omni-tide-20261102/.venv/lib/python3.12/site-packages/lm_eval/__main__.py --model hf --model_args pretrained=/opt/pretrain_next/evalsci/models/Prelude-1B-Base,dtype=bfloat16 \
  --tasks hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq --batch_size 32 --output_path $D/avg8/prelude_ours_harness > $D/avg8/prelude_ours_harness.log 2>&1
echo "RC=$?" >> $D/avg8/prelude_ours_harness.log
f=$(ls -t $(find $D/avg8/prelude_ours_harness -name "results*.json") | head -1)
$PY - "$f" <<'PY' >> $D/avg8/prelude_ours_harness.log
import json, sys
r = json.load(open(sys.argv[1]))['results']
m = {t: r[t].get('acc,none' if t in ('winogrande', 'boolq') else 'acc_norm,none', r[t].get('acc,none')) * 100 for t in r}
print('AVG8', round(sum(m.values()) / len(m), 2), json.dumps({k: round(v, 2) for k, v in m.items()}))
PY
