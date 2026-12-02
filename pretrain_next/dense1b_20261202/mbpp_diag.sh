# mbpp_diag.sh: 10 MBPP problems (3-shot) on the final 1B with samples dumped, to see why MBPP (2.0) is far below HumanEval (9.76)
D=/opt/pretrain_next/dense1b_20261202; O=$D/full_eval; C=$D/eval_ckpts/cont_step_0005050.pt
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets TOKENIZERS_PARALLELISM=false HF_ALLOW_CODE_EVAL=1
export PYTHONPATH=$D/hfshim:/opt/pretrain_next/evalsci/models/verse_base:/opt/keyframe-v12-20261106:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace
cd /opt/keyframe-v12-20261106; FE_MEMFRAC=0.05 FE_BATCH=8 FE_LIMIT=10 FE_SAMPLES=$O/mbpp_diag_samples.json CUDA_VISIBLE_DEVICES=0 \
  /opt/omni-tide-20261102/.venv/bin/python /opt/pretrain_next/evalsci/valsuite/main_eval/run_sdp_safe.py $D/full_eval.py $C $D/cfg_dense1b.json $O/mbpp_diag.json mbpp 3 > $O/mbpp_diag.log 2>&1
echo "rc=$?" >> $O/mbpp_diag.log
/opt/fd1t/venv/bin/python -c "
import json; d=json.load(open('$O/mbpp_diag_samples.json'))['mbpp']
for x in d[:3]: print('--- PROMPT TAIL:', x['arguments'][-300:].replace(chr(10),' | ')); print('--- RESP:', str(x['resps'])[:500].replace(chr(10),' | ')); print('--- FILTERED:', str(x['filtered'])[:300].replace(chr(10),' | '), x['metrics'])
"
