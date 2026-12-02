#!/bin/bash
# mbpp_lf_run.sh (2026-12-02 18:55Z): MBPP's 3 few-shot examples carry Windows line endings (\r\n, 11 CRs per prompt); our training
# pipeline normalises \r away, so the 1B never saw a CR and its MBPP output degrades (2.0 vs HumanEval 9.76; Qwen 30.4 / 29.27).
# Variant task mbpp_lf = lm-eval mbpp with the few-shot code's \r\n -> \n (nothing else changed), run on all three models for a fair table.
D=/opt/pretrain_next/dense1b_20261202; O=$D/full_eval; C=$D/eval_ckpts/cont_step_0005050.pt; TK=$D/lm_tasks/mbpp_lf
T=/opt/omni-tide-20261102/.venv/lib/python3.12/site-packages/lm_eval/tasks/mbpp; mkdir -p $TK
sed 's/^task: mbpp$/task: mbpp_lf/' $T/mbpp.yaml > $TK/mbpp_lf.yaml; cp $T/utils.py $TK/utils.py
cat >> $TK/utils.py <<'PY'


_orig_list_fewshot_samples = list_fewshot_samples


def list_fewshot_samples():   # mbpp_lf: same 3 examples, Windows line endings normalised (\r\n -> \n)
    return [dict(d, code=d["code"].replace("\r\n", "\n")) for d in _orig_list_fewshot_samples()]
PY
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets TOKENIZERS_PARALLELISM=false HF_ALLOW_CODE_EVAL=1
export PYTHONPATH=$D/hfshim:/opt/pretrain_next/evalsci/models/verse_base:/opt/keyframe-v12-20261106:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace
PY=/opt/omni-tide-20261102/.venv/bin/python; R=/opt/pretrain_next/evalsci/valsuite/main_eval/run_sdp_safe.py; LE=/opt/omni-tide-20261102/.venv/lib/python3.12/site-packages/lm_eval/__main__.py
say(){ echo "$(date -u +%T) $*" >> $O/progress.log; }
cd /opt/keyframe-v12-20261106; FE_MEMFRAC=0.1 FE_BATCH=16 FE_INCLUDE=$TK CUDA_VISIBLE_DEVICES=0 $PY $R $D/full_eval.py $C $D/cfg_dense1b.json $O/ours_mbpplf3.json mbpp_lf 3 > $O/ours_mbpplf3.log 2>&1; say "ours mbpp_lf3 rc=$?"
cd /opt/tmp; M=/opt/pretrain_next/evalsci/models
for x in "prelude1b:$M/Prelude-1B-Base" "qwen25_0.5B:$M/Qwen2.5-0.5B"; do n=${x%%:*}; p=${x#*:}
  CUDA_VISIBLE_DEVICES=0 $PY $R $LE --model hf --model_args pretrained=$p,dtype=bfloat16 --tasks mbpp_lf --include_path $TK --num_fewshot 3 --batch_size 32 \
    --confirm_run_unsafe_code --output_path $O/${n}_mbpplf3 > $O/${n}_mbpplf3.log 2>&1; say "$n mbpp_lf3 rc=$?"; done
say "MBPP_LF_DONE"
