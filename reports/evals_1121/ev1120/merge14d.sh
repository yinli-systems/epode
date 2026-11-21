#!/bin/bash
# v13-harness scoring of the three a14000 merges (built by merge14.sh) + the s14000 multiple-choice rerun, with OOM retry:
# the GPU is shared with another tenant (~153 GB) and the lm-eval queue, so a job that hits CUDA OOM waits and retries.
B=/opt/ev1120/ev1120_bundle; R=$B/repo; C=/opt/ev41/ckpt; O=/opt/ev1120/out; PY=/opt/ev1120/venv/bin/python
export PYTHONPATH=$R:$B/kfv3:$B/ace PYTHONUNBUFFERED=1 HF_ALLOW_CODE_EVAL=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "$(date -u +%T) EVG4 $*" >> $O/summary.log; }
until [ -e /opt/ev41/res_ctl_mxs/DONE ]; do sleep 20; done        # start after the lm-eval control frees its memory
cd $R
ev() {
  for try in 1 2 3 4 5 6; do
    for w in $(seq 240); do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "${f:-0}" -ge 51200 ] && break; sleep 30; done   # wait for >= 50 GB free (shared GPU)
    t0=$(date +%s); timeout 7200 $PY $R/eval_kf12.py --ckpt $1 --cfg kf7b65_cfg.json --tokenizer tok17/bpe65536_r1.json --out $O/$2.json --tasks $3 --mc 100000 --docs 300 --gsm 400 --mbpp 200 > $O/$2.log 2>&1
    rc=$?; [ $rc = 0 ] && break
    grep -qE "OutOfMemoryError|CUDA error: out of memory" $O/$2.log && { say "$2 OOM (try $try), retry in 60 s"; sleep 60; continue; }
    break
  done
  say "$2 rc=$rc $(( $(date +%s) - t0 )) s $($PY -c "import json;d=json.load(open('$O/$2.json'));m=d.get('mc',{});print('avg8',m.get('avg8'),'mmlu',m.get('mmlu'),'cloze',m.get('mmlu_cf'),'hs',m.get('hellaswag'),'wg',m.get('winogrande'),'gsm',d.get('gsm8k'),'mbpp',d.get('mbpp'),'he_raw',d.get('humaneval_raw'),'he_rstrip',d.get('humaneval_rstrip'))" 2>&1 | tail -1)"; }
for n in x14a x14b x14m; do ev $C/$n.f16.pt ${n}_v13 mc; done
ev $C/m41s14000.f16.pt m41s14000_v13 mc; say MERGE_MC_DONE
for n in x14a x14b x14m; do ev $C/$n.f16.pt ${n}_v13gen humaneval_raw,humaneval_rstrip,gsm8k,mbpp; done
say MERGE14_DONE
