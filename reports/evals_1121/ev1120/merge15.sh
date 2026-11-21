#!/bin/bash
# merges of the mid41 step-15000 mean a15000 (1/2 + 1/2) with mxs (x15m) and xa11 (x15a); v13 harness, OOM-safe
B=/opt/ev1120/ev1120_bundle; R=$B/repo; C=/opt/ev41/ckpt; K=/opt/ev1120/ckpt; O=/opt/ev1120/out; PY=/opt/ev1120/venv/bin/python
export PYTHONPATH=$R:$B/kfv3:$B/ace PYTHONUNBUFFERED=1 HF_ALLOW_CODE_EVAL=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "$(date -u +%T) EVG4 $*" >> $O/summary.log; }
A=$C/m41a15000.f16.pt
[ -s $C/x15m.f16.pt ] || $PY /opt/t18ev/soup2728/soup3.py $C/x15m.f16.pt $K/saga_mxs.f16.pt:1/2 $A:1/2 >> $O/merge15.log 2>&1
[ -s $C/x15a.f16.pt ] || $PY /opt/t18ev/soup2728/soup3.py $C/x15a.f16.pt $K/saga_xa11.f16.pt:1/2 $A:1/2 >> $O/merge15.log 2>&1
(cd $C && md5sum x15m.f16.pt | cut -c1-32 > x15m.f16.pt.md5 && md5sum x15a.f16.pt | cut -c1-32 > x15a.f16.pt.md5)
say "merges15 built: x15m $(cut -c1-8 $C/x15m.f16.pt.md5) x15a $(cut -c1-8 $C/x15a.f16.pt.md5)"
until grep -q V13_15000_DONE $O/summary.log; do sleep 20; done      # after the a15000 / s15000 generation runs
cd $R
ev() {
  for try in 1 2 3 4 5 6; do
    for w in $(seq 240); do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "${f:-0}" -ge 51200 ] && break; sleep 30; done
    t0=$(date +%s); timeout 7200 $PY $R/eval_kf12.py --ckpt $1 --cfg kf7b65_cfg.json --tokenizer tok17/bpe65536_r1.json --out $O/$2.json --tasks $3 --mc 100000 --docs 300 --gsm 400 --mbpp 200 > $O/$2.log 2>&1
    rc=$?; [ $rc = 0 ] && break
    grep -qE "OutOfMemoryError|CUDA error: out of memory" $O/$2.log && { say "$2 OOM (try $try), retry"; sleep 60; continue; }
    break
  done
  say "$2 rc=$rc $(( $(date +%s) - t0 )) s $($PY -c "import json;d=json.load(open('$O/$2.json'));m=d.get('mc',{});print('avg8',m.get('avg8'),'mmlu',m.get('mmlu'),'cloze',m.get('mmlu_cf'),'hs',m.get('hellaswag'),'wg',m.get('winogrande'),'gsm',d.get('gsm8k'),'mbpp',d.get('mbpp'),'he_raw',d.get('humaneval_raw'),'he_rstrip',d.get('humaneval_rstrip'))" 2>&1 | tail -1)"; }
for n in x15m x15a; do ev $C/$n.f16.pt ${n}_v13 mc; done
for n in x15m x15a; do ev $C/$n.f16.pt ${n}_v13gen humaneval_raw,humaneval_rstrip,gsm8k,mbpp; done
say MERGE15_DONE
