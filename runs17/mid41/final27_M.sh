#!/bin/bash
# Pod M after Mid-2 (step 27000, ~16:00 UTC 2026-11-22): final Saga candidates scored on M's own GPU (the eval pod trains the
# Canto chat model then). Waits for eval41_export.sh (READY_27000: m41s27000 = step 27000, m41a27000 = mean of 25k/26k/27k)
# and for the trainer to exit; builds x27q = x14m 1/2 + a27000 1/2 (the x21q recipe, best so far); then
#   control  fast_mc.py on x14m must reproduce its lm-eval row (avg8 / MMLU / MMLU-Pro within 0.3, as on the eval pod)
#   score    x27q, m41a27000, m41s27000: fast_mc (full MC suite) + fulleval7b gen (GSM8K CoT, HE, HE+, MBPP, MBPP+), 3 at once
# Rows: /opt/t18ev/final27/full27.jsonl + /workspace/kf_eval41/full27.jsonl; log /opt/t18ev/final27/run.log
R=/opt/keyframe-v12-20261106; E=/opt/t18ev; O=$E/final27; X=/workspace/kf_eval41; C=$O/ckpt; mkdir -p $O $C
PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 \
       HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 FASTMC_ENGINE=$E/fused
say() { echo "$(date -u +%T) FINAL27 $*" | tee -a $O/run.log; }
get() { s=$X/$1.f16.pt; d=$C/$1.f16.pt; [ -s $d.md5 ] && return 0
  cp $s $d.part && mv $d.part $d && g=$(md5sum $d | cut -c1-32) && [ "$g" = "$(cut -c1-32 $s.md5)" ] && echo $g > $d.md5 && say "copied $1 ${g:0:12}"; }
until [ -e $X/READY_27000 ]; do sleep 60; done
until ! pgrep -f "train_text13.*runs7b/mid41" > /dev/null; do sleep 30; done
say "Mid-2 done and exported; trainer gone: GPU free"
get x14m && get m41a27000 && get m41s27000 || { say "COPY_FAIL"; exit 1; }
CUDA_VISIBLE_DEVICES= nice -n 10 $PY $E/soup2728/soup3.py $C/x27q.f16.pt $C/x14m.f16.pt:1/2 $C/m41a27000.f16.pt:1/2 > $O/merge_x27q.log 2>&1 \
  && md5sum $C/x27q.f16.pt | cut -c1-32 > $C/x27q.f16.pt.md5 && say "built x27q $(cut -c1-12 $C/x27q.f16.pt.md5)" || { say MERGE_FAIL; exit 1; }
cp $C/x27q.f16.pt $X/x27q.f16.pt.part && mv $X/x27q.f16.pt.part $X/x27q.f16.pt && cp $C/x27q.f16.pt.md5 $X/x27q.f16.pt.md5
cd $R
$PY $R/fast_mc.py --ckpt $C/x14m.f16.pt --out $O/x14m_mc.json --budget 98304 > $O/x14m_mc.log 2>&1
ctl=$(python3 - <<'PYC'
import json
lm = {"hellaswag": 71.63, "arc_challenge": 48.63, "arc_easy": 77.48, "piqa": 78.45, "winogrande": 66.54, "boolq": 81.1,
      "openbookqa": 43.8, "sciq": 97.4, "avg8": 70.63, "mmlu_5shot": 54.8, "mmlu_pro_5shot": 32.22}
f = json.load(open('/opt/t18ev/final27/x14m_mc.json'))
d = {'avg8': round(f['avg8'] - lm['avg8'], 2), 'mmlu': round(f['mmlu']['acc'] - lm['mmlu_5shot'], 2),
     'pro': round(f['leaderboard_mmlu_pro']['acc'] - lm['mmlu_pro_5shot'], 2)}
print(('OK' if all(abs(v) <= 0.3 for v in d.values()) else 'BAD') + ' ' + json.dumps(d) + f" score {f['score_seconds']} s")
PYC
)
say "control fast_mc on M (x14m): $ctl"; [ "${ctl%% *}" = OK ] || { say CONTROL_FAIL; exit 1; }
one() { n=$1; f=$C/$n.f16.pt; mkdir -p $O/$n
  $PY $R/fast_mc.py --ckpt $f --out $O/$n/mc.json --budget 65536 > $O/$n/mc.log 2>&1
  EPODE_FAST_GEN=1 $PY $E/fulleval7b.py --ckpt $f --out $O/$n/genA --mem-frac 0.12 \
    --specs gsm8k_cot:8:64 humaneval:0:64 humaneval_plus:0:64 mbpp:3:32 mbpp_plus:3:32 > $O/$n/genA.log 2>&1 < /dev/null
  python3 /opt/ev/full_row.py $O/$n $n | tee -a $O/full27.jsonl >> $X/full27.jsonl; say "row $n $(tail -1 $O/full27.jsonl | cut -c1-900)"; }
for n in x27q m41a27000 m41s27000; do one $n & sleep 20; done; wait
say FINAL27_DONE
