#!/bin/bash
# Faster final-Saga eval on pod M (2026-11-22 15:59, replaces final27_M.sh): the GPU is idle as soon as Mid-2 ends, so
#   - the x14m fast-MC control starts at once (x14m copied from /workspace), in parallel with eval41_export.sh's export
#   - s27000 / a27000 are hard-linked from the export dir the moment export41.py has written them (no /workspace round trip;
#     the link keeps the data when eval41_export.sh removes its own copy after the verified upload)
#   - s27000 and a27000 start scoring immediately; x27q (= x14m 1/2 + a27000 1/2) is merged on the CPU meanwhile and joins
# Each model: fast_mc (full MC suite) + fulleval7b gen (GSM8K CoT, HE, HE+, MBPP, MBPP+). Rows: /opt/t18ev/final27/full27.jsonl
R=/opt/keyframe-v12-20261106; E=/opt/t18ev; O=$E/final27; X=/workspace/kf_eval41; C=$O/ckpt; W=$E/stable3_eval/weights_mid41; mkdir -p $O $C
PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 \
       HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 FASTMC_ENGINE=$E/fused
say() { echo "$(date -u +%T) FINAL27 $*" | tee -a $O/run.log; }
cd $R
[ -s $C/x14m.f16.pt.md5 ] || { cp $X/x14m.f16.pt $C/x14m.f16.pt && md5sum $C/x14m.f16.pt | cut -c1-32 > $C/x14m.f16.pt.md5; }
[ "$(cat $C/x14m.f16.pt.md5)" = "$(cut -c1-32 $X/x14m.f16.pt.md5)" ] && say "x14m copied, md5 ok" || { say "x14m md5 mismatch"; exit 1; }
( $PY $R/fast_mc.py --ckpt $C/x14m.f16.pt --out $O/x14m_mc.json --budget 98304 > $O/x14m_mc.log 2>&1
  ctl=$(python3 - <<'PYC'
import json
lm = {"avg8": 70.63, "mmlu_5shot": 54.8, "mmlu_pro_5shot": 32.22}
f = json.load(open('/opt/t18ev/final27/x14m_mc.json'))
d = {'avg8': round(f['avg8'] - lm['avg8'], 2), 'mmlu': round(f['mmlu']['acc'] - lm['mmlu_5shot'], 2), 'pro': round(f['leaderboard_mmlu_pro']['acc'] - lm['mmlu_pro_5shot'], 2)}
print(('OK' if all(abs(v) <= 0.3 for v in d.values()) else 'BAD') + ' ' + json.dumps(d) + f" score {f['score_seconds']} s")
PYC
)
  say "control fast_mc on M (x14m vs its lm-eval row): $ctl" ) &
one() { n=$1; f=$C/$n.f16.pt; mkdir -p $O/$n
  $PY $R/fast_mc.py --ckpt $f --out $O/$n/mc.json --budget 65536 > $O/$n/mc.log 2>&1
  EPODE_FAST_GEN=1 $PY $E/fulleval7b.py --ckpt $f --out $O/$n/genA --mem-frac 0.12 \
    --specs gsm8k_cot:8:64 humaneval:0:64 humaneval_plus:0:64 mbpp:3:32 mbpp_plus:3:32 > $O/$n/genA.log 2>&1 < /dev/null
  python3 /opt/ev/full_row.py $O/$n $n | tee -a $O/full27.jsonl >> $X/full27.jsonl; say "row $n $(tail -1 $O/full27.jsonl | cut -c1-900)"; }
until grep -q "s27000 and a27000 exported" $E/stable3_eval/run.log; do sleep 10; done
for n in s a; do ln -f $W/${n}27000.f16.pt $C/m41${n}27000.f16.pt; done
say "export done: s27000 / a27000 linked ($(du -sh $C/m41s27000.f16.pt | cut -f1) each)"
one m41s27000 & sleep 15
one m41a27000 &
CUDA_VISIBLE_DEVICES= nice -n 5 $PY $E/soup2728/soup3.py $C/x27q.f16.pt $C/x14m.f16.pt:1/2 $C/m41a27000.f16.pt:1/2 > $O/merge_x27q.log 2>&1 \
  && md5sum $C/x27q.f16.pt | cut -c1-32 > $C/x27q.f16.pt.md5 && say "built x27q $(cut -c1-12 $C/x27q.f16.pt.md5)" || { say MERGE_FAIL; wait; exit 1; }
one x27q &
wait
cp $C/x27q.f16.pt $X/x27q.f16.pt.part && mv $X/x27q.f16.pt.part $X/x27q.f16.pt && cp $C/x27q.f16.pt.md5 $X/x27q.f16.pt.md5
say FINAL27_DONE
