#!/bin/bash
# New RTX PRO 6000 eval pod mr5zc5iw0zm8ql (2026-11-22): Mid-2 steps 21000 and 23000, fast deep eval.
# 1. waits for the deploy (venv + /opt/ev/ATTN) and prep_pro6000.sh (x14m + caches, PREP_DONE)
# 2. control: olmo_fast.py on x14m must reproduce the 2026-11-21 radar (every task within 0.6 of x14m_olmo_fast.json) -> else stop
# 3. models in order of interest: x21q (x14m 1/2 + a21000 1/2), m41a21000, then x23q, m41a23000 when the step-23000
#    export lands (export23.sh on M), then the single checkpoints m41s21000, m41s23000.
#    Each: lm-eval row (eval41_score.sh, ~23 min, all four queues at once) + OLMo radar (olmo_fast.py, ~3 min).
C=/opt/ev41/ckpt; L=/opt/ev41/run.log; X=/workspace/kf_eval41; R=/opt/keyframe-v12-20261106; mkdir -p $C /opt/ev41
say() { echo "$(date -u +%T) EV22 $*" >> $L; }
until [ -s /opt/ev/ATTN ] && grep -q PREP_DONE /opt/ev/prep.log 2>/dev/null && grep -qE "x14m ok|x14m2 FAIL" /opt/ev/prep.log; do sleep 20; done
grep -q "x14m ok" /opt/ev/prep.log || { say "x14m copy failed"; exit 1; }
cp /opt/ev/olmo_fast.py $R/olmo_fast.py; cp /opt/ev/run_olmo.sh $R/runs17/mid41/run_olmo.sh   # not on pod M, so not in the deploy
say "env ready, attention $(cat /opt/ev/ATTN)"
bash $R/runs17/mid41/run_olmo.sh x14m_ctl $C/x14m.f16.pt
ok=$(python3 /opt/ev/ol22.py /opt/ev/olmo/x14m_ctl.json /opt/ev/x14m_ref_olmo.json)
say "control x14m olmo_fast vs 2026-11-21: $ok"
ok=${ok%% *}
[ "$ok" = OK ] || { say "CONTROL_FAIL"; exit 1; }
get() { n=$1; [ -s $C/$n.f16.pt.md5 ] && return 0
  for i in $(seq 360); do [ -s $X/$n.f16.pt.md5 ] && break; sleep 30; done
  cp $X/$n.f16.pt $C/$n.f16.pt.part && mv $C/$n.f16.pt.part $C/$n.f16.pt && g=$(md5sum $C/$n.f16.pt | cut -c1-32) && [ "$g" = "$(cut -c1-32 $X/$n.f16.pt.md5)" ] && echo $g > $C/$n.f16.pt.md5 && say "copied $n ${g:0:12}"; }
mrg() { o=$1; a=$2; [ -s $C/$o.f16.pt.md5 ] && return 0
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$R /opt/ev/venv/bin/python /opt/t18ev/soup2728/soup3.py $C/$o.f16.pt $C/x14m.f16.pt:1/2 $C/$a.f16.pt:1/2 > /opt/ev41/merge_$o.log 2>&1 \
    && md5sum $C/$o.f16.pt | cut -c1-32 > $C/$o.f16.pt.md5 && say "built $o $(cut -c1-12 $C/$o.f16.pt.md5)"; }
run() { n=$1; bash $R/runs17/mid41/eval41_score.sh $n $C/$n.f16.pt; bash $R/runs17/mid41/run_olmo.sh $n $C/$n.f16.pt
  say "radar $n $(python3 /opt/ev/ol22.py /opt/ev/olmo/$n.json)"; }
get m41a21000 && mrg x21q m41a21000 && run x21q
run m41a21000
get m41a23000 && mrg x23q m41a23000 && run x23q
run m41a23000
get m41s21000 && run m41s21000
get m41s23000 && run m41s23000
say SCORE22_DONE
