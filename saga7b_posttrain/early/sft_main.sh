#!/bin/bash
# Main-line SFT (2026-11-25: from the base x24q at native theta (no ABF: the long-context
# RoPE change costs ~3 MMLU / ~9 GSM8K, measured today), seq 4096 (= x24q's training length; all short SFT sources fit), all
# verified short data incl. the new R15 / R17 / R18 and the cleaned IF data. The end token (id 9) was never trained in x24q, so
# --reinit-special initialises it from <|eot|>. ~1.5 epochs, lr 1e-5, then the full ev4 eval (NIAH capped at 4k).
# Gate: starts only after R18 finished AND the generated data was audited (file $L/AUDIT_OK_MAIN, created by hand after review).
set -u; source /opt/saga_loop/code/env.sh
waitmark R18_GEN_DONE
while pgrep -f "r1[4-9]_[a-z]*\.py" >/dev/null; do sleep 30; done
until [ -f $L/AUDIT_OK_MAIN ]; do sleep 60; done
SEQ=${SFT_SEQ:-4096}; P=$L/data/pack_main_${SEQ}
python3 $L/code/src_main.py > $L/logs/src_main.log 2>&1; logmd "$(tail -1 $L/logs/src_main.log | cut -c1-300)"
[ -f $P/meta.json ] || $PY_TRAIN $L/code/lpack3.py $L/code/src_main.json $P --seq $SEQ --workers 40 > $L/logs/pack_main.log 2>&1
TOK=$(python3 -c "import json;print(json.load(open('$P/meta.json'))['tokens'])") || { logmd "SFT_MAIN pack failed"; exit 1; }
ACC=32; STEPS=$(( TOK * 3 / 2 / (ACC * SEQ) )); logmd "SFT_MAIN packed $TOK tokens -> $STEPS steps (micro 1, accum $ACC, seq $SEQ, 1.5 epochs)"
# Speed: the LC_FAST kernels + FP8 dense (loss parity checked on the K1 config: 71.6k -> 93.5k tok/s) and micro 4 x accum 8
# (same 32-row global batch as micro 1 x accum 32). If that run produces no checkpoint, the plain trainer runs instead.
FASTK=perf17,swiglu,moe_fp8,pack_tune,route_tune,qk,bf16resid,ce
LC_FP8=dense LC_FAST=$FASTK LC_THETA_G=0 LC_SEQ=$SEQ LC_CKPT=0 ACCUM=8 EV_THETA_G=0 EV_MAXSEQ=8192 NIAH_LENS=4000 \
  bash $L/code/train_eval4.sh main_sft1 lc16k /opt/t18ev/final27/ckpt/x24q.f16.pt $P $STEPS 1e-5 --reinit-special --save-every 1000 --micro 4
if [ -z "$(ls $L/runs/main_sft1/step_*.pt 2>/dev/null)" ]; then
  logmd "SFT_MAIN fast run produced no checkpoint ($(grep -m1 -E 'Error|Traceback' $L/logs/train_main_sft1.log | cut -c1-150)); plain trainer instead"
  mv $L/logs/train_main_sft1.log $L/logs/train_main_sft1.fastfail.log
  LC_THETA_G=0 LC_SEQ=$SEQ LC_CKPT=0 ACCUM=$ACC EV_THETA_G=0 EV_MAXSEQ=8192 NIAH_LENS=4000 \
    bash $L/code/train_eval4.sh main_sft1 lc16k /opt/t18ev/final27/ckpt/x24q.f16.pt $P $STEPS 1e-5 --reinit-special --save-every 1000
fi
logmd "SFT_MAIN_DONE $(ls -t $L/runs/main_sft1/step_*.pt 2>/dev/null | head -1)"
