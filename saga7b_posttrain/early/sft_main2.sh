#!/bin/bash
# Main-line SFT v2 (2026-11-25): now after the K stage v2 (k_fast2.sh): the start point is its decision (kfast2 final, its soup with
# x24q, or x24q itself if neither is at least as good as x24q on every gate metric). Before: from the base x24q at native theta (no ABF: the long-context
# RoPE change costs ~3 MMLU / ~9 GSM8K, measured today), seq 4096 (= x24q's training length; all short SFT sources fit), all
# verified short data incl. the new R15 / R17 / R18 and the cleaned IF data. The end token (id 9) was never trained in x24q, so
# --reinit-special initialises it from <|eot|>. ~1.5 epochs, lr 1e-5, then the full ev4 eval (NIAH capped at 4k).
# Gate: starts only after R18 finished AND the generated data was audited (file $L/AUDIT_OK_MAIN, created by hand after review).
set -u; source /opt/saga_loop/code/env.sh
until [ -s $L/kfast2_decision_final.txt ]; do sleep 60; done      # base + extra no-regression gate (k_gate_extra.sh)
while pgrep -f "r1[4-9]_[a-z]*\.py" >/dev/null; do sleep 30; done
until [ -f $L/AUDIT_OK_MAIN ]; do sleep 60; done
case "$(cat $L/kfast2_decision_final.txt)" in final) INIT=$L/runs/kfast2_eval/final.f16.pt ;; soup) INIT=$L/runs/kfast2_eval/soup.f16.pt ;; *) INIT=/opt/t18ev/final27/ckpt/x24q.f16.pt ;; esac
logmd "SFT_MAIN start point $(cat $L/kfast2_decision_final.txt) -> $INIT"
SEQ=${SFT_SEQ:-4096}; P=$L/data/pack_main_${SEQ}
python3 $L/code/src_main.py > $L/logs/src_main.log 2>&1; logmd "$(tail -1 $L/logs/src_main.log | cut -c1-300)"
[ -f $P/meta.json ] || $PY_TRAIN $L/code/lpack3.py $L/code/src_main.json $P --seq $SEQ --workers 40 > $L/logs/pack_main.log 2>&1
TOK=$(python3 -c "import json;print(json.load(open('$P/meta.json'))['tokens'])") || { logmd "SFT_MAIN pack failed"; exit 1; }
ACC=32; STEPS=$(( TOK * 3 / 2 / (ACC * SEQ) )); logmd "SFT_MAIN packed $TOK tokens -> $STEPS steps (micro 1, accum $ACC, seq $SEQ, 1.5 epochs)"
# Speed: the LC_FAST kernels + FP8 dense (loss parity checked on the K1 config: 71.6k -> 93.5k tok/s) and micro 4 x accum 8
# (same 32-row global batch as micro 1 x accum 32). If that run produces no checkpoint, the plain trainer runs instead.
FASTK=perf17,swiglu,moe_fp8,pack_tune,route_tune,qk,bf16resid,ce
LC_FP8=dense LC_FAST=$FASTK LC_THETA_G=0 LC_SEQ=$SEQ LC_CKPT=0 ACCUM=8 EV_THETA_G=0 EV_MAXSEQ=8192 NIAH_LENS=4000 \
  bash $L/code/train_eval4.sh main_sft1 lc16k $INIT $P $STEPS 1e-5 --reinit-special --save-every 1000 --micro 4
if [ -z "$(ls $L/runs/main_sft1/step_*.pt 2>/dev/null)" ]; then
  logmd "SFT_MAIN fast run produced no checkpoint ($(grep -m1 -E 'Error|Traceback' $L/logs/train_main_sft1.log | cut -c1-150)); plain trainer instead"
  mv $L/logs/train_main_sft1.log $L/logs/train_main_sft1.fastfail.log
  LC_THETA_G=0 LC_SEQ=$SEQ LC_CKPT=0 ACCUM=$ACC EV_THETA_G=0 EV_MAXSEQ=8192 NIAH_LENS=4000 \
    bash $L/code/train_eval4.sh main_sft1 lc16k $INIT $P $STEPS 1e-5 --reinit-special --save-every 1000
fi
python3 $L/code/nonreg.py main_sft1 base_x24q_ref > $L/logs/nonreg_sft_vs_base.log 2>&1      # shared base metrics (avg8, MMLU, MMLU-Pro)
python3 $L/code/nonreg.py main_sft1 r12_fix l2_64k r13_fix r16_sem rft0 > $L/logs/nonreg_sft_vs_chat.log 2>&1   # best earlier chat model per metric
logmd "SFT_MAIN_NONREG vs_base: $(tail -1 $L/logs/nonreg_sft_vs_base.log | cut -c1-200) | vs_chat: $(tail -1 $L/logs/nonreg_sft_vs_chat.log | cut -c1-300)"
logmd "SFT_MAIN_DONE $(ls -t $L/runs/main_sft1/step_*.pt 2>/dev/null | head -1)"
