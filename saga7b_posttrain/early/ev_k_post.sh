#!/bin/bash
# continuation of the K stage after K1 (K1 itself was launched at 01:02 by the earlier driver and runs under train_guard.sh). Named ev_* so the generators wait.
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
N=k1_know; INIT=/opt/t18ev/final27/ckpt/x24q.f16.pt; MI=2; AC=8; CK=0
while pgrep -f "train_guard.sh k1_know " >/dev/null; do sleep 60; done
[ -s $L/runs/$N/FINAL.txt ] || { logmd "K_FAIL K1 did not finish (no FINAL.txt)"; exit 1; }
CK1=$(cat $L/runs/$N/FINAL.txt); logmd "K1_DONE $CK1"
bash $L/code/ev_base.sh k1 $CK1 4000000 > $L/logs/evbase_k1.log 2>&1; logmd "BASE_EVAL k1 $(tail -1 $L/logs/evbase_k1.log | cut -c1-600)"
D3=$L/data/pack_k3_16k; [ -f $L/data/pack_k3b_16k/meta.json ] && D3=$L/data/pack_k3b_16k
TOK=$(python3 -c "import json;print(json.load(open('$D3/meta.json'))['tokens'])"); STEPS=$(( TOK / (16384 * MI * AC) )); [ $STEPS -gt 6000 ] && STEPS=6000
bash $L/code/train_guard.sh ${N}_anneal $CK1 $D3 $STEPS 1e-5 30 $MI $AC $CK && { CK2=$(cat $L/runs/${N}_anneal/FINAL.txt); cp $CK2 $L/runs/$N/step_anneal_final.pt; touch $L/runs/$N/step_anneal_final.pt; logmd "K2_DONE $CK2"; } || logmd "K2_FAIL (continuing with K1)"
FCK=$(ls -t $L/runs/$N/step_*.pt | head -1); logmd "TRAIN_DONE $N $FCK"
bash $L/code/ev_base.sh k2 $FCK 4000000 > $L/logs/evbase_k2.log 2>&1; logmd "BASE_EVAL k2 $(tail -1 $L/logs/evbase_k2.log | cut -c1-600)"
[ -f $L/eval/base_x24q/summary.json ] || { bash $L/code/ev_base.sh x24q $INIT 0 > $L/logs/evbase_x24q.log 2>&1; logmd "BASE_EVAL x24q $(tail -1 $L/logs/evbase_x24q.log | cut -c1-600)"; }
EV_THETA_G=4000000 EV_MAXSEQ=131072 bash $L/code/ev4.sh $N $FCK > $L/logs/ev_$N.log 2>&1
logmd "K_DONE"
