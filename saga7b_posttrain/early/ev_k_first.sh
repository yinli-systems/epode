#!/bin/bash
# K stage (from base x24q), full GPU, resilient training (train_guard.sh). Named ev_* so the data generators wait.
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
while pgrep -f "tp_probe.sh" >/dev/null; do sleep 10; done
cp $L/logs/tp_probe.txt $L/logs/tp_probe_round1.txt
TP_CFGS="2 16 0|4 8 0" ; TP_CFGS="2 16 0" bash $L/code/tp_probe.sh /opt/t18ev/final27/ckpt/x24q.f16.pt $L/data/pack_k2_16k > /dev/null 2>&1; cat $L/logs/tp_probe.txt >> $L/logs/tp_probe_round1.txt; cp $L/logs/tp_probe_round1.txt $L/logs/tp_probe.txt
while pgrep -f "lc_train.py" >/dev/null || pgrep -f "code/ev4.sh" >/dev/null || pgrep -f "r15_reason.py" >/dev/null; do sleep 15; done
INIT=/opt/t18ev/final27/ckpt/x24q.f16.pt; N=k1_know
# safety margin: pick the fastest config whose probe peak is <= 225 GB (leave ~50 GB for long-run fragmentation)
B=$(sort -k4 -n -r $L/logs/tp_probe.txt | awk '$5!="OOM" && $5+0<=200 {print $1, $2, $3, $4, $5; exit}'); logmd "TP_PROBE $(tr '\n' ';' < $L/logs/tp_probe.txt) -> chosen $B"
set -- $B; MI=${1:-1}; AC=${2:-16}; CK=${3:-4}
TOK=$(python3 -c "import json;print(json.load(open('$L/data/pack_k2_16k/meta.json'))['tokens'])"); STEPS=$(( TOK / (16384 * MI * AC) )); [ $STEPS -gt 15000 ] && STEPS=15000
KLR=1.5e-5; [ $((MI * AC)) -ge 32 ] && KLR=2e-5; logmd "K1 config micro=$MI accum=$AC ckpt=$CK steps=$STEPS lr=$KLR"
bash $L/code/train_guard.sh $N $INIT $L/data/pack_k2_16k $STEPS $KLR 100 $MI $AC $CK || exit 1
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
