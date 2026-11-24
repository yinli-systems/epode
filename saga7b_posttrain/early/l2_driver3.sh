#!/bin/bash
# L2: 64k ABF (theta_g 4e6) continued pretraining from the best ABF model; memory/throughput probe incl. 128k; long evals to 128k.
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
until grep -q CPT2_DATA $L/logs/cpt2_data.log 2>/dev/null; do sleep 30; done
logmd "L2_PACK_START $(tail -1 $L/logs/cpt2_data.log | cut -c1-200)"
[ -f $L/data/pack_l2_64k/meta.json ] || $PY_TRAIN $L/code/lpack3.py $L/code/src_l2.json $L/data/pack_l2_64k --seq 65536 --workers 48 > $L/logs/pack_l2.log 2>&1
logmd "L2_PACKED $(grep PACKED $L/logs/pack_l2.log | head -1 | cut -c1-220)"
until grep -q "FINAL_DRIVER_DONE" /workspace/saga_loop/LOG.md; do sleep 30; done
logmd "R13_DATA_START"
[ -s $L/data/r13_sft.jsonl ] || retry $PY_VLLM $L/code/r13_data.py $L/data/r13_sft.jsonl > $L/logs/r13_data.log 2>&1
logmd "R13_DATA_DONE $(grep R13_DATA $L/logs/r13_data.log | tail -1 | cut -c1-300)"
B=$(python3 $L/code/best.py r10_cpt32 r11_chat r12_fix m2 | head -1 | cut -d' ' -f1); BCK=$(ls -t $L/runs/$B/step_*.pt | head -1); logmd "L2 base = $B ($BCK)"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LC_THETA_G=4000000
# probe: seq x ckpt-layers -> peak memory and tokens/s (4 steps each)
for cfg in "65536 8" "65536 16" "65536 24" "131072 24"; do set -- $cfg
  LC_SEQ=$1 LC_CKPT=$2 timeout 900 $PY_TRAIN $L/code/lc_train.py --kind saga7b --init $BCK --data $L/data/pack_l2_64k --out $L/runs/probe --steps 100 --stop-step 4 \
     --micro 1 --accum 2 --lr 1e-6 --warmup 1 --no-reinit-special --val-every 100000 --save-every 100000 > $L/logs/probe_$1_$2.log 2>&1
  logmd "PROBE seq=$1 ckpt=$2 $(grep -E '"step": 4,' $L/logs/probe_$1_$2.log | grep -oE '"tok_s": [0-9]+|"peak_gib": [0-9.]+' | tr '\n' ' ') $(grep -c OutOfMemory $L/logs/probe_$1_$2.log | sed 's/^/oom=/')"
done
rm -rf $L/runs/probe
CK=24; for c in 8 16; do grep -E "PROBE seq=65536 ckpt=$c " /workspace/saga_loop/LOG.md | tail -1 | grep -q '"peak_gib": \(9[0-9]\|1[01][0-9]\)\.' && grep -E "PROBE seq=65536 ckpt=$c " /workspace/saga_loop/LOG.md | tail -1 | grep -q "oom=0" && { CK=$c; break; }; done
logmd "L2 chosen ckpt_layers=$CK"
EV_THETA_G=4000000 EV_MAXSEQ=131072 LC_SEQ=65536 LC_CKPT=$CK ACCUM=8 bash $L/code/train_eval4.sh l2_64k lc16k $BCK $L/data/pack_l2_64k 1200 1.2e-5 --save-every 400
logmd "L2_DONE"
CK2=$(ls -t $L/runs/l2_64k/step_*.pt | head -1)
$PY_TRAIN $L/code/lpack3.py $L/code/src_r13.json $L/data/pack_r13_16k --seq 16384 --workers 48 > $L/logs/pack_r13.log 2>&1
logmd "R13_PACKED $(grep PACKED $L/logs/pack_r13.log | head -1 | cut -c1-200)"
LC_THETA_G=4000000 EV_THETA_G=4000000 EV_MAXSEQ=131072 LC_SEQ=16384 LC_CKPT=8 bash $L/code/train_eval4.sh r13_fix lc16k $CK2 $L/data/pack_r13_16k 130 1e-5
logmd "R13_DONE"
