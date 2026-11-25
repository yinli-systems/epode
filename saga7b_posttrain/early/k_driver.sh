#!/bin/bash
# Saga v2 core: K-stage knowledge CPT (~3B tokens, 32k, theta_g 4e6, replay) from the best model -> eval -> big SFT on ALL verified data -> eval.
# Starts once all data generation (R14..R18) is done. Named k_* (not ev_*) on purpose.
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
waitmark R19_DONE
while pgrep -f "saga_loop/code/ev|lc_train.py|r1[4-9]_[a-z]*\.py" >/dev/null; do sleep 30; done
logmd "K_STAGE_START"
$PY_TRAIN $L/code/kmix.py > $L/logs/kmix.log 2>&1; logmd "KMIX $(grep -v KMIX_DONE $L/logs/kmix.log | tr '\n' ' ' | cut -c1-600)"
until [ -f $L/data/pack_k_16k/meta.json ] && ! pgrep -f "pack_k_16k" >/dev/null; do sleep 30; done
logmd "K_PACKED $(grep PACKED $L/logs/pack_k.log | head -1 | cut -c1-240)"
B=$(python3 $L/code/best.py rft0 r16_sem r13_fix l2_64k 2>/dev/null | head -1 | cut -d' ' -f1); INIT=$(ls -t $L/runs/$B/step_*.pt | head -1); logmd "K base = $B ($INIT)"
TOK=$(python3 -c "import json;print(json.load(open('$L/data/pack_k_16k/meta.json'))['tokens'])"); STEPS=$(( TOK / 262144 )); [ $STEPS -gt 12000 ] && STEPS=12000
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EV_THETA_G=4000000 EV_MAXSEQ=131072 LC_THETA_G=4000000 LC_SEQ=16384 LC_CKPT=8 ACCUM=16 bash $L/code/train_eval4.sh k1_know lc16k $INIT $L/data/pack_k_16k $STEPS 1.5e-5 --save-every 2000
logmd "K_DONE"
# L3: 128k ABF on the global layers (theta_g 1e7), natural long docs (l3_long, ~4B tok available) + ~1/3 short replay (ProLong recipe)
python3 - <<'PY2'
import json
s = [['chatqa2', '/opt/saga_loop/data/big/chatqa2_long.jsonl', 'chat', 30000, 1.0, False], ['r19_long', '/opt/saga_loop/data/big/r19_long.jsonl', 'chat', 999999, 1.0, False], ['longalign', '/opt/saga_loop/dl/long/THUDM__LongAlign-10k/long.jsonl', 'chat', 99999, 1.0, False],
     ['longmagpie', '/opt/saga_loop/data/big/longmagpie.jsonl', 'chat', 8000, 0.5, False], ['l3_long', '/opt/saga_loop/data/big/l3_long.jsonl', 'lm', 5000, 1.0, False], ['books2', '/opt/saga_loop/data/cpt2/books.jsonl', 'lm', 9999999, 1.0, False],
     ['short_web2', '/opt/saga_loop/data/cpt2/short_web.jsonl', 'lm', 9999999, 1.0, False], ['wiki_zh_k', '/opt/saga_loop/data/kmix/wiki_zh.jsonl', 'lm', 150000, 1.0, False],
     ['lc32_mdqa', '/opt/saga_loop/data/lc32/lc_mdqa.jsonl', 'chat', 99999, 0.5, False], ['lc32_kv', '/opt/saga_loop/data/lc32/lc_kv.jsonl', 'chat', 99999, 0.5, False],
     ['r16_sem', '/opt/saga_loop/data/big/r16_sem.jsonl', 'chat', 20000, 0.5, False], ['r13', '/opt/saga_loop/data/r13_sft.jsonl', 'chat', 99999, 0.5, False], ['math_sft2', '/opt/saga_loop/data/r3/math_sft2.jsonl', 'chat', 8000, 0.5, False]]
json.dump(s, open('/opt/saga_loop/code/src_l3.json', 'w'), indent=0)
PY2
[ -f $L/data/pack_l3_128k/meta.json ] || $PY_TRAIN $L/code/lpack3.py $L/code/src_l3.json $L/data/pack_l3_128k --seq 131072 --workers 32 > $L/logs/pack_l3.log 2>&1
logmd "L3_PACKED $(grep PACKED $L/logs/pack_l3.log | head -1 | cut -c1-240)"
KCK=$(ls -t $L/runs/k1_know/step_*.pt | head -1)
TOK=$(python3 -c "import json;print(json.load(open('$L/data/pack_l3_128k/meta.json'))['tokens'])"); STEPS=$(( TOK / 524288 )); [ $STEPS -gt 1600 ] && STEPS=1600
EV_THETA_G=10000000 EV_MAXSEQ=131072 NIAH_LENS=8192,32000,65536,100000,127000 LC_THETA_G=10000000 LC_SEQ=131072 LC_CKPT=24 ACCUM=4 bash $L/code/train_eval4.sh l3_128k lc16k $KCK $L/data/pack_l3_128k $STEPS 1e-5 --save-every 400
L3CK=$(ls -t $L/runs/l3_128k/step_*.pt 2>/dev/null | head -1)
if [ -n "$L3CK" ]; then echo 10000000 > $L/theta_g.txt; BASECK=$L3CK; logmd "L3_DONE $L3CK"; else echo 4000000 > $L/theta_g.txt; BASECK=$KCK; logmd "L3_FAIL -> big SFT from K"; fi
TG=$(cat $L/theta_g.txt)
python3 $L/code/src_big.py > $L/logs/src_big.log 2>&1; logmd "$(cat $L/logs/src_big.log)"
$PY_TRAIN $L/code/lpack3.py $L/code/src_big.json $L/data/pack_big_16k --seq 65536 --workers 40 > $L/logs/pack_big.log 2>&1
logmd "BIG_PACKED $(grep PACKED $L/logs/pack_big.log | head -1 | cut -c1-240)"
TOK=$(python3 -c "import json;print(json.load(open('$L/data/pack_big_16k/meta.json'))['tokens'])"); STEPS=$(( TOK * 3 / 2 / 262144 ))
EV_THETA_G=$TG EV_MAXSEQ=131072 LC_THETA_G=$TG LC_SEQ=65536 LC_CKPT=24 ACCUM=4 bash $L/code/train_eval4.sh big_sft1 lc16k $BASECK $L/data/pack_big_16k $STEPS 1e-5
logmd "BIG_SFT_DONE"
