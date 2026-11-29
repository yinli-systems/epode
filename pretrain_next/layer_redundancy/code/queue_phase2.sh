#!/bin/bash
# phase 2b/2c queue: greedy searches, multi-layer variants, merges (each GPU step under the shared lock).
source /opt/pretrain_next/layer_redundancy/code/env.sh queue_phase2
cd $W/code
$PY analyze_ablate.py > $W/logs/analyze_ablate.log 2>&1 || { echo ANALYZE_ABLATE_FAIL; tail $W/logs/analyze_ablate.log; }
[ -f $W/results/greedy_layer.json ] && grep -q '"removed": \[[0-9, ]*\]' $W/results/greedy_layer.json && [ $(python3 -c "import json;print(len(json.load(open('$W/results/greedy_layer.json'))['history']))") -ge 9 ] || \
  lockrun $PY greedy_drop.py --unit layer --steps 8 --out $W/results/greedy_layer.json > $W/logs/greedy_layer.log 2>&1
grep GREEDY $W/logs/greedy_layer.log | tail -9
[ -f $W/results/greedy_attn.json ] && [ $(python3 -c "import json;print(len(json.load(open('$W/results/greedy_attn.json'))['history']))") -ge 13 ] || \
  lockrun $PY greedy_drop.py --unit attn --steps 12 --out $W/results/greedy_attn.json > $W/logs/greedy_attn.log 2>&1
grep GREEDY $W/logs/greedy_attn.log | tail -13
$PY make_variants_multi.py > $W/logs/make_multi.log 2>&1 || { echo MAKE_MULTI_FAIL; tail $W/logs/make_multi.log; exit 1; }
./run_ablate.sh $W/results/ablate_multi.jsonl $(ls $W/code/variants/multi_*.json)
./run_ablate.sh $W/results/ablate_merge.jsonl $(ls $W/code/variants/merge_*.json)
echo QUEUE_PHASE2_DONE
