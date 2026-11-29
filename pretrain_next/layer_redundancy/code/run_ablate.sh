#!/bin/bash
# Score variant lists with fast_mc_multi.py (avg8 + 5-shot MMLU, held-out BPB), one GPU job per list piece under the shared lock.
# usage: run_ablate.sh OUT.jsonl LIST.json [LIST.json ...]     (re-runs skip variants already in OUT.jsonl)
source /opt/pretrain_next/layer_redundancy/code/env.sh ablate "$@"
OUT=$1; shift
cd $R
for V in "$@"; do
  for try in 1 2 3 4 5 6; do
    left=$($PY -c "import json,sys,os; v=[x['name'] for x in json.load(open('$V'))]; d=set(json.loads(l)['name'] for l in open('$OUT')) if os.path.exists('$OUT') else set(); print(len([x for x in v if x not in d]))")
    [ "$left" = 0 ] && break
    echo "[$(date -u +%T)] $V: $left left (try $try)"
    lockrun $PY $W/code/fast_mc_multi.py --variants $V --out $OUT --max-seconds 1000 \
      --tasks hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq,mmlu --fewshot mmlu:5 > $W/logs/ablate_last.log 2>&1
    rc=$?
    grep -E "FASTMC_MULTI|Error|Traceback|FASTMC model" $W/logs/ablate_last.log
    [ $rc != 0 ] && { echo "RUN_ABLATE_FAIL rc=$rc $V"; tail -30 $W/logs/ablate_last.log; exit 1; }
  done
done
echo "RUN_ABLATE_DONE $OUT $(date -u +%T)"
