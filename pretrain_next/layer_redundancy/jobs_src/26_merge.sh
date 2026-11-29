source /opt/pretrain_next/layer_redundancy/code/env.sh job_merge
cd $W/code && ./run_ablate.sh $W/results/ablate_merge.jsonl $(ls $W/code/variants/merge_*.json)
$PY analyze_multi.py > $W/logs/analyze_multi.log 2>&1; tail -5 $W/logs/analyze_multi.log
