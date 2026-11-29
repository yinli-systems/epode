source /opt/pretrain_next/layer_redundancy/code/env.sh job_multi
cd $W/code
$PY make_variants_multi.py > $W/logs/make_multi.log 2>&1 || { tail $W/logs/make_multi.log; exit 1; }
tail -1 $W/logs/make_multi.log | cut -c1-400
./run_ablate.sh $W/results/ablate_multi.jsonl $(ls $W/code/variants/multi_*.json)
