# GSM8K 8-shot CoT + HumanEval of untrained variants (is the GSM8K / HE loss of the healed models from the cut or from training?)
source /opt/pretrain_next/layer_redundancy/code/env.sh job_gen_variants
cd $W/code
for f in drop_20_21 drop_20 zattn_20_21_22 drop_4 zshared_20; do
  ./eval_gen.sh var_$f $W/code/variants/gen/$f.variant.json; echo $f; grep FULLEVAL_DONE $W/logs/gen_var_$f.log | cut -c1-150
done
