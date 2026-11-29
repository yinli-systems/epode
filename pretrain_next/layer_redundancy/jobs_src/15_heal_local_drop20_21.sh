# drop 20,21 healed with only the blocks around the cut trained (new indices 18, 19, 20 = original 18, 19, 22); rest frozen
source /opt/pretrain_next/layer_redundancy/code/env.sh job_heal_local
cd $W/code
VAL=40 TRAIN_ONLY='blocks\.(18|19|20)\.' lockrun ./heal.sh heal_drop20_21_local $W/ckpt/student_drop20_21.pt 2e-4 240 > $W/logs/heal_drop20_21_local.log 2>&1
grep -E '"event": "(val|saved_final|done)"' $W/logs/heal_drop20_21_local.log | cut -c1-160 | tail -3
./eval_ckpt.sh heal_drop20_21_local $W/ckpt/heal_drop20_21_local_final.pt
./eval_gen.sh heal_drop20_21_local $W/ckpt/heal_drop20_21_local_final.pt; grep FULLEVAL_DONE $W/logs/gen_heal_drop20_21_local.log | cut -c1-160
