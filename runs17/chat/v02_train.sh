#!/bin/bash
# Canto chat v0.2 training + eval (2026-11-22), after v02_data.sh:
#   1. mix v3 = mix v2 files + if3_new + if3_long (same final gate + decontamination), replay = prose + 20% raw code (code_replay.py)
#   2. SFT from the base (same recipe as v0.1: lr 1e-4, warmup 30, linear decay)
#   3. on-policy pairs from SFT-v0.2 on 3,000 held-out IF prompts (if_pairs.py: constraint checks + loop / truncation detection)
#   4. APO-zero (train_dpo.py --loss apo_zero, beta 0.1, chosen-NLL 0.2, lr 1e-5, 1 epoch)
#   5. eval of SFT-v0.2 and APO-v0.2: IFEval (chat template), fast MC (avg8 / MMLU / MMLU-Pro), gen (GSM8K / HE / HE+ / MBPP / MBPP+ / BBH / MATH)
C=/opt/chat17; R=/opt/keyframe-v12-20261106; RC=$R/runs17/chat; V=$C/vllm/bin/python; P=$C/venv/bin/python; G=$C/data/gen/v2; MX=$C/data/mix/v3_canto
L=$C/logs/v02.log; say() { echo "$(date -u +%T) V02 $*" | tee -a $L; }
ulimit -n 524288
export HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       VLLM_USE_FLASHINFER_MOE_FP16=0 VLLM_USE_FLASHINFER_MOE_FP8=0 CHAT17_WORKERS=48
TP=$R:$RC:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace
until grep -q V02_DATA_DONE $L; do sleep 30; done
pkill -f "vllm serve $C/models/Qwen3-30B"; sleep 10
for p in $(pgrep -f "VLLM::EngineCore"); do kill $p; done; sleep 15             # the engine child outlives the API server
say "teacher stopped (reward server kept for pairing): $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
# ---- 1. mix v3 ----
mkdir -p $MX; cd $RC
for f in if3_new if3_long; do python3 v2_to_msgs.py $G/$f.jsonl $MX/$f.msgs.jsonl --drop-pct 10 | tee -a $L; $V decon_chat.py check $MX/$f.msgs.jsonl $MX/$f.clean.jsonl | tee -a $L; done
V2=$C/data/mix/v2_canto
SPEC="$V2/rw_full.clean.jsonl=2,$V2/if_full.clean.jsonl=2,$V2/hon.clean.jsonl=2,$V2/mathcode.clean.jsonl=1,$MX/if3_new.clean.jsonl=2,$MX/if3_long.clean.jsonl=2"
$V pack_sft.py --kind canto3b --spec "$SPEC" --out $MX/pack --replay $C/data/replay/canto3b_code.u32 --replay-share 0.15 --seq 4096 | grep -E "PACKED|SRC" | tee -a $L
# ---- 2. SFT v0.2 ----
ROWS=$(python3 -c "import json; print(json.load(open('$MX/pack/meta.json'))['rows'])"); STEPS=$(( (ROWS + 63) / 64 ))
say "SFT v0.2: $ROWS rows -> $STEPS steps"
PYTHONPATH=$TP KF_ATTN=flex $P train_chat.py --kind canto3b --init $C/weights/canto3b_soup_1000_2000.pt --data $MX/pack --out $C/runs/canto_v3sft \
  --steps $STEPS --micro 2 --accum 32 --lr 1e-4 --warmup 30 --save-every $STEPS --val-every $(( STEPS / 6 )) > $C/logs/sft_canto_v3.log 2>&1
SFT=$(ls -t $C/runs/canto_v3sft/step_*.pt | head -1); say "SFT v0.2 done: $(grep val_loss $C/logs/sft_canto_v3.log | tail -1 | cut -c1-120) -> $SFT"
cp $SFT /workspace/chat_v2_persist/canto_v02_sft.pt
rm -rf $C/hfx/canto_v02_sft; PYTHONPATH=$TP $P export_small.py canto3b $SFT $C/hfx/canto_v02_sft > $C/logs/export_v02_sft.log 2>&1
# ---- 3. on-policy pairs ----
python3 if_data.py build $C/data/gen/v2_pool_if_f.jsonl $MX/pairs_in_a.jsonl 2000 --seed 61 --multi 0 | tee -a $L
python3 if_data.py build $C/data/gen/v2_pool_if_f.jsonl $MX/pairs_in_b.jsonl 1000 --seed 62 --multi 0 --mode new | tee -a $L
cat $MX/pairs_in_a.jsonl $MX/pairs_in_b.jsonl > $MX/pairs_in.jsonl
PYTHONPATH=$C/vplug:$RC $V if_pairs.py sample $C/hfx/canto_v02_sft $MX/pairs_in.jsonl $MX/pairs_samples.jsonl --n 4 --util 0.45 > $C/logs/if_pairs_sample.log 2>&1
$V if_pairs.py pair $MX/pairs_samples.jsonl $MX/pairs.jsonl | tee -a $L
# ---- 4. APO-zero ----
PYTHONPATH=$TP KF_ATTN=flex $P train_dpo.py --kind canto3b --init $SFT --pairs $MX/pairs.jsonl --out $C/runs/canto_v3apo --loss apo_zero \
  --beta 0.1 --sft-w 0.2 --lr 1e-5 --epochs 1 --micro 4 > $C/logs/apo_canto_v3.log 2>&1
APO=$(ls -t $C/runs/canto_v3apo/step_*.pt 2>/dev/null | head -1); say "APO done: $(grep -E '"step"' $C/logs/apo_canto_v3.log | tail -1 | cut -c1-200) -> $APO"
[ -n "$APO" ] && { cp $APO /workspace/chat_v2_persist/canto_v02_apo.pt; rm -rf $C/hfx/canto_v02_apo; PYTHONPATH=$TP $P export_small.py canto3b $APO $C/hfx/canto_v02_apo > $C/logs/export_v02_apo.log 2>&1; }
pkill -f "rm_server.py serve"; sleep 10
# ---- 5. eval both ----
for n in v02_sft v02_apo; do
  X=$C/hfx/canto_$n; [ -d $X ] || continue; CK=$([ $n = v02_sft ] && echo $SFT || echo $APO)
  ( cd $R; PYTHONPATH=$TP $P $R/fast_mc.py --kind canto3b --ckpt $CK --out $C/eval/fastmc_$n.json --budget 12288 \
      --tasks hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq,mmlu,leaderboard_mmlu_pro > $C/logs/fastmc_$n.log 2>&1
    echo "$(date -u +%T) CANTO2 fast MC $n: $(grep FASTMC_DONE $C/logs/fastmc_$n.log | cut -c1-200)" >> $C/logs/stage_canto_v2.log ) &
  bash /opt/chat17/gen_fix.sh canto_$n $X 1
  wait
done
say V02_DONE
