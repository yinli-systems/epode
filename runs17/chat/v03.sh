#!/bin/bash
# Canto chat v0.3. v0.2-APO: 30.5%, 42% of replies loop.
#   1. teacher best-of-4 on 9,000 RLVR-IFeval prompts, verified with lm-eval's IFEval checker (rlvr_ifeval.check; control 99.76%)
#   2. SFT v0.3 from the base: mix v3 + rlvr (x2 epochs) - same recipe otherwise
#   3. APO round 1: on-policy pairs (if_pairs: 1,500 held-out RLVR + 1,000 own IF prompts, official / own checks, loops)
#      + greedy anti-loop pairs; APO-zero 2 epochs, beta 0.2, lr 2e-5
#   4. IFEval (+ fast MC) of SFT-v0.3 and APO-v0.3 after each stage; log lines "V03 ..." in /opt/chat17/logs/v03.log
C=/opt/chat17; R=/opt/keyframe-v12-20261106; RC=$R/runs17/chat; V=$C/vllm/bin/python; P=$C/venv/bin/python; G=$C/data/gen/v2; MX=$C/data/mix/v4_canto
L=$C/logs/v03.log; say() { echo "$(date -u +%T) V03 $*" | tee -a $L; }
ulimit -n 524288
export HF_HOME=/opt/hf17 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       VLLM_USE_FLASHINFER_MOE_FP16=0 VLLM_USE_FLASHINFER_MOE_FP8=0 CHAT17_WORKERS=48
TP=$R:$RC:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace
mkdir -p $MX; cd $RC
until ! pgrep -f "lm_eval --model vllm|fast_mc.py|train_dpo.py" > /dev/null; do sleep 15; done
# ---- 1. teacher on RLVR-IFeval ----
cd $C; nohup setsid vllm/bin/vllm serve models/Qwen3-30B-A3B-Instruct-2507-FP8 --served-model-name teacher --port 8100 \
  --gpu-memory-utilization 0.62 --max-model-len 16384 --max-num-seqs 1024 --max-num-batched-tokens 16384 --enable-prefix-caching > logs/teacher_srv4.log 2>&1 < /dev/null &
for i in $(seq 90); do curl -sf 127.0.0.1:8100/health > /dev/null && break; sleep 5; done
nohup setsid $V $RC/rm_server.py serve --port 8300 > logs/rm_srv4.log 2>&1 < /dev/null &
for i in $(seq 60); do curl -sf 127.0.0.1:8300/health > /dev/null && break; sleep 5; done
curl -sf 127.0.0.1:8100/health > /dev/null && curl -sf 127.0.0.1:8300/health > /dev/null || { say "servers down"; exit 1; }
say "teacher + reward up; generating 9,000 RLVR-IFeval items"
cd $RC
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 $V gen_v2.py if --inp $G/rlvr_in.jsonl --out $G/rlvr.jsonl --conc 640 --every 300 > $C/logs/gen_rlvr.log 2>&1
say "rlvr: $(tail -1 $C/logs/gen_rlvr.log)"
cp $G/rlvr.jsonl /workspace/chat_v2_persist/rlvr.jsonl
python3 - <<'PY' | tee -a $L                                    # teacher pass rate per IFEval instruction type (mapping sanity)
import json, collections
ok = collections.Counter(); n = collections.Counter()
for l in open('/opt/chat17/data/gen/v2/rlvr.jsonl'):
    r = json.loads(l); t = r['turns'][0]; iid = t['cons'][0][1]['id']; n[iid] += 1; ok[iid] += t.get('chosen') is not None
print('V03 teacher pass by type:', {k.split(':')[1]: f'{ok[k]}/{n[k]}' for k in sorted(n)})
PY
pkill -f "vllm serve $C/models/Qwen3-30B"; sleep 10; for p in $(pgrep -f "VLLM::EngineCore"); do kill $p; done; sleep 15
# ---- 2. SFT v0.3 ----
HF_HUB_OFFLINE=1 $V v2_to_msgs.py $G/rlvr.jsonl $MX/rlvr.msgs.jsonl --drop-pct 10 | tee -a $L
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 $V decon_chat.py check $MX/rlvr.msgs.jsonl $MX/rlvr.clean.jsonl | tee -a $L
V2=$C/data/mix/v2_canto; V3=$C/data/mix/v3_canto
SPEC="$V2/rw_full.clean.jsonl=2,$V2/if_full.clean.jsonl=2,$V2/hon.clean.jsonl=2,$V2/mathcode.clean.jsonl=1,$V3/if3_new.clean.jsonl=2,$V3/if3_long.clean.jsonl=2,$MX/rlvr.clean.jsonl=2"
$V pack_sft.py --kind canto3b --spec "$SPEC" --out $MX/pack --replay $C/data/replay/canto3b_code.u32 --replay-share 0.15 --seq 4096 | grep -E "PACKED|SRC" | tee -a $L
ROWS=$(python3 -c "import json; print(json.load(open('$MX/pack/meta.json'))['rows'])"); STEPS=$(( (ROWS + 63) / 64 ))
say "SFT v0.3: $ROWS rows -> $STEPS steps"
HF_HUB_OFFLINE=1 PYTHONPATH=$TP KF_ATTN=flex $P train_chat.py --kind canto3b --init $C/weights/canto3b_soup_1000_2000.pt --data $MX/pack --out $C/runs/canto_v4sft \
  --steps $STEPS --micro 2 --accum 32 --lr 1e-4 --warmup 30 --save-every $STEPS --val-every $(( STEPS / 4 )) > $C/logs/sft_canto_v4.log 2>&1
SFT=$(ls -t $C/runs/canto_v4sft/step_*.pt | head -1); say "SFT v0.3 done -> $SFT"; cp $SFT /workspace/chat_v2_persist/canto_v03_sft.pt
rm -rf $C/hfx/canto_v03_sft; PYTHONPATH=$TP $P export_small.py canto3b $SFT $C/hfx/canto_v03_sft > $C/logs/export_v03_sft.log 2>&1
ifev() { n=$1; X=$2
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONPATH=$C/vplug $V -m lm_eval --model vllm \
    --model_args "pretrained=$X,dtype=bfloat16,gpu_memory_utilization=0.3,seed=1234,max_model_len=4096,attention_backend=TRITON_ATTN" \
    --tasks ifeval --apply_chat_template --batch_size auto --seed 1234 --log_samples --output_path $C/eval/${n}_ifeval > $C/logs/ifeval_$n.log 2>&1
  say "IFEval $n: $(grep -E '(prompt_level|inst_level)_(strict|loose)_acc' $C/logs/ifeval_$n.log | grep -v stderr | tr -s ' ' | cut -c1-80 | tr '\n' ' ')"; }
ifev canto_v03_sft $C/hfx/canto_v03_sft
# ---- 3. APO round 1 ----
HF_HUB_OFFLINE=1 $V - <<'PY'                                 # held-out RLVR prompts (not in the 9,000) + own IF prompts
import json, random, sys
sys.path.insert(0, '.'); import rlvr_ifeval, pyarrow.parquet as pq
used = {json.loads(l)['turns'][0]['user'] for l in open('/opt/chat17/data/gen/v2/rlvr_in.jsonl')}
rows = pq.read_table(rlvr_ifeval.PQ).to_pylist(); random.Random(99).shuffle(rows); out = []
for i, r in enumerate(rows):
    u = r['messages'][0]['content']
    if u in used: continue
    sid, kw = rlvr_ifeval.to_spec(json.loads(r['ground_truth']), r.get('constraint'))
    if sid: out.append({'id': f'rlvrho-{i:05d}', 'src': 'rlvr_ho', 'lang': 'en', 'turns': [{'user': u, 'cons': [['ifeval', {'id': sid, 'kw': kw, 'prompt': u}]]}]})
open('/opt/chat17/data/mix/v4_canto/pairs_in_rlvr.jsonl', 'w').writelines(json.dumps(x) + '\n' for x in out[:1500])
print('HELDOUT_RLVR', len(out[:1500]))
PY
python3 if_data.py build $C/data/gen/v2_pool_if_f.jsonl $MX/pairs_in_own.jsonl 1000 --seed 71 --multi 0 | tee -a $L
cat $MX/pairs_in_rlvr.jsonl $MX/pairs_in_own.jsonl > $MX/pairs_in.jsonl
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONPATH=$C/vplug:$RC $V if_pairs.py sample $C/hfx/canto_v03_sft $MX/pairs_in.jsonl $MX/pairs_samples.jsonl --n 4 --util 0.4 > $C/logs/if_pairs_v03.log 2>&1
HF_HUB_OFFLINE=1 $V if_pairs.py pair $MX/pairs_samples.jsonl $MX/pairs_onpolicy.jsonl | tee -a $L
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONPATH=$C/vplug $V greedy_loop_pairs.py $C/hfx/canto_v03_sft $MX/pairs_greedy.jsonl $MX/rlvr.clean.jsonl $C/data/mix/v3_canto/if3_long.clean.jsonl $C/data/mix/v2_canto/if_full.clean.jsonl --max 4000 > $C/logs/greedy_v03.log 2>&1
say "$(grep GREEDY_LOOP_PAIRS $C/logs/greedy_v03.log)"
cat $MX/pairs_onpolicy.jsonl $MX/pairs_greedy.jsonl > $MX/pairs.jsonl; say "APO pairs: $(wc -l < $MX/pairs.jsonl)"
pkill -f "rm_server.py serve"; sleep 10
HF_HUB_OFFLINE=1 PYTHONPATH=$TP KF_ATTN=flex $P train_dpo.py --kind canto3b --init $SFT --pairs $MX/pairs.jsonl --out $C/runs/canto_v4apo \
  --loss apo_zero --beta 0.2 --sft-w 0.2 --lr 2e-5 --epochs 2 --micro 2 > $C/logs/apo_canto_v4.log 2>&1
APO=$(ls -t $C/runs/canto_v4apo/step_*.pt | head -1); say "APO v0.3 done: $(grep -E '"step"' $C/logs/apo_canto_v4.log | tail -1 | cut -c1-200) -> $APO"
cp $APO /workspace/chat_v2_persist/canto_v03_apo.pt
rm -rf $C/hfx/canto_v03_apo; PYTHONPATH=$TP $P export_small.py canto3b $APO $C/hfx/canto_v03_apo > $C/logs/export_v03_apo.log 2>&1
ifev canto_v03_apo $C/hfx/canto_v03_apo
( cd $R; HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONPATH=$TP $P $R/fast_mc.py --kind canto3b --ckpt $APO --out $C/eval/fastmc_v03_apo.json --budget 12288 \
    --tasks hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq,mmlu,leaderboard_mmlu_pro > $C/logs/fastmc_v03_apo.log 2>&1
  say "fast MC v03_apo: $(grep FASTMC_DONE $C/logs/fastmc_v03_apo.log | cut -c1-200)" )
say V03_DONE
