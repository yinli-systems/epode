#!/bin/bash
# K stage v2 (2026-11-25: continued training first, then SFT / RFT; target data: very high quality, deep MMLU-level
# knowledge, advanced math, code, language understanding). Same trainer and environment as k_fast.sh (the original authors'
# train_text13_experiment.py, runs/optimized24 settings, ~116k tok/s), native theta, seq 4096, init x24q with fresh optimizers,
# reels_kmix2 (k_mix2.py: strict-quality full local corpora, ~19% Chinese, ~6.5% other languages, 25% mid41 replay + code/math boosts), 6000 steps, LR 1e-4 peak,
# 200 warmup, linear decay to 0. Starts when the reels are built and the R15 / R18 data generation has finished.
# End: soup = 1/2 final + 1/2 x24q; final and soup are evaluated on this GPU (fast_mc + GSM8K 8-shot CoT + HumanEval, the
# harness used for x24q today) and the SFT start point is chosen: the candidate that is not below x24q on any of avg8 / MMLU /
# MMLU-Pro / GSM8K / HumanEval (small tolerances) with the higher sum, else x24q. Written to $L/kfast2_decision.txt.
source /opt/saga_loop/code/env.sh
B=/opt/b300-deepopt-20261120-0830; OUT=$L/runs/kfast2; E=$L/runs/kfast2_eval; STEPS=${STEPS:-6000}; mkdir -p $OUT $E
until grep -q K_REELS_Q_DONE $L/logs/k_reels_q.log 2>/dev/null; do sleep 60; done
while pgrep -f "r15_reason.py|r18_mathhard.py|r18_style.py|r17_code.py" >/dev/null; do sleep 30; done
[ -s $L/code/k_mix2.txt ] || python3 $L/code/k_mix2.py $STEPS > $L/logs/k_mix2.log 2>&1
grep -q MIX2_WRITTEN $L/logs/k_mix2.log || { logmd "KFAST2 mix failed: $(tail -2 $L/logs/k_mix2.log | tr '\n' ' ' | cut -c1-200)"; exit 1; }
MIX=$(cat $L/code/k_mix2.txt)
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do      # orphaned vLLM engines from the generators
  [ "$(ps -o ppid= -p $p | tr -d ' ')" = 1 ] && ps -o args= -p $p | grep -q EngineCore && kill $p; done; sleep 10
export PYTHONPATH=$B:$B/kern:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$B/.inductor PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1 KF_GUARD=5 KF_OPT17=2 KF_PROFILE_AT=0 KF_VAL_EVERY=250 KF_VAL_DOCS=150 KF_STEP_AUDIT=1
export KF_FP8_MOE=1 KF_FP8_PACK_TUNING_MAP=$B/results/fp8_pack_8_16_24_map.json KF_SPLIT_CE=1 KF_CE_TILE=2048 KF_CE_CHUNK=16384
export KF_QK_FUSED=1 KF_QK_ROUND_NORM=0 KF_QK_ROUND_GRAD=0 KF_ROUTE_TUNE=1 KF_SWIGLU_TUNE=1 KF_FAST_RESUME=1
export KF_MICRO_SCHEDULE=24,24,24,24,24,24,24,24,24,24,16 KF_FP8_BWD_RECOMPUTE=1 KF_FP8_BWD_RECOMPUTE24_REPORT=$B/results/fp8_bwd_recompute24.json
export KF_FP8_BWD_RECOMPUTE24_SHA256=eeba34af89c03b4467d0b559b2ec0f4abe2850afe1ca711199b3fe01cb4550b9
ulimit -n 524288; cd $B
logmd "KFAST2 start steps=$STEPS lr=1e-4 (emb 7.5e-5, flat 3e-5, router bias 1e-3) warmup 200, decay to 0, init x24q, reels_kmix2 / k_mix2.txt, native theta, seq 4096 -> $OUT"
for ATT in 0 1 2 3; do
  $PY_TRAIN $B/train_text13_experiment.py --cfg $B/kf7b65_cfg.json --init /opt/t18ev/final27/ckpt/x24q.f16.pt --reels $L/reels_kmix2 --mix "$MIX" \
    --out $OUT --steps $STEPS --micro 16 --accum 16 --lr 1e-4 --emb-lr 7.5e-5 --router-bias-lr 1e-3 --warmup 200 --decay-steps $((STEPS - 200)) \
    --flat-lr 3e-5 --save-every 1000 --seed 20261126 --resume >> $L/logs/kfast2.log 2>&1
  [ -s $OUT/$(printf 'step_%07d.pt' $STEPS) ] && break
  logmd "KFAST2 trainer stopped (attempt $ATT), resuming: $(grep -m1 -E 'Error|Traceback' $L/logs/kfast2.log | tail -1 | cut -c1-150)"; sleep 30
done
FIN=$OUT/$(printf 'step_%07d.pt' $STEPS); [ -s $FIN ] || { logmd "KFAST2_FAIL no final checkpoint"; echo x24q > $L/kfast2_decision.txt; exit 1; }
cd $ROOT
CUDA_VISIBLE_DEVICES= $PY_TRAIN - "$FIN" "$E" <<'PY'
import sys, torch
src, E = sys.argv[1:]
sd = torch.load(src, map_location='cpu', mmap=True, weights_only=False)['model']
x = torch.load('/opt/t18ev/final27/ckpt/x24q.f16.pt', map_location='cpu', mmap=True, weights_only=False)
cfg = x.get('cfg')
fin = {k: (v.to(torch.float16) if v.is_floating_point() and v.dim() >= 2 else v.clone()) for k, v in sd.items()}
torch.save(dict(model=fin, cfg=cfg, step='kfast2_final'), f'{E}/final.f16.pt')
soup = {k: ((0.5 * v.float() + 0.5 * x['model'][k].float()).to(fin[k].dtype) if v.is_floating_point() else v) for k, v in fin.items()}
torch.save(dict(model=soup, cfg=cfg, step='kfast2_soup_half_x24q'), f'{E}/soup.f16.pt')
print('CANDIDATES_WRITTEN', len(fin))
PY
# Decision : the full base eval (ev_base.sh: avg8 + its 8 tasks, MMLU,
# MMLU-Pro, GSM8K 8-shot CoT, Minerva MATH, HumanEval(+), MBPP(+), CMMLU, C-Eval) for x24q re-measured now on this GPU and for
# both candidates, plus the share of bare-"pass" HumanEval answers. A candidate qualifies only if nonreg.py finds no metric below
# x24q beyond noise; the qualifying one with the higher aggregate sum wins, else x24q.
EV() {
  bash $L/code/ev_base.sh $1 $2 0 > $L/logs/evbase_$1.log 2>&1
  python3 - $L/eval/base_$1 <<'PY2'
import json, sys, glob
O = sys.argv[1]; s = json.load(open(f'{O}/summary.json'))
f = (glob.glob(f'{O}/gen/**/humaneval.samples.jsonl', recursive=True) + [None])[0]
if f:
    def comp(x):
        v = x['resps']; v = json.loads(v) if isinstance(v, str) else v
        while isinstance(v, list): v = v[0]
        return str(v)
    r = [json.loads(l) for l in open(f)]; s['he_pass_only'] = sum(comp(x).strip() == 'pass' for x in r)
json.dump(s, open(f'{O}/summary.json', 'w'), indent=1)
PY2
}
EV x24q_ref /opt/t18ev/final27/ckpt/x24q.f16.pt
EV kfast2_final $E/final.f16.pt
EV kfast2_soup $E/soup.f16.pt
D=x24q; BEST=-1
for C in final soup; do
  N=kfast2_$C
  if python3 $L/code/nonreg.py base_$N base_x24q_ref > $L/logs/nonreg_$N.log 2>&1; then
    S=$(python3 -c "import json;s=json.load(open('$L/eval/base_$N/summary.json'));print(sum(v for k,v in s.items() if k in ('avg8','mmlu','mmlu_pro','gsm8k_cot','minerva_math','humaneval','humaneval_plus','mbpp','mbpp_plus','cmmlu','ceval-valid') and isinstance(v,(int,float))))")
    python3 -c "import sys; sys.exit(0 if $S > $BEST else 1)" && { BEST=$S; D=$C; }
  fi
  logmd "KFAST2_CANDIDATE $C $(tail -1 $L/logs/nonreg_$N.log | cut -c1-300)"
done
echo $D > $L/kfast2_decision.txt
logmd "KFAST2_DONE decision=$D x24q_ref=$(cut -c1-300 $L/eval/base_x24q_ref/summary.json | tr -d '\n ' | cut -c1-300)"
