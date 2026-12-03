#!/bin/bash
# fastll_fullcheck.sh (EVAL pod; 2026-12-03 11:50Z): full-size check of FastHFLM before switching the evals to it. MMLU cloze 5-shot
# on step 2000 (all 14,042 questions, same 4 shard files as the stock run) with FE_FASTLL=1, written to results/step_0002000/fastll_check/,
# then compare the doc-weighted acc_norm per subject and overall with the stock units (27.95) and report the wall time per shard.
D=/opt/flag_eval; S=$D/results/step_0002000; O=$S/fastll_check; mkdir -p $O; L=$O/check.log
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton HF_DATASETS_TRUST_REMOTE_CODE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0 FE_FASTLL=1 FE_MAXBS=64
claim(){ while true; do for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v S=" 0 1 2 4 " '$2 < 1024 && index(S, " " $1 " ") {print $1}'); do mkdir $D/gpu_lock/$g 2>/dev/null && { echo $g; return; }; done; sleep 15; done; }
for k in 0 1 2 3; do
  ( g=$(claim); t0=$(date +%s); export FE_SAMPLES=$S/shards/mmlu_cloze5_s${k}of4.json
    CUDA_VISIBLE_DEVICES=$g /opt/omni-tide-20261102/.venv/bin/python $D/flag_eval.py $D/ckpt/step_0002000.pt $D/full_C.json $O/s${k}.json mmlu_continuation 5 auto > $O/s${k}.log 2>&1
    echo "$(date -u +%T) shard $k GPU $g rc=$? $(( $(date +%s) - t0 )) s" >> $L; rmdir $D/gpu_lock/$g ) &
  sleep 5
done
wait
python3 - "$S" "$O" >> $L <<'PY'
import glob, json, sys
S, O = sys.argv[1:3]
def load(paths):
    a = {}
    for p in paths:
        d = json.load(open(p)); ns = d.get("n_samples") or {}
        for t, r in d["results"].items():
            if t.endswith("_continuation") and "acc_norm,none" in r:
                n = (ns.get(t) or {}).get("effective", 1); x = a.setdefault(t, [0.0, 0]); x[0] += r["acc_norm,none"] * n; x[1] += n
    return a
A, B = load(glob.glob(f"{S}/units/mmlu_cloze5_*.json")), load(glob.glob(f"{O}/s*.json"))
tot = lambda X: 100 * sum(v[0] for v in X.values()) / sum(v[1] for v in X.values())
d = sorted(((100 * (B[t][0] / B[t][1] - A[t][0] / A[t][1]), t) for t in A if t in B), key=lambda x: -abs(x[0]))
print("FULLCHECK stock", round(tot(A), 2), "fast", round(tot(B), 2), "subjects", len(A), len(B), "largest per-subject diffs", [(t, round(x, 2)) for x, t in d[:5]])
PY
echo FULLCHECK_DONE >> $L
