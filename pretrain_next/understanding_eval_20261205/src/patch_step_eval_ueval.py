"""Add UEval v1 to the per-1000-step flagship eval (/opt/flag_eval/run_step_eval.sh): one more side probe on the next worker that runs out
of units, on its still-held GPU, after the reference-answer BPB (2026-12-05). Writes the file atomically; backup made by the caller."""
import os, sys
p = sys.argv[1]; s = open(p).read()
assert "ueval_v1" not in s, "already patched"
anchor = '''    echo "$(date -u +%T) $STEP rc=$? $(grep REFBPB $D/results/ref_bpb_$STEP.log | tr '\\n' ' ' | cut -c1-900)" >> $D/results/ref_bpb.log; say "ref bpb done"; }
'''
assert s.count(anchor) == 1, s.count(anchor)
block = '''  # 12-05: UEval v1 (ueval_v1/, ~2.5 min):
  # 68 cells (9 families x L1-L4 x en/zh) + 68 blind controls, log-likelihood multiple choice; per-item log-likelihoods in
  # ueval_v1/results/items_stepSTEP.jsonl for calibrated scores (score_items.py). ueval_v1/results/ueval.log = one line per step.
  [ "$WANT" = all ] && [ -d $D/ueval_v1/lm_tasks ] && ! { [ "${RESUME:-0}" = 1 ] && [ -s $D/ueval_v1/results/ueval_step$S.json ]; } && mkdir $O/claim/_ueval 2>/dev/null && {
    rm -f $D/ueval_v1/results/items_step$S.jsonl
    UEVAL_LOG=$D/ueval_v1/results/items_step$S.jsonl FE_INCLUDE=$D/ueval_v1/lm_tasks FE_MAXBS=64 CUDA_VISIBLE_DEVICES=$g $PY $D/flag_eval.py $C $CFG \\
      $D/ueval_v1/results/ueval_step$S.json ueval,ueval_blind 0 auto > $D/ueval_v1/results/ueval_step$S.log 2>&1
    echo "$(date -u +%T) $STEP rc=$? $(python3 $D/ueval_v1/src/score_items.py $D/ueval_v1/data step$S=$D/ueval_v1/results/items_step$S.jsonl 2>&1 | sed -n 2,4p | tr -s ' ' | tr '\\n' ' ')" >> $D/ueval_v1/results/ueval.log; say "ueval done"; }
'''
s = s.replace(anchor, anchor + block)
open(p + ".tmp", "w").write(s); os.chmod(p + ".tmp", os.stat(p).st_mode); os.replace(p + ".tmp", p); print("patched", p)
