#!/bin/bash
# avg_resume.sh TAG (EVAL pod; 2026-12-03 16:30Z). Waits for the tagged averaged-checkpoint eval to finish, then re-runs only the units
# that have no result (lost to the GPU-1 clash at 16:22Z) with RESUME=1 and re-summarizes, so SUMMARY_extra.tsv gets a complete row.
D=/opt/flag_eval; TAG=$1; L=$D/ckpt_avg/$TAG.log
until grep -q AVG_EVAL_DONE $L; do sleep 20; done
miss=$(cut -f1 $D/results/step_$TAG/units.tsv | while read n; do [ -s $D/results/step_$TAG/units/$n.json ] || echo $n; done | tr '\n' ' ')
echo "$(date -u +%T) resume: missing units: ${miss:-none}" >> $L
[ -z "$miss" ] && { echo "$(date -u +%T) AVG_RESUME_DONE (nothing missing)" >> $L; exit 0; }
RESUME=1 CKPT=$D/ckpt_avg/$TAG.pt bash $D/run_step_eval.sh $TAG >> $L 2>&1
echo "$(date -u +%T) AVG_RESUME_DONE $(tail -1 $D/results/SUMMARY_extra.tsv)" >> $L
