#!/bin/bash
# Compile-mode speed test on pod N's free GPU before it joins: the 7B stable config from the weights of one of A's
# checkpoints (fresh optimizer, solo, no checkpoints), default inductor vs max-autotune-no-cudagraphs, STEPS steps each.
# Compare tok_s over steps 30..STEPS (compile and warm-up excluded). Results: runs17/ab_compile_n.txt
# usage: ab_compile_n.sh <ckpt> [steps]
R=/opt/keyframe-v12-20261106; cd $R; CK=$1; N=${2:-80}; OUT=runs17/ab_compile_n.txt
for MODE in default max-autotune-no-cudagraphs; do
  D=runs17/ab_$MODE; rm -rf $D; t0=$(date +%s)
  env $([ $MODE = default ] || echo KF_COMPILE_MODE=$MODE) KF_SOLO=1 KF_WORKER=0 KF_LR=3e-3 KF_MIX_ENV=$R/mix7b65.env KF_OUT=$D KF_STOP=$N \
      KF_NO_KEEPER=1 KF_NO_SAVE=1 KF_INIT=$CK KF_PROFILE_AT=0 bash launch_7b.sh stable > $D.log 2>&1
  python3 - "$D/log.jsonl" "$MODE" "$(( $(date +%s) - t0 ))" >> $OUT <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if '"loss"' in l]
tail = [r['tok_s'] for r in rows if r['step'] >= 30]
print(json.dumps(dict(mode=sys.argv[2], wall_s=int(sys.argv[3]), steps=rows[-1]['step'] if rows else 0,
      tok_s_mean=round(sum(tail) / max(1, len(tail))), tok_s_max=max(tail, default=0), loss_last=rows[-1]['loss'] if rows else None)))
PY
  tail -1 $OUT
done
echo AB_DONE
