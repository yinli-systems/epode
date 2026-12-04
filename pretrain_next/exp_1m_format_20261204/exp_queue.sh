#!/bin/bash
# exp_queue.sh. Runs the arms one after another on the B300:
#   0 repro  : 4M, steps 7001..7020, no save -> loss at 7010 / 7020 must match the flagship log within 3e-3 (else STOP: conversion or
#              data replay is wrong and nothing after it is trustworthy)
#   1 armA   : 4M control, 7001..7150, saved
#   2 armB   : 1M (accum 16), same rows in the same order, 7001..7600 (= the same 150 x 4M tokens), saved
#   3 armC   : 4M + format data (1 row in 20 replaced, exp_entry.py), 7001..7150, saved; waits for /opt/exp/fmt/v1/rows.u16
# Log /opt/exp/queue.log. Evals are run separately on the saved checkpoints.
set -u; E=/opt/exp; L=$E/queue.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
until grep -q SETUP_DONE $E/setup.log 2>/dev/null && [ -s $E/single_step7000/step_0007000.pt ]; do sleep 20; done
say "setup done: $(grep -E 'convert rc|STACK_OK' $E/setup.log | tr '\n' ' ' | cut -c1-300)"
grep -q "convert rc=0" $E/setup.log || { say "QUEUE_ABORT conversion failed"; exit 1; }
if [ "${SKIP_REPRO:-0}" != 1 ]; then
bash $E/run_exp_arm.sh repro 7020 64 0; say "repro: $(tail -1 $E/runs/repro.log)"
ok=$(/opt/te-venv/bin/python - <<'PY'
import json, re
ref = {json.loads(l)["step"]: json.loads(l)["loss"] for l in open("/opt/exp/flagship_log_7001_7200.jsonl")}
got = {}
for l in open("/opt/exp/runs/repro.log"):
    m = re.search(r'"step": (\d+), "loss": ([0-9.]+)', l)
    if m: got[int(m.group(1))] = float(m.group(2))
d = {s: round(got[s] - ref[s], 5) for s in (7010, 7020) if s in got and s in ref}
print("OK" if len(d) == 2 and all(abs(v) <= 3e-3 for v in d.values()) else "BAD", json.dumps(d))
PY
)
say "repro check: $ok"
case "$ok" in OK*) ;; *) say "QUEUE_ABORT repro mismatch"; exit 1;; esac
else say "repro skipped (checked by hand: ${REPRO_NOTE:-})"; fi
bash $E/run_exp_arm.sh armA 7150 64 1; say "armA: $(tail -1 $E/runs/armA.log)"
bash $E/run_exp_arm.sh armB 7600 16 1; say "armB: $(tail -1 $E/runs/armB.log)"
FMT=${FMT:-$E/fmt/v2/rows.u16}   # 12-04 21:10: v2 = stricter evidence + paired MC/open renderings
until [ -s $FMT ] && grep -q FORMAT_DATA $E/fmt/build_v2.log 2>/dev/null; do sleep 30; done
say "format rows $FMT $(stat -c %s $FMT) bytes"
bash $E/run_exp_arm.sh armC 7150 64 1 $FMT; say "armC: $(tail -1 $E/runs/armC.log)"
say QUEUE_DONE
