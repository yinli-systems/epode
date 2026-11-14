#!/bin/bash
# usage: lockrun.sh <log> <job script>   runs the job under /opt/t18/gpu.lock after our pending checkpoint evals (priority)
LOG=$1; shift
say() { echo "$(date -u +%T) LOCKRUN $*"; }
pending() { # only the next two published steps after the newest scored one (missing-name lookups on /workspace are slow)
  last=$(ls -d /opt/t18/avg8q/res_avg_*/DONE 2>/dev/null | sed "s#.*res_avg_\([0-9]*\)/DONE#\1#" | sort -n | tail -1); last=${last:-27000}
  for s in $((last + 1000)) $((last + 2000)); do for n in avg_$s w1_$s; do [ -e /workspace/kf_eval28/avg8q/$n.f16.pt.md5 ] && [ ! -e /opt/t18/avg8q/res_$n/DONE ] && return 0; done; done; return 1; }
while true; do
  while pending; do sleep 60; done
  exec 9> /opt/t18/gpu.lock; flock 9
  if pending || pgrep -f 'fulleval7b.py --ckpt /opt/t18/xw23/avg|fulleval7b.py --ckpt /opt/t18/ctl' > /dev/null; then flock -u 9; exec 9>&-; sleep 60; continue; fi
  say "lock taken: $*"; bash "$@" > $LOG 2>&1; say "job rc=$?"
  flock -u 9; exec 9>&-; break
done
say END
