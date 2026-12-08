#!/bin/bash
# . v2 16:08Z: a chunk also needs the content-quality gate (fix_blockers/qa/<c>.pass or .waiver). Every 2 min: chunks that are verified and fully from audited sources but not yet in the running
# mix -> at the next checkpoint written after they were found, stop the run by exact PID and resume it with a new snapshot/mix (cont_prep + cont_resume).
D=/opt/pretrain_next/dense1b_20261202; OUT=$D/runs/main1b_cont; L=$D/autoadd.log; CUR=$D/current_tag
[ -f $CUR ] || echo cont1 > $CUR
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }
T0=0
while [ ! -f $D/edu_autoadd.stop ]; do
  tag=$(cat $CUR)
  RAW=$(cd /opt/fd1t && /opt/fd1t/venv/bin/python code/fix_blockers/make_mix_1t.py reels_s1 --launch-fallback --days-ahead 5 2>/dev/null)
  new=$(python3 - "$D/mix_$tag.txt" "$RAW" <<'PY'
import sys, os, json
ok_src = set(open('/opt/pretrain_next/dense1b_20261202/audited_sources.txt').read().split())
cur = {x.split('=')[0] for x in open(sys.argv[1]).read().strip().split(',')}
new = []
for x in sys.argv[2].split(','):          # same selection as cont_prep.sh: make_mix chunks (respects excluded domains), verified, audited sources
    if '=' not in x: continue
    c, w = x.split('=')
    if float(w) <= 0 or c in cur or not os.path.exists(f'/opt/fd1t/fix_blockers/verified/{c}.ok'): continue
    if not (os.path.exists(f'/opt/fd1t/fix_blockers/qa/{c}.pass') or os.path.exists(f'/opt/fd1t/fix_blockers/qa/{c}.waiver')): continue   # content-quality gate (2026-12-02)
    if set(json.load(open(f'/opt/fd1t/reels_s1/{c}/CHUNK.json'))['tokens_by_source']) <= ok_src: new.append(c)
print(' '.join(sorted(new)))
PY
)
  if [ -n "$new" ]; then
    [ $T0 = 0 ] && { T0=$(date +%s); say "new audited chunks found: $new (restart at next checkpoint)"; }
    ck=$(ls -t $OUT/step_*.pt 2>/dev/null | head -1)
    if [ -n "$ck" ] && [ $(stat -c %Y $ck) -gt $T0 ] && [ $(( $(date +%s) - $(stat -c %Y $ck) )) -gt 30 ]; then
      n=$(( $(echo $tag | tr -dc 0-9) + 1 )); nt=cont$n
      say "checkpoint $ck after detection -> preparing $nt"; bash $D/cont_prep.sh $nt >> $L 2>&1
      P=$(pgrep -f "torchrun --standalone --nproc_per_node=2 $D/train_dense1b.py --out $OUT" | head -1)
      say "stopping torchrun PID $P"; echo "$(date -u +%FT%TZ) autoadd: torchrun PID $P stopped to add chunks [$new] -> $nt" >> $D/KILL_LOG.txt
      [ -n "$P" ] && kill -TERM $P
      for i in $(seq 1 60); do pgrep -f "$D/train_dense1b.py" > /dev/null || break; sleep 5; done
      sleep 5; setsid nohup bash $D/cont_resume.sh $nt > $D/cont_resume_$nt.out 2>&1 < /dev/null &
      echo $nt > $CUR; T0=0; say "resumed with $nt (mix_$nt.txt)"
    fi
  fi
  sleep 120
done
