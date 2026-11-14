# one locked GPU job for the weakness analysis: free generation (gen.py) + per-topic BPB vs OLMoE (bpb29.py run)
R=/opt/keyframe-v12-20261106; cd $R
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PY=/opt/omni-tide-20261102/.venv/bin/python; W=/opt/t18/weak
# wait while a 1000-step checkpoint eval is pending (md5 present, DONE missing)
pend(){ for f in /workspace/kf_eval28/avg8q/avg_*.f16.pt.md5; do s=${f##*avg_}; s=${s%%.f16*}; [ -e /opt/t18/avg8q/res_avg_$s/DONE ] || return 0; done; return 1; }
while pend; do sleep 60; done
( flock 9; pend && { echo PENDING_AFTER_LOCK; exit 3; }; echo "lock $(date -u)"
  timeout 330 $PY $W/gen.py > $W/gen.log 2>&1; echo rc=$? >> $W/gen.log
  HF_HUB_OFFLINE=1 timeout 270 $PY $W/bpb29.py run > $W/bpb29.log 2>&1; echo rc=$? >> $W/bpb29.log
  echo "unlock $(date -u)" ) 9> /opt/t18/gpu.lock >> $W/gpujob29.log 2>&1
