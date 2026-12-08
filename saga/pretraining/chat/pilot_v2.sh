#!/bin/bash
# Chat data v2 pilot on the eval pod (2026-11-22): waits for the Saga checkpoint evals (FULL22_DONE), then
#   1. reward-model positive control (rm_server.py control: good replies must outscore wrong / boilerplate ones, 6/6)
#   2. teacher vLLM server (Qwen3-30B-A3B-Instruct-2507-FP8, 60% of the GPU) + reward-model server
#   3. pilot: 200 v1 chat conversations rewritten + 300 instruction-following items, 4 candidates each, chosen online
#   4. summary (pass rates, lengths, penalties) -> /opt/chat17/logs/pilot_v2.log; servers stay up for the full run
C=/opt/chat17; R=/opt/keyframe-v12-20261106/runs17/chat; V=$C/vllm/bin; D=$C/data/gen/v2; mkdir -p $D
L=$C/logs/pilot_v2.log; say() { echo "$(date -u +%T) PILOT $*" | tee -a $L; }
export HF_HOME=/opt/hf17 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
until grep -q FULL22_DONE /opt/ev41/run.log; do sleep 30; done
until ! pgrep -f "fulleval7b.py|fast_mc.py" > /dev/null; do sleep 15; done
say "GPU free: starting"
$V/python $R/rm_server.py control > $C/logs/rm_control.log 2>&1; say "$(grep RM_CONTROL $C/logs/rm_control.log)"
grep -q "RM_CONTROL 6/6 (selection score)" $C/logs/rm_control.log || { say "RM control failed: stop"; exit 1; }
nohup setsid $V/vllm serve $C/models/Qwen3-30B-A3B-Instruct-2507-FP8 --served-model-name teacher --port 8100 \
  --gpu-memory-utilization 0.62 --max-model-len 16384 --max-num-seqs 256 --enable-prefix-caching > $C/logs/teacher_srv.log 2>&1 < /dev/null &
for i in $(seq 120); do curl -sf 127.0.0.1:8100/health > /dev/null && break; sleep 10; done
curl -sf 127.0.0.1:8100/health > /dev/null || { say "teacher server down"; tail -20 $C/logs/teacher_srv.log >> $L; exit 1; }
nohup setsid $V/python $R/rm_server.py serve --port 8300 > $C/logs/rm_srv.log 2>&1 < /dev/null &
for i in $(seq 60); do curl -sf 127.0.0.1:8300/health > /dev/null && break; sleep 5; done
curl -sf 127.0.0.1:8300/health > /dev/null || { say "rm server down"; exit 1; }
say "servers up"
$V/python $R/if_data.py build $C/data/gen/v2_pool_if.jsonl $D/if_pilot_in.jsonl 300 --seed 11 > /dev/null
python3 - <<'PY'                                   # rewrite pilot input: chat pools only (maths / code keep v1 + verification)
import json, random
CH = ("wildchat", "oasst2", "magpie_qwen2_zh", "persona_en", "persona_zh", "esconv", "cpsycound", "persona_rw_en", "persona_rw_zh",
      "coig_cqia_zhihu", "coig_cqia_douban", "coig_cqia_xhs", "coig_cqia_wikihow", "coig_cqia_wiki", "coig_cqia_finance", "identity")
rows = [json.loads(l) for l in open('/opt/chat17/data/gen/v1/raw.jsonl')]
rows = [r for r in rows if r['src'] in CH and not r.get('drop') and any(m['role'] == 'assistant' for m in r.get('messages', []))]
open('/opt/chat17/data/gen/v2/rw_all_in.jsonl', 'w').writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
print('RW_INPUT', len(rows))
PY
$V/python $R/gen_v2.py rewrite --inp $D/rw_all_in.jsonl --out $D/rw_pilot.jsonl --limit 200 --conc 128 --every 60 >> $C/logs/gen_rw_pilot.log 2>&1
$V/python $R/gen_v2.py if --inp $D/if_pilot_in.jsonl --out $D/if_pilot.jsonl --conc 128 --every 60 >> $C/logs/gen_if_pilot.log 2>&1
python3 - <<'PY' >> /opt/chat17/logs/pilot_v2.log
import json, statistics, collections
for name in ('rw_pilot', 'if_pilot'):
    rows = [json.loads(l) for l in open(f'/opt/chat17/data/gen/v2/{name}.jsonl')]
    ch, why, L, okturn, allturn = [], collections.Counter(), [], 0, 0
    for r in rows:
        for t in r['turns']:
            allturn += 1
            if t.get('chosen') is None: continue
            okturn += 1; c = t['cands'][t['chosen']]; ch.append(c); why.update(c['why'])
            L.append(len(c['text']))
    pens = [sum(1 for c in t['cands'] if c.get('pen', 0) > 0) for r in rows for t in r['turns']]
    print(f"PILOT {name}: rows {len(rows)}, turns {allturn}, chosen {okturn} ({100 * okturn / max(1, allturn):.1f}%), "
          f"chars median {statistics.median(L) if L else 0:.0f}, chosen with penalty {sum(c['pen'] > 0 for c in ch)}, reasons {dict(why.most_common(8))}")
    if name == 'if_pilot':
        cand_pass = [c.get('if_ok', False) for r in rows for t in r['turns'] for c in t['cands']]
        print(f"PILOT if candidates passing all constraints: {100 * sum(cand_pass) / max(1, len(cand_pass)):.1f}%")
PY
say PILOT_DONE
