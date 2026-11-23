#!/bin/bash
# Chat data v2, full generation for Canto (2026-11-22, eval pod; teacher + reward servers from pilot_v2.sh stay up).
#   rewrite  ~17k v1 chat conversations, capped per source for variety, Chinese / English only, no reference-seeking
#   if       14k verifiable instruction-following items from the filtered prompt pool (seed 21; pilot used 11, check 12)
# Both run at once; every 15 min the outputs are copied to /workspace/chat_v2_persist (new name each time, md5 checked,
# last 3 kept) so a pod stop loses at most 15 min.
C=/opt/chat17; R=/opt/keyframe-v12-20261106/runs17/chat; V=$C/vllm/bin/python; D=$C/data/gen/v2; P=/workspace/chat_v2_persist; mkdir -p $P
L=$C/logs/full_v2.log; say() { echo "$(date -u +%T) FULLV2 $*" | tee -a $L; }
curl -sf 127.0.0.1:8100/health > /dev/null && curl -sf 127.0.0.1:8300/health > /dev/null || { say "servers down"; exit 1; }
cd $R
$V - <<'PY' | tee -a $L
import json, random, re, sys
sys.path.insert(0, '.')
from gen_v2 import zh_or_en
CAP = {'wildchat': 7000, 'oasst2': 2000, 'magpie_qwen2_zh': 2000, 'persona_en': 1200, 'persona_zh': 1200, 'esconv': 700,
       'cpsycound': 900, 'persona_rw_en': 600, 'persona_rw_zh': 600, 'coig_cqia_zhihu': 500, 'coig_cqia_douban': 300,
       'coig_cqia_xhs': 200, 'coig_cqia_wikihow': 200, 'coig_cqia_wiki': 300, 'coig_cqia_finance': 200, 'identity': 336}
REF = re.compile(r'\b(references?|citations?|cite|bibliography|doi|reference list|works cited)\b|\b(provide|give|include|list|share|with)\b[^.?!\n]{0,30}\b(sources|links|urls)\b|参考文献|出处|文献|提供.{0,6}(来源|链接|网址)', re.I)
rows = [json.loads(l) for l in open('/opt/chat17/data/gen/v2/rw_all_in.jsonl')]
random.Random(2026).shuffle(rows); out, n = [], {}
done = set()
for f in ('rw_pilot', 'rw_check2'):
    done |= {json.loads(l)['id'] for l in open(f'/opt/chat17/data/gen/v2/{f}.jsonl')}
for r in rows:
    s = r['src']
    if r['id'] in done or n.get(s, 0) >= CAP.get(s, 0): continue
    if any(m['role'] == 'user' and REF.search(m['content']) for m in r['messages']) or not zh_or_en(r): continue
    out.append(r); n[s] = n.get(s, 0) + 1
open('/opt/chat17/data/gen/v2/rw_full_in.jsonl', 'w').writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in out)
print('RW_FULL_IN', len(out), n)
pool = [json.loads(l) for l in open('/opt/chat17/data/gen/v2_pool_if.jsonl')]
keep = [p for p in pool if zh_or_en({'messages': [{'role': 'user', 'content': p['prompt']}]}) and not REF.search(p['prompt'])]
open('/opt/chat17/data/gen/v2_pool_if_f.jsonl', 'w').writelines(json.dumps(p, ensure_ascii=False) + '\n' for p in keep)
print('IF_POOL_FILTERED', len(pool), '->', len(keep))
PY
$V if_data.py build $C/data/gen/v2_pool_if_f.jsonl $D/if_full_in.jsonl 14000 --seed 21 | tee -a $L
( while true; do sleep 900
    for f in rw_full if_full; do [ -s $D/$f.jsonl ] || continue; ts=$(date -u +%H%M); cp $D/$f.jsonl $P/$f.$ts.part && mv $P/$f.$ts.part $P/$f.$ts.jsonl
      [ "$(md5sum < $D/$f.jsonl | cut -c1-32)" = "$(md5sum < $P/$f.$ts.jsonl | cut -c1-32)" ] || echo "$(date -u +%T) FULLV2 persist md5 changed (file grew during copy) $f" >> $L
      ls -t $P/$f.*.jsonl | tail -n +4 | xargs -r rm -f; done
  done ) &
PER=$!
$V gen_v2.py rewrite --inp $D/rw_full_in.jsonl --out $D/rw_full.jsonl --seed 31 --conc 192 --every 300 > $C/logs/gen_rw_full.log 2>&1 &
G1=$!
$V gen_v2.py if --inp $D/if_full_in.jsonl --out $D/if_full.jsonl --conc 128 --every 300 > $C/logs/gen_if_full.log 2>&1 &
G2=$!
wait $G1 $G2
say "$(tail -1 $C/logs/gen_rw_full.log)"; say "$(tail -1 $C/logs/gen_if_full.log)"
for f in rw_full if_full; do cp $D/$f.jsonl $P/$f.final.jsonl; done; kill $PER
say FULL_V2_DONE
