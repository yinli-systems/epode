"""Print selected Atlas records compactly for manual review.
Usage: python3 -I atlas_dump.py FULL.jsonl SEED CAT[,CAT...] [per_cat] [langs] [diffs]
Picks one random family per category (seeded) and prints the chosen language/difficulty variants.
"""
import json
import random
import sys

full_p, seed, cats = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(',')
per = int(sys.argv[4]) if len(sys.argv) > 4 else 1
langs = sys.argv[5].split(',') if len(sys.argv) > 5 else ['en', 'zh']
diffs = sys.argv[6].split(',') if len(sys.argv) > 6 else ['easy', 'medium', 'hard', 'extreme']
recs = [json.loads(l) for l in open(full_p, encoding='utf-8')]
rng = random.Random(seed)
for c in cats:
    fams = sorted({r['scenario_family_id'] for r in recs if r['category_id'] == c})
    for fam in rng.sample(fams, per):
        for r in recs:
            if r['scenario_family_id'] != fam or r['language'] not in langs or r['difficulty'] not in diffs:
                continue
            ev = r.get('evaluation') or {}
            print(f"=== {r['id']} | {r['category_zh']} | {r['mechanism']} | {r['difficulty']} | ans={r.get('answerability')} | split={r['split']}")
            if r.get('raw_prefix'):
                print('[raw_prefix]', r['raw_prefix'])
            for m in r.get('messages') or []:
                print(f"[{m['role']}] {m['content']}")
            print('  REF:', (ev.get('reference_guidance') or '')[:700])
            for cr in ev.get('semantic_criteria') or []:
                print(f"  S {cr['criterion_id']} w={cr.get('weight')}: {cr['description'][:300]}")
            for cr in ev.get('quality_criteria') or []:
                print(f"  Q {cr.get('criterion_id')}: {cr.get('description', '')[:200]}")
            pw = json.dumps(r.get('private_world_state'), ensure_ascii=False)
            print('  PWS:', pw[:900])
