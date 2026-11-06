#!/usr/bin/env python3
"""Merge chat pools: drop repeated prompts, then cap each source so that no single dataset dominates."""
import collections, hashlib, json, random, sys
root, extra, cap = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows, seen = collections.defaultdict(list), set()
for path in (f'{root}/chat.jsonl', extra):
    for line in open(path):
        r = json.loads(line)
        k = hashlib.sha1(' '.join(r['prompt'].lower().split()).encode()).digest()
        if k in seen:
            continue
        seen.add(k); rows[r.get('source') or 'unknown'].append(line)
rng = random.Random(6)
n = 0
with open(f'{root}/chat_all.jsonl', 'w') as sink:
    for src, lines in sorted(rows.items(), key=lambda x: -len(x[1])):
        rng.shuffle(lines)
        sink.writelines(lines[:cap]); n += min(cap, len(lines))
        print(src[:50], len(lines), '->', min(cap, len(lines)), flush=True)
print('POOL', n, flush=True)
