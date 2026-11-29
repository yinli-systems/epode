import glob, json, sys, hashlib, collections
root = sys.argv[1]; out = {}
for d in sorted(glob.glob(root + '/*/')):
    fam = d.rstrip('/').split('/')[-1]; n = 0; uq = set(); ua = set(); langs = collections.Counter(); lv = collections.Counter(); qlen = []
    for f in glob.glob(d + 'part_*.jsonl'):
        for line in open(f):
            r = json.loads(line); q, a = r['messages'][0]['content'], r['messages'][1]['content']; n += 1
            uq.add(hashlib.md5(q.encode()).digest()); ua.add(hashlib.md5(a.encode()).digest()); langs[r['lang']] += 1; qlen.append(len(q))
    qlen.sort()
    out[fam] = dict(rows=n, unique_q=len(uq), unique_a=len(ua), q_chars_p50=qlen[len(qlen)//2] if qlen else 0, langs=dict(langs))
    print(fam, out[fam], flush=True)
json.dump(out, open(root + '/dupstats.json', 'w'), indent=1)
