"""assemble39: build the mid39 data home /workspace/kf_data39/mid39/ (2026-11-15).
ACCEPTED sets are COPIED once (source objects are never moved or renamed) into mid39/w0|w1/<set>/ and every shard's md5
is checked against the source MD5SUMS before and after the copy.  Writes MANIFEST.json (every set with its status) and
DELETION_CANDIDATES.md (exact paths + sizes; nothing is deleted by this script).
usage: assemble39.py check | copy"""
import os, sys, json, glob, hashlib, shutil, subprocess
sys.path.insert(0, '/opt/t18/weak')
from meta39 import M, OUT
H = '/workspace/kf_data39/mid39'; ST = '/opt/t18/weak/m39/stats'
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
def sums(d):
    f = os.path.join(d, 'MD5SUMS'); out = {}
    if os.path.exists(f):
        for l in open(f):
            if l.strip(): h, n = l.split(None, 1); out[os.path.basename(n.strip())] = h
    return out
def du(p): return subprocess.run(['du', '-sb', p], capture_output=True, text=True).stdout.split()[0] if os.path.exists(p) else '0'
def main(mode):
    man = {'built': '2026-11-15', 'home': H, 'format': 'uint16 bpe65536 reels, token 0 before every document + trailing 0; w0 = worker 0 (N), w1 = worker 1 (M)', 'sets': []}
    problems = []
    for n, m in M.items():
        e = dict(m); e['shards'] = {}
        st = f'{ST}/{n}.json'
        if os.path.exists(st):
            s = json.load(open(st)); e['docs'] = s.get('docs_out'); e['decon_removed'] = s.get('decon_removed'); e['decon_by_set'] = s.get('decon_by_set')
            e['tokens_per_worker'] = {'w0': s.get('w0_tokens'), 'w1': s.get('w1_tokens')}
            for k in ('label_hist', 'yes_pct', 'median_solution_chars', 'short_solution_pct_lt150chars', 'median_doc_chars'):
                if s.get(k) not in (None, {}, []): e[k] = s[k]
        if m['status'] == 'ACCEPTED' and m['root']:
            for w in ('w0', 'w1'):
                src = f"{m['root']}/{w}/{n}"
                if not os.path.isdir(src): problems.append(f'MISSING {src}'); continue
                ref = sums(src); dst = f'{H}/{w}/{n}'
                for p in sorted(glob.glob(f'{src}/*.u16')):
                    b = os.path.basename(p); h = md5(p)
                    if ref and ref.get(b) != h: problems.append(f'SOURCE_MD5_MISMATCH {p}'); continue
                    e['shards'][f'{w}/{b}'] = {'md5': h, 'bytes': os.path.getsize(p), 'tokens': os.path.getsize(p) // 2, 'source': p}
                    if mode == 'copy':
                        os.makedirs(dst, exist_ok=True); q = f'{dst}/{b}'
                        if not (os.path.exists(q) and md5(q) == h): shutil.copyfile(p, q)
                        if md5(q) != h: problems.append(f'COPY_MD5_MISMATCH {q}')
                if mode == 'copy' and e['shards']:
                    with open(f'{dst}/MD5SUMS', 'w') as f:
                        for k, v in sorted(e['shards'].items()):
                            if k.startswith(w + '/'): f.write(f"{v['md5']}  {k.split('/', 1)[1]}\n")
            if 'tokens_per_worker' not in e:
                e['tokens_per_worker'] = {w: sum(v['tokens'] for k, v in e['shards'].items() if k.startswith(w + '/')) for w in ('w0', 'w1')}
        man['sets'].append(e)
    man['problems'] = problems
    os.makedirs(H, exist_ok=True)
    if mode == 'copy': json.dump(man, open(f'{H}/MANIFEST.json', 'w'), indent=1, ensure_ascii=False)
    else: json.dump(man, open('/opt/t18/weak/m39/manifest_check.json', 'w'), indent=1, ensure_ascii=False)
    acc = [e for e in man['sets'] if e['status'] == 'ACCEPTED' and e['root']]
    print('ASSEMBLE39', mode, 'accepted', len(acc), 'tokens w0 %.1fM w1 %.1fM' % (sum((e['tokens_per_worker'].get('w0') or 0) for e in acc) / 1e6, sum((e['tokens_per_worker'].get('w1') or 0) for e in acc) / 1e6), 'problems', len(problems), flush=True)
    for p in problems: print('  ', p, flush=True)
    # deletion candidates: superseded / rejected reels in out/, the out/ copies of accepted sets (after copy), download caches
    rows = []
    for e in man['sets']:
        for w in ('w0', 'w1'):
            p = f'{OUT}/{w}/{e["name"]}'
            if os.path.isdir(p): rows.append((p, du(p), 'superseded/rejected' if e['status'] != 'ACCEPTED' else 'source of a copied ACCEPTED set (copy md5-verified in mid39/)'))
    for p, why in (('/opt/hf17/hub/datasets--microsoft--rStar-Coder', 'rStar-Coder download cache (seed_testcase ~6-9 GB per file)'),
                   ('/opt/t18/weak/m39/nv', 'NVIDIA Agreement parquet downloads (dqa / hqsyn / ccmath)'),
                   ('/opt/hf17/hub/datasets--KodCode--KodCode-V1', 'KodCode download cache'),
                   ('/opt/hf17/hub/datasets--nvidia--OpenMathReasoning', 'OpenMathReasoning download cache'),
                   ('/opt/hf17/hub/datasets--nvidia--Nemotron-Pretraining-Specialized-v1.1', 'Specialized-v1.1 download cache')):
        if os.path.exists(p): rows.append((p, du(p), why))
    with open(f'{H}/DELETION_CANDIDATES.md' if mode == 'copy' else '/opt/t18/weak/m39/deletion_check.md', 'w') as f:
        f.write('# mid39 deletion candidates (eval pod), 2026-11-15\n\nNOTHING here has been deleted. Each path needs the user\'s explicit OK on the literal path.\n\n| path | bytes | why |\n|---|---|---|\n')
        for p, b, why in rows: f.write(f'| `{p}` | {int(b):,} | {why} |\n')
        f.write(f'\nTotal: {sum(int(b) for _, b, _ in rows):,} bytes\n')
    print('DELETION rows', len(rows), 'bytes', sum(int(b) for _, b, _ in rows), flush=True)
if __name__ == '__main__':
    main(sys.argv[1])
    print('ASSEMBLE39_DONE', flush=True)
