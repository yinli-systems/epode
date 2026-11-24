"""Memory-lean packer for big corpora: workers return compact numpy arrays (uint32 ids / uint8 weights / int32 copy-targets),
first-fit packing keeps only array references, rows are written straight into memmaps. Same CLI/outputs as lpack2.py."""
import argparse, collections, json, os, random, sys
import numpy as np
from multiprocessing import Pool
import saga_deep_v2_frontier as FR
import chat_format as CF
from saga_deep_pack import W_SCALE
ap = argparse.ArgumentParser(); ap.add_argument('sources'); ap.add_argument('out'); ap.add_argument('--seq', type=int, default=65536)
ap.add_argument('--workers', type=int, default=48); ap.add_argument('--seed', type=int, default=7)
a = ap.parse_args(); rng = random.Random(a.seed); L = a.seq + 1; eot = CF.EOT_ID['saga7b']
def conv(d): return (np.asarray(d[0], np.uint32), np.asarray(d[1], np.uint8), np.asarray(d[2], np.int32))
import ast
sys.path.insert(0, "/opt/saga_loop/code")
from stopclean import clean as _clean
def job(j):
    kind, line, dual = j
    if kind == 'chat':
        try:
            r = json.loads(line); m = r.get('messages'); m = ast.literal_eval(m) if isinstance(m, str) else m
            r['messages'] = [dict(x, content=_clean(x['content'])) if x.get('role') == 'assistant' else x for x in m]; line = json.dumps(r, ensure_ascii=False)
        except Exception: pass
    if kind != 'lm': return [conv(d) for d in FR._process_job((kind, line, dual))]
    t = json.loads(line).get('text', '')
    if not t: return []
    ids = np.asarray(FR._ENC(t), np.uint32); out = []; W = L - 1
    for i in range(0, len(ids), W):
        ch = ids[i:i + W]
        if len(ch) < 512: break
        out.append((np.concatenate([[FR._EOT], ch]).astype(np.uint32), np.concatenate([[0], np.full(len(ch), FR._W_COMP)]).astype(np.uint8), np.full(len(ch) + 1, -100, np.int32)))
    return out
import hashlib
SEEN, PROMPT_N, DUPS = set(), collections.Counter(), collections.Counter()
def lines_of(path, cap, kind='lm'):
    # global safety net: exact-duplicate chat rows (across ALL sources) are dropped, and at most 3 rows may share the same first user prompt
    n = 0
    for l in open(path):
        if not l.strip(): continue
        if kind == 'chat':
            try:
                r = json.loads(l); m = r.get('messages', r if isinstance(r, list) else None); m = ast.literal_eval(m) if isinstance(m, str) else m
                h = hashlib.md5(json.dumps(m, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                fu = next((x.get('content', '') for x in m if x.get('role') == 'user'), '')[:2000]
                hp = hashlib.md5(fu.encode()).hexdigest()
                if h in SEEN: DUPS[path] += 1; continue
                if PROMPT_N[hp] >= 3: DUPS[path + ':prompt'] += 1; continue
                SEEN.add(h); PROMPT_N[hp] += 1
                if isinstance(r, list): l = json.dumps(dict(messages=r), ensure_ascii=False) + '\n'
            except Exception: pass
        yield l; n += 1
        if n >= cap: return
train, val, stats = [], [], collections.OrderedDict()
with Pool(a.workers, initializer=FR._init_worker, initargs=(L,)) as pool:
    for name, path, kind, cap, ep, dual in json.load(open(a.sources)):
        if not os.path.exists(path): print('SKIP', path, flush=True); continue
        docs = [d for res in pool.imap(job, ((kind, l, dual) for l in lines_of(path, cap, kind)), chunksize=16) for d in res]
        if not docs: continue
        rng.shuffle(docs); nv = min(20, max(2, len(docs) // 200)) if len(docs) > 50 else 0
        val += docs[:nv]; body = docs[nv:]; full = int(ep); frac = ep - full
        body_all = body * full + (rng.sample(body, int(len(body) * frac)) if frac > 1e-6 else [])
        train += body_all
        stats[name] = dict(docs=len(body), eff=len(body_all), tokens=int(sum(len(d[0]) for d in body_all)), loss_tokens=int(sum(int((d[1] > 0).sum()) for d in body_all)))
        print('SRC', name, json.dumps(stats[name]), 'dups_dropped', DUPS.get(path, 0), 'prompt_capped', DUPS.get(path + ':prompt', 0), flush=True)
for split, docs in (('', train), ('_val', val)):
    rng.shuffle(docs); rows, fill = [], []
    for k, d in enumerate(docs):
        n = len(d[0])
        for j in range(max(0, len(fill) - 64), len(fill)):
            if fill[j] + n <= L: rows[j].append(k); fill[j] += n; break
        else: rows.append([k]); fill.append(n)
    o = a.out + split; os.makedirs(o, exist_ok=True); N = len(rows)
    R = np.lib.format.open_memmap(o + '/rows.npy', 'w+', np.uint32, (N, L)) if False else np.memmap(o + '/rows.bin', np.uint32, 'w+', shape=(N, L))
    W = np.memmap(o + '/wmask.bin', np.uint8, 'w+', shape=(N, L)); D = np.memmap(o + '/dmask.bin', np.int32, 'w+', shape=(N, L))
    R[:] = eot; W[:] = 0; D[:] = -100
    for r, ks in enumerate(rows):
        p = 0
        for k in ks:
            ids, w, dm = docs[k]; n = len(ids); R[r, p:p + n] = ids; W[r, p:p + n] = w; D[r, p:p + n] = dm; p += n
    R.flush(); W.flush(); D.flush()
    meta = dict(seq=a.seq, rows=N, kind='saga7b', tokens=int(sum(fill)), loss_tokens=int(sum(int((d[1] > 0).sum()) for d in docs)), fill=round(sum(fill) / max(1, N * L), 4),
                w_scale=W_SCALE, w_codes=dict(t1=FR._W_T1, mt=FR._W_MT, eos=FR._W_EOS, replay=FR._W_COMP), sources=stats if not split else None)
    json.dump(meta, open(o + '/meta.json', 'w'), indent=2); print('PACKED', o, json.dumps({k: v for k, v in meta.items() if k != 'sources'}), flush=True)
