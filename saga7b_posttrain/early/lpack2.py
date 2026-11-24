"""Generic packer reusing saga_deep_v2_frontier's encoders. usage: lpack.py SOURCES.json OUT --seq 16384
SOURCES.json: [[name, path, kind, max_lines, epochs, dual_chat], ...]   (kinds as in saga_deep_v2_frontier)"""
import argparse, collections, json, os, random, sys
from multiprocessing import Pool
import saga_deep_v2_frontier as FR
import chat_format as CF
from saga_deep_pack import pack_docs, W_SCALE
ap = argparse.ArgumentParser(); ap.add_argument('sources'); ap.add_argument('out'); ap.add_argument('--seq', type=int, default=16384)
ap.add_argument('--workers', type=int, default=64); ap.add_argument('--seed', type=int, default=7)
a = ap.parse_args(); rng = random.Random(a.seed); L = a.seq + 1; eot = CF.EOT_ID['saga7b']
sources = json.load(open(a.sources)); train, val, stats = [], [], collections.OrderedDict()
def _lm_job(job):
    # natural text with LM loss on every token (replay weight code), split into windows of <= L tokens
    _, line, _ = job
    t = json.loads(line).get('text', '')
    if not t: return []
    ids = FR._ENC(t); out = []; W = L - 1
    for i in range(0, len(ids), W):
        ch = ids[i:i + W]
        if len(ch) < 512: break
        out.append(([FR._EOT] + ch, [0] + [FR._W_COMP] * len(ch), [-100] * (len(ch) + 1)))
    return out
def _job(job): return _lm_job(job) if job[0] == 'lm' else FR._process_job(job)
with Pool(a.workers, initializer=FR._init_worker, initargs=(L,)) as pool:
    for name, path, kind, cap, ep, dual in sources:
        if not os.path.exists(path): print('SKIP', path, flush=True); continue
        lines = [l for l in open(path) if l.strip()]
        if len(lines) > cap: rng.shuffle(lines); lines = lines[:cap]
        docs = [d for res in pool.imap(_job, [(kind, l, dual) for l in lines], chunksize=64) for d in res]
        if not docs: print('EMPTY', name, flush=True); continue
        rng.shuffle(docs); nv = min(40, max(4, len(docs) // 100)) if len(docs) > 50 else 0
        val += docs[:nv]; body = docs[nv:]; full = int(ep); frac = ep - full
        body_all = body * full + (rng.sample(body, int(len(body) * frac)) if frac > 1e-6 else [])
        train += body_all
        stats[name] = dict(lines=len(lines), docs=len(body), eff=len(body_all), tokens=sum(len(d[0]) for d in body_all),
                           loss_tokens=sum(sum(1 for w in d[1] if w > 0) for d in body_all), max_len=max(len(d[0]) for d in body))
        print('SRC', name, json.dumps(stats[name]), flush=True)
for split, docs in (('', train), ('_val', val)):
    rng.shuffle(docs); docs.sort(key=lambda d: -len(d[0])) if False else None
    R, W, D, fill = pack_docs(docs, L, eot); o = a.out + split; os.makedirs(o, exist_ok=True)
    R.tofile(f'{o}/rows.bin'); W.tofile(f'{o}/wmask.bin'); D.tofile(f'{o}/dmask.bin')
    meta = dict(seq=a.seq, rows=int(R.shape[0]), kind='saga7b', tokens=int(sum(fill)), loss_tokens=int((W > 0).sum()),
                eos_tokens=int((W == FR._W_EOS).sum()), mt_tokens=int((W == FR._W_MT).sum()), copy_distractors=int((D >= 0).sum()),
                fill=round(sum(fill) / max(1, R.shape[0] * L), 4), w_scale=W_SCALE,
                w_codes=dict(t1=FR._W_T1, mt=FR._W_MT, eos=FR._W_EOS, replay=FR._W_COMP), sources=stats if not split else None)
    json.dump(meta, open(f'{o}/meta.json', 'w'), indent=2)
    print('PACKED', o, json.dumps({k: v for k, v in meta.items() if k != 'sources'}), flush=True)
