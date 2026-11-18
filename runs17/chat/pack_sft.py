"""Tokenize and pack SFT conversations (+ optional pretraining replay text) for train_chat.py.
spec: comma list of PATH.jsonl=EPOCHS (rows with "messages"; rows with "drop" are skipped); replay: a uint32 token stream
(.u32, documents start with EOT) and the share of packed tokens it should take.
Each conversation is chat_format.render()-ed (mask = assistant content + end-of-turn); conversations longer than a row
are cut after the last assistant turn that fits (dropped if none fits). Rows: first-fit packing of shuffled conversations
into seq + 1 tokens, padded with EOT (mask 0). 1% of each source's conversations (at least 20) go to DIR_val.
usage: pack_sft.py --kind K --spec "a.jsonl=1,b.jsonl=2" --out DIR [--replay X.u32 --replay-share 0.15] [--seq 4096]"""
import argparse, collections, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import chat_format as CF
from multiprocessing import Pool

ENC = None
def _init(kind):
    global ENC, KIND; ENC = CF.encoder(kind); KIND = kind
def _render(line):
    r = json.loads(line)
    if r.get('drop') or not r.get('messages') or r['messages'][-1]['role'] != 'assistant': return None
    ids, mask = CF.render(KIND, r['messages'], ENC)
    return ids, mask

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--kind', required=True); ap.add_argument('--spec', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--seq', type=int, default=4096)
    ap.add_argument('--replay', default=''); ap.add_argument('--replay-share', type=float, default=0.0); ap.add_argument('--seed', type=int, default=1234)
    a = ap.parse_args(); L = a.seq + 1; rng = random.Random(a.seed); eot, end = CF.EOT_ID[a.kind], CF.END_ID[a.kind]
    train, val, stats = [], [], collections.OrderedDict()
    with Pool(int(os.environ.get("CHAT17_WORKERS", "48")), initializer=_init, initargs=(a.kind,)) as pool:
        for item in a.spec.split(','):
            path, ep = item.rsplit('=', 1); ep = float(ep)
            docs = [d for d in pool.imap(_render, open(path), chunksize=256) if d is not None]
            cut = []
            for ids, mask in docs:
                if len(ids) > L:                                   # keep whole turns: cut after the last end-of-turn that fits
                    ends = [i for i in range(min(len(ids), L)) if ids[i] == end and mask[i] == 1]
                    if not ends: continue
                    k = ends[-1] + 2 if ends[-1] + 2 <= L else ends[-1] + 1
                    ids, mask = ids[:k], mask[:k]
                cut.append((ids, mask))
            rng.shuffle(cut); nv = max(20, len(cut) // 100) if len(cut) > 200 else 0
            val += cut[:nv]; body = cut[nv:]
            if ep != int(ep):                                      # fractional epochs: a random subset for the last pass
                full = int(ep); frac = ep - full; body_all = body * full + rng.sample(body, int(len(body) * frac))
            else:
                body_all = body * int(ep)
            train += body_all
            name = os.path.basename(path).replace('.jsonl', '')
            stats[name] = dict(convs=len(body), val=nv, epochs=ep, tokens=sum(len(d[0]) for d in body_all), loss_tokens=sum(sum(d[1]) for d in body_all))
            print('SRC', name, json.dumps(stats[name]), flush=True)
    chat_tokens = sum(s['tokens'] for s in stats.values())
    replay_docs = []
    if a.replay and a.replay_share > 0:
        need = int(chat_tokens * a.replay_share / (1 - a.replay_share))
        st = np.memmap(a.replay, dtype=np.uint32, mode='r'); e = np.flatnonzero(np.asarray(st[: min(len(st), need * 3 + L)]) == eot)
        got = 0
        for s0, s1 in zip(e[:-1], e[1:]):
            if got >= need: break
            d = np.asarray(st[s0:min(s1, s0 + L)]).tolist()
            if len(d) < 64: continue
            replay_docs.append((d, [1] * len(d))); got += len(d)
        stats['replay'] = dict(docs=len(replay_docs), tokens=got, share=round(got / (got + chat_tokens), 4))
        print('SRC replay', json.dumps(stats['replay']), flush=True)
    for split, docs in (('', train + replay_docs), ('_val', val)):
        rng.shuffle(docs)
        docs.sort(key=lambda d: -len(d[0])) if split == '_val' else None
        rows, fill = [], []                                        # first-fit over open rows (bounded scan)
        for ids, mask in docs:
            n = len(ids); placed = False
            for j in range(max(0, len(fill) - 64), len(fill)):
                if fill[j] + n <= L:
                    rows[j][0].extend(ids); rows[j][1].extend(mask); fill[j] += n; placed = True; break
            if not placed:
                rows.append([list(ids), list(mask)]); fill.append(n)
        d = a.out + split; os.makedirs(d, exist_ok=True)
        R = np.full((len(rows), L), eot, dtype=np.uint32); M = np.zeros((len(rows), L), dtype=np.uint8)
        for i, (ids, mask) in enumerate(rows):
            R[i, :len(ids)] = ids; M[i, :len(mask)] = mask
        R.tofile(f'{d}/rows.bin'); M.tofile(f'{d}/mask.bin')
        meta = dict(seq=a.seq, rows=len(rows), kind=a.kind, tokens=int(sum(fill)), loss_tokens=int(M.sum()), fill=round(sum(fill) / (len(rows) * L), 4),
                    sources=stats if not split else None, spec=a.spec, replay=a.replay, replay_share=a.replay_share)
        json.dump(meta, open(f'{d}/meta.json', 'w'), indent=1); print('PACKED', d, json.dumps({k: v for k, v in meta.items() if k != 'sources'}), flush=True)

if __name__ == '__main__':
    main()
