#!/usr/bin/env python3
"""cur_score.py - sample-based quality scoring for the 2026-11-29 data curation (read-only on /workspace).

For every source in a sources TSV (name, kind, lang, mode, glob...) draw >= N docs stratified over files (random byte offsets for
jsonl, random row groups for parquet, random windows for u16 reels), then per doc:
  * filter_docs v1.2 `filter_one` (data500b pipeline, unchanged import) -> keep / drop reason
  * decontam 13-gram hits against data500b decon/index13.npz (same matching rules as decontam.py, simplified: CJK 26-char rule kept)
  * loop indicators: max share of a repeated line, repeated 50-char block, chat reply ends cleanly
Grade proxy (rubric DATA_SPEC section 5, heuristic, not human reading):
  D = dropped for loop/repetition/truncation/encoding/spam/boilerplate/code-junk/secret/template OR loop indicator fires
  C = dropped for length/symbols/langid/keyword stuffing/mt, or kept but thin (< 400 chars prose)
  A/B = kept by filter_docs and no loop indicator
usage: cur_score.py sources.tsv out_dir [n_per_source]
"""
import collections, glob, io, json, os, random, re, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import filter_docs as FD  # noqa
except Exception:
    FD = None
import decontam as DC     # noqa

D_REASONS = ('repet', 'loop', 'trunc', 'encod', 'spam', 'boiler', 'code', 'secret', 'templat', 'read_more', 'mojibake', 'nav', 'dup')
TOKS = {}


def tok(name):
    if name not in TOKS:
        from tokenizers import Tokenizer
        TOKS[name] = Tokenizer.from_file({'t49': '/workspace/epode_data_curated_20261129/tokenizers/bpe49152.json',
                                          't65': '/workspace/epode_data_curated_20261129/tokenizers/bpe65536_r1.json'}[name])
    return TOKS[name]


def render(d):
    """-> (text, is_chat, last_assistant)"""
    if isinstance(d, str):
        return d, False, ''
    if isinstance(d, list):
        d = dict(messages=d)
    msgs = d.get('messages') or d.get('conversations') or d.get('conversation')
    if isinstance(msgs, str):
        try:
            msgs = json.loads(msgs)
        except Exception:
            try:
                import ast; msgs = ast.literal_eval(msgs)
            except Exception:
                msgs = None
    if isinstance(msgs, (list, tuple)) and msgs and isinstance(msgs[0], dict):
        parts = []; last = ''
        for m in msgs:
            r = m.get('role') or m.get('from') or ''; c = m.get('content') or m.get('value') or ''
            if not isinstance(c, str): c = json.dumps(c, ensure_ascii=False)
            parts.append(f'{r}: {c}')
            if r in ('assistant', 'gpt', 'model'): last = c
        return '\n\n'.join(parts), True, last
    for a, b in (('prompt', 'response'), ('prompt', 'output'), ('prompt', 'completion'), ('question', 'answer'), ('problem', 'solution'),
                 ('instruction', 'output'), ('prompt', 'chosen')):
        if isinstance(d.get(a), str) and isinstance(d.get(b), str):
            return d[a] + '\n\n' + d[b], True, d[b]
    for k in ('text', 'content', 'output', 'response', 'completion', 'raw_content', 'document', 'code'):
        if isinstance(d.get(k), str) and d[k]:
            return d[k], False, ''
    best = max((v for v in d.values() if isinstance(v, str)), key=len, default='')
    return best, False, ''


def sample_jsonl(files, n, rng):
    sizes = [max(os.path.getsize(f), 1) for f in files]
    out = []; tries = 0
    pick = rng.sample(range(len(files)), min(len(files), 12)) if len(files) > 12 else list(range(len(files)))
    per = max(1, n // len(pick)) + 1
    for i in pick:
        f = files[i]; sz = sizes[i]
        with open(f, 'rb') as fh:
            for _ in range(per):
                tries += 1
                off = rng.randrange(0, sz) if sz > 1 << 20 else 0
                fh.seek(off)
                if off: fh.readline()
                line = fh.readline()
                if off == 0 and sz <= 1 << 20:     # small file: take random line
                    fh.seek(0); lines = fh.readlines(); line = rng.choice(lines) if lines else b''
                if not line.strip(): continue
                try:
                    out.append((os.path.basename(f), json.loads(line)))
                except Exception:
                    pass
    return out


def sample_gz(files, n, rng):
    import gzip
    out = []; pick = rng.sample(files, min(len(files), 8)); per = n // len(pick) + 1
    for f in pick:
        with gzip.open(f, 'rt', errors='replace') as fh:
            buf = []
            for i, l in enumerate(fh):
                if i < 4 * per: buf.append(l)
                elif rng.random() < 0.02: buf[rng.randrange(len(buf))] = l
                if i > 4000: break
        for l in rng.sample(buf, min(per, len(buf))):
            try: out.append((os.path.basename(f), json.loads(l)))
            except Exception: pass
    return out


def sample_parquet(files, n, rng):
    import pyarrow.parquet as pq
    out = []; pick = rng.sample(files, min(len(files), 8)); per = n // len(pick) + 1
    for f in pick:
        p = pq.ParquetFile(f); rg = rng.randrange(p.num_row_groups)
        t = p.read_row_group(rg).to_pylist()
        for r in rng.sample(t, min(per, len(t))):
            out.append((os.path.basename(f), r))
    return out


def sample_u16(files, n, rng, tk, dtype=np.uint16):
    out = []; T = tok(tk); pick = rng.sample(files, min(len(files), 12)); per = n // len(pick) + 1
    for f in pick:
        a = np.memmap(f, dtype=dtype, mode='r')
        if len(a) < 10: continue
        for _ in range(per):
            s = rng.randrange(0, max(1, len(a) - 1))
            w = np.asarray(a[s:s + 400000])
            z = np.flatnonzero(w == 0)
            if len(z) < 2: continue
            doc = w[z[0] + 1:z[1]]
            if len(doc) < 5: continue
            out.append((os.path.basename(f), T.decode(doc.tolist()[:60000], skip_special_tokens=False)))
    return out


def loop_ind(text):
    lines = [l.strip() for l in text.split('\n') if len(l.strip()) >= 20]
    if len(lines) >= 6:
        c = collections.Counter(lines); top = c.most_common(1)[0][1]
        if top >= 4 and top / len(lines) > 0.2: return 'line_repeat'
    if len(text) > 2000:
        blocks = [text[i:i + 50] for i in range(0, len(text) - 50, 50)]
        c = collections.Counter(blocks); top = c.most_common(1)[0][1]
        if top >= 5: return 'block_repeat'
    return ''


def chat_end_ok(last):
    t = last.rstrip()
    if not t: return False
    return bool(re.search(r'[.!?。！？”"\')\]}`>*:;…~]$|```$|\d$|\$$|[一-鿿]$', t))


def score(name, recs, mode, lang, group):
    res = collections.Counter(); ex = collections.defaultdict(list); nchars = []; seen = set(); cache = {}
    dec_bench = collections.Counter(); n_dec = 0
    for fn, d in recs:
        text, is_chat, last = render(d)
        if not isinstance(text, str): text = str(text)
        nchars.append(len(text))
        rec = dict(text=text, lang=lang, group=group, meta={})
        m = mode if mode != 'auto' else ('structured' if is_chat else FD.pick_mode(rec, 'auto', name))
        try:
            reason, detail, _, _ = FD.filter_one(rec, m, seen)
        except Exception as e:
            reason, detail = 'error', str(e)[:60]
        li = loop_ind(last if is_chat and last else text)
        cend = (not is_chat) or chat_end_ok(last)
        g, w = DC.grams(text[:200000], cache)
        h = 0
        if len(g):
            pos = np.searchsorted(DC.S.grams, g); pos[pos >= len(DC.S.grams)] = 0
            mm = DC.S.grams[pos] == g
            if mm.any():
                cjk = np.fromiter((len(x) == 1 and '㐀' <= x <= '鿿' for x in w), bool, len(w))
                cs = np.r_[0, np.cumsum(cjk)]; win = (cs[DC.N:] - cs[:-DC.N]) == DC.N
                nxt = np.r_[mm[DC.N:], np.zeros(min(DC.N, len(mm)), bool)]; mm = mm & (~win | nxt)
                short = np.fromiter((len(x) <= 2 and not ('㐀' <= x[:1] <= '鿿') for x in w), bool, len(w))
                ss = np.r_[0, np.cumsum(short)]; mm = mm & ((ss[DC.N:] - ss[:-DC.N]) < DC.N - 2)
            h = int(mm.sum())
            if h:
                n_dec += 1; dec_bench.update(set(DC.S.names[DC.S.bench[pos[mm]]].tolist()))
        if reason and any(k in reason for k in D_REASONS) or li or not cend:
            grade = 'D'
        elif reason or (m == 'prose' and len(text) < 400):
            grade = 'C'
        else:
            grade = 'AB'
        res[grade] += 1; res['r:' + (reason or 'keep')] += 1
        if li: res['loop:' + li] += 1
        if not cend: res['chat_bad_end'] += 1
        if len(ex[grade]) < 4:
            ex[grade].append(dict(file=fn, reason=reason or li or ('bad_end' if not cend else ''), head=text[:300], tail=text[-150:]))
    n = len(recs)
    return dict(source=name, n=n, AB=res['AB'] / max(n, 1), C=res['C'] / max(n, 1), D=res['D'] / max(n, 1),
                decon_doc_rate=n_dec / max(n, 1), decon_bench=dict(dec_bench.most_common(6)),
                median_chars=int(np.median(nchars)) if nchars else 0,
                reasons={k[2:]: v for k, v in res.most_common() if k.startswith('r:')},
                loops={k: v for k, v in res.items() if k.startswith('loop:') or k == 'chat_bad_end'}, examples=ex)


def main():
    src, out = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 240
    os.makedirs(out, exist_ok=True)
    z = np.load('/opt/pretrain_next/data500b/decon/index13.npz'); DC.S.grams, DC.S.bench, DC.S.names = z['grams'], z['bench'], z['names']
    for line in open(src):
        if not line.strip() or line.startswith('#'): continue
        name, kind, lang, group, mode, pat = line.rstrip('\n').split('\t')[:6]
        of = os.path.join(out, name + '.json')
        if os.path.exists(of): continue
        t0 = time.time(); rng = random.Random(1129)
        files = sorted(f for p in pat.split(',') for f in glob.glob(p) if os.path.getsize(f) > 0)
        if not files:
            json.dump(dict(source=name, error='no files', pat=pat), open(of, 'w')); continue
        try:
            if kind == 'jsonl': recs = sample_jsonl(files, N, rng)
            elif kind == 'gz': recs = sample_gz(files, N, rng)
            elif kind == 'parquet': recs = sample_parquet(files, N, rng)
            elif kind in ('u16_t49', 'u16_t65'): recs = sample_u16(files, N, rng, kind[-3:])
            elif kind in ('u32_t65',): recs = sample_u16(files, N, rng, 't65', np.uint32)
            else: raise ValueError(kind)
            r = score(name, recs, mode, lang, group)
        except Exception as e:
            r = dict(source=name, error=repr(e)[:300])
        r.update(kind=kind, files=len(files), bytes=sum(os.path.getsize(f) for f in files), secs=round(time.time() - t0, 1), pat=pat)
        json.dump(r, open(of, 'w'), ensure_ascii=False, indent=1)
        print(name, r.get('n'), r.get('AB'), r.get('D'), r.get('decon_doc_rate'), r.get('error', ''), flush=True)


if __name__ == '__main__':
    main()
