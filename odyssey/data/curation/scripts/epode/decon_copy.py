#!/usr/bin/env python3
"""decon_copy.py PLAN.tsv OUT_LOG.jsonl [procs]
PLAN lines: src \t dst_rel. Streams each source file, drops every document with >= 1 benchmark 13-gram hit against data500b
decon/index13.npz (same matching rules as decontam.py), writes the kept documents to the curated root, then re-reads the written
file and checks size + sha256 against what was written. Sources are only read.
 *.jsonl : one record per line (text rendered like cur_score.render: messages / prompt+response / text)
 *.u16   : EOT(0)-separated token reels; tokenizer chosen from the dst path (bpe49152 / bpe65536); kept docs copied as token ids
 other   : copied verbatim (md5 files, json metadata)"""
import hashlib, json, os, sys, time, shutil, multiprocessing as mp
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cur_score as CS  # noqa (imports filter_docs/decontam)
DC = CS.DC
ROOT = '/workspace/epode_data_curated_20261129/'
STAGE = '/opt/pretrain_next/data_curation_20261129/stage/'


def hits(text, cache):
    g, w = DC.grams(text, cache)
    if not len(g): return 0, None
    pos = np.searchsorted(DC.S.grams, g); pos[pos >= len(DC.S.grams)] = 0
    mm = DC.S.grams[pos] == g
    if not mm.any(): return 0, None
    N = DC.N
    cjk = np.fromiter((len(x) == 1 and '㐀' <= x <= '鿿' for x in w), bool, len(w))
    cs = np.r_[0, np.cumsum(cjk)]; win = (cs[N:] - cs[:-N]) == N
    nxt = np.r_[mm[N:], np.zeros(min(N, len(mm)), bool)]; mm = mm & (~win | nxt)
    short = np.fromiter((len(x) <= 2 and not ('㐀' <= x[:1] <= '鿿') for x in w), bool, len(w))
    ss = np.r_[0, np.cumsum(short)]; mm = mm & ((ss[N:] - ss[:-N]) < N - 2)
    h = int(mm.sum())
    return h, (DC.S.names[DC.S.bench[pos[mm]]].tolist()[:3] if h else None)


PROBE = '/workspace/saga_records_20261128/filelist.txt'


def healthy():
    import subprocess
    while True:
        t = time.time()
        try:
            subprocess.run(['timeout', '10', 'head', '-c', '1000000', PROBE], stdout=subprocess.DEVNULL, check=True, timeout=15)
            if time.time() - t <= 5: return
        except Exception:
            pass
        print('probe slow, pausing 300 s', flush=True); time.sleep(300)


def one(args):
    src0, rel = args; dst = ROOT + rel; os.makedirs(os.path.dirname(dst), exist_ok=True)
    t0 = time.time(); st = dict(src=src0, dst=rel, docs_in=0, docs_out=0, bench={}, samples=[])
    for attempt in range(4):
        try:
            sha = hashlib.sha256(); cache = {}; st.update(docs_in=0, docs_out=0, bench={}, samples=[])
            tmp = STAGE + rel + '.part'; os.makedirs(os.path.dirname(tmp), exist_ok=True)
            src = STAGE + rel + '.src'
            if not (os.path.exists(src) and os.path.getsize(src) == os.path.getsize(src0)):
                import subprocess; healthy(); subprocess.run(['timeout', '7200', 'cp', src0, src], check=True)
            if src0.endswith('.jsonl'):
                with open(src, 'rb') as fi, open(tmp, 'wb') as fo:
                    for line in fi:
                        if not line.strip(): continue
                        st['docs_in'] += 1
                        try: d = json.loads(line)
                        except Exception: continue
                        text = CS.render(d)[0]
                        h, b = hits(text if isinstance(text, str) else str(text), cache)
                        if h:
                            for x in set(b): st['bench'][x] = st['bench'].get(x, 0) + 1
                            if len(st['samples']) < 5: st['samples'].append(text[:200])
                            continue
                        if not line.endswith(b'\n'): line += b'\n'
                        fo.write(line); sha.update(line); st['docs_out'] += 1
            elif src0.endswith('.u16') or '/reels_' in rel and not src0.endswith(('.json', '.md5', '.txt', '.py', '.log')) and 'MD5' not in os.path.basename(src0).upper():
                T = CS.tok('t49' if 'bpe49152' in rel else 't65')
                a = np.fromfile(src, dtype=np.uint16); z = np.flatnonzero(a == 0)
                bounds = np.r_[-1, z]; keep = []
                for i in range(len(bounds) - 1):
                    s, e = bounds[i] + 1, bounds[i + 1] + 1      # doc incl. its EOT
                    if e - s < 2: continue
                    st['docs_in'] += 1
                    text = T.decode(a[s:e - 1].tolist())
                    h, b = hits(text, cache)
                    if h:
                        for x in set(b): st['bench'][x] = st['bench'].get(x, 0) + 1
                        continue
                    keep.append((s, e)); st['docs_out'] += 1
                out = np.concatenate([a[s:e] for s, e in keep]) if keep else np.zeros(0, np.uint16)
                buf = out.astype(np.uint16).tobytes(); open(tmp, 'wb').write(buf); sha.update(buf)
            else:
                shutil.copyfile(src, tmp); sha.update(open(tmp, 'rb').read()); st['verbatim'] = True
            for _ in range(3):
                try:
                    healthy(); shutil.copyfile(tmp, dst + '.part'); os.replace(dst + '.part', dst); break
                except OSError:
                    time.sleep(20)
            os.remove(tmp); os.remove(src)
            want = sha.hexdigest(); size = os.path.getsize(dst)
            h2 = hashlib.sha256()
            with open(dst, 'rb') as f:
                for blk in iter(lambda: f.read(1 << 24), b''): h2.update(blk)
            if h2.hexdigest() != want: raise IOError('readback sha mismatch')
            st.update(status='OK', bytes=size, sha256=want, secs=round(time.time() - t0, 1)); return st
        except Exception as e:
            st['error'] = repr(e)[:200]; time.sleep(15 * (attempt + 1))
    st['status'] = 'FAIL'; return st


def main():
    plan, log = sys.argv[1], sys.argv[2]; procs = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    z = np.load('/workspace/epode_data_curated_20261129/eval_decontam_indexes/data500b_index13/index13.npz'); DC.S.grams, DC.S.bench, DC.S.names = z['grams'], z['bench'], z['names']
    done = set()
    if os.path.exists(log):
        for l in open(log):
            r = json.loads(l)
            if r.get('status') == 'OK': done.add(r['dst'])
    jobs = [tuple(l.rstrip('\n').split('\t')[:2]) for l in open(plan) if l.strip()]
    jobs = [j for j in jobs if j[1] not in done]
    jobs.sort(key=lambda j: -os.path.getsize(j[0]))
    print('jobs', len(jobs), flush=True)
    with mp.get_context('fork').Pool(procs) as pool, open(log, 'a') as fo:
        for i, r in enumerate(pool.imap_unordered(one, jobs)):
            fo.write(json.dumps(r, ensure_ascii=False) + '\n'); fo.flush()
            print(i + 1, r['status'], r['dst'], r['docs_in'], r['docs_out'], flush=True)
    print('DECON_COPY_DONE', flush=True)


if __name__ == '__main__':
    main()
