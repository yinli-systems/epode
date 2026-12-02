#!/usr/bin/env python3
""" "Remove from code_c000". 9 stack-edu shards were packed into both code_c000 (top-20% docs) and
code_src_c000 (all docs). This finds every document of the CURRENT code_c000 parts whose exact token sequence (two 64-bit
polynomial hashes + length, heldout_clean_v1.hash_docs) also occurs in the CURRENT code_src_c000 parts, and writes them as a
compact_reels_chunk.py --extra list. Read-only on reels_s1.  usage: find_dups.py OUT_DIR [procs]"""
import sys, os, glob, json, time, collections
from multiprocessing import Pool
sys.path.insert(0, '/opt/fd1t/code/fix_blockers')
import numpy as np
import heldout_clean_v1 as H
R = '/opt/fd1t/reels_s1'

def keys_of(path):
    k, e = H.part_keys(path)
    n = os.path.getsize(path) // 2
    ln = np.r_[e[1:], n] - e                       # doc length incl. its leading EOT
    return path, k, e, ln

def void(k):
    k = np.ascontiguousarray(k)
    return k.view(np.dtype((np.void, 16))).ravel()

if __name__ == '__main__':
    out = sys.argv[1]; procs = int(sys.argv[2]) if len(sys.argv) > 2 else 8; os.makedirs(out, exist_ok=True); t0 = time.time()
    src = sorted(glob.glob(f'{R}/code_src_c000/part-*.u16')); dst = sorted(glob.glob(f'{R}/code_c000/part-*.u16'))
    with Pool(procs) as pool:
        S = [void(k) for _, k, _, _ in pool.imap(keys_of, src)]
        S = np.unique(np.concatenate(S)); print('src docs (unique keys)', len(S), round(time.time() - t0), 's', flush=True)
        rows, tot = [], collections.Counter()
        for path, k, e, ln in pool.imap(keys_of, dst):
            m = np.isin(void(k), S); pn = os.path.basename(path).split('.')[0]
            tot['docs'] += len(k); tot['tokens'] += int(ln.sum()); tot['dup_docs'] += int(m.sum()); tot['dup_tokens'] += int(ln[m].sum())
            rows += [dict(chunk='code_c000', part=pn, start=int(s), len=int(l), kind='dup_in_code_src_c000') for s, l in zip(e[m], ln[m])]
            print(pn, 'docs', len(k), 'dup', int(m.sum()), flush=True)
    with open(f'{out}/DUPS_code_c000.jsonl', 'w') as f:
        for r in rows: f.write(json.dumps(r) + '\n')
    rep = dict(created_utc=time.strftime('%FT%TZ', time.gmtime()), src_parts=len(src), dst_parts=len(dst), src_unique_docs=int(len(S)), **tot, seconds=round(time.time() - t0))
    json.dump(rep, open(f'{out}/REPORT.json', 'w'), indent=1); print(json.dumps(rep))
    print('FIND_DUPS_DONE')
