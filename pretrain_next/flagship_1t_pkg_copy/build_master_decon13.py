#!/usr/bin/env python3
"""Build Master 13-gram Decontamination Index for Flagship 1T Pretraining.

Merges:
1. /opt/pretrain_next/data500b/decon/index13.npz (84 public benchmarks, 29.15M 13-grams)
2. /opt/pretrain_next/evalsci/valsuite/suite_v1/valsuite_13gram.npy (6.94M prebuilt 13-grams)
3. Direct decontam.py-identical 13-gram extraction over ALL 30 JSONL files in
   /opt/pretrain_next/evalsci/valsuite/suite_v1/{lm,probes}/*.jsonl (guaranteeing 100% hash
   function identity with data500b/pipeline/decontam.py).

Output (written via /dev/shm atomic stage to /workspace/flagship_1t_20261129/decon/):
  - master_index13.npz  (sorted uint64 'grams', uint16 'bench', unicode 'names')
  - master_index13.meta.json
"""
import argparse
import glob
import json
import os
import re
import shutil
import time
import unicodedata
import numpy as np
import xxhash

N = 13
WORD = re.compile(r'[\u3400-\u9fff\uf900-\ufaff]|[^\W_]+', re.UNICODE)
AR_DIAC = re.compile('[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]')
POW = np.array([pow(0x9E3779B97F4A7C15, i, 1 << 64) for i in range(N)], dtype=np.uint64)


def words(text: str):
    t = AR_DIAC.sub('', unicodedata.normalize('NFKC', text).lower())
    return WORD.findall(t)


def grams_from_text(text: str, cache: dict) -> np.ndarray:
    w = words(text)
    if len(w) < N:
        return np.empty(0, dtype=np.uint64)
    ids = np.empty(len(w), dtype=np.uint64)
    for i, tok in enumerate(w):
        v = cache.get(tok)
        if v is None:
            v = xxhash.xxh64_intdigest(tok.encode('utf-8', errors='replace'))
            if len(cache) < 3_000_000:
                cache[tok] = v
        ids[i] = v
    n = len(ids) - N + 1
    out = np.zeros(n, dtype=np.uint64)
    with np.errstate(over='ignore'):
        for j in range(N):
            out += ids[j:j + n] * POW[j]
    return out


def extract_texts_from_row(obj) -> list:
    out = []
    if isinstance(obj, str):
        if len(obj) >= 25:
            out.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in ('id', 'source', 'lang', 'domain', 'split', 'meta', 'license'):
                continue
            out.extend(extract_texts_from_row(v))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(extract_texts_from_row(item))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-index', default='/opt/pretrain_next/data500b/decon/index13.npz')
    ap.add_argument('--valsuite-dir', default='/opt/pretrain_next/evalsci/valsuite/suite_v1')
    ap.add_argument('--shm-dir', default='/dev/shm/flagship_1t_stage')
    ap.add_argument('--out-dir', default='/workspace/flagship_1t_20261129/decon')
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.shm_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    base = np.load(args.base_index)
    base_grams = base['grams']
    base_bench = base['bench']
    names = [str(x) for x in base['names']]
    n_base = int(len(base_grams))

    cache = {}
    extra_grams = []
    extra_bench = []
    valsuite_stats = {}

    # 1. Re-hash all valsuite LM & probe JSONLs directly with decontam.py's exact hash
    jsonl_files = sorted(
        glob.glob(os.path.join(args.valsuite_dir, 'lm', '*.jsonl')) +
        glob.glob(os.path.join(args.valsuite_dir, 'probes', '*.jsonl'))
    )
    grouped = {}
    for fp in jsonl_files:
        sub = os.path.basename(os.path.dirname(fp))
        stem = os.path.basename(fp).split('.')[0]
        bname = f'vs_{sub}_{stem}'[:24]
        grouped.setdefault(bname, []).append(fp)

    for bname, fps in sorted(grouped.items()):
        bid = len(names)
        names.append(bname)
        g_chunks = []
        n_docs = 0
        for fp in fps:
            with open(fp, 'r', encoding='utf-8', errors='replace') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    n_docs += 1
                    try:
                        obj = json.loads(line)
                        texts = extract_texts_from_row(obj)
                    except Exception:
                        texts = [line]
                    for txt in texts:
                        g = grams_from_text(txt, cache)
                        if len(g):
                            g_chunks.append(g)
        if g_chunks:
            ug = np.unique(np.concatenate(g_chunks))
            extra_grams.append(ug)
            extra_bench.append(np.full(len(ug), bid, dtype=np.uint16))
            valsuite_stats[bname] = {'docs': n_docs, 'unique_13grams': int(len(ug))}
        else:
            valsuite_stats[bname] = {'docs': n_docs, 'unique_13grams': 0}

    # 2. Also union prebuilt valsuite_13gram.npy so neither hash variant can ever slip through
    vs_npy = os.path.join(args.valsuite_dir, 'valsuite_13gram.npy')
    n_vs_npy = 0
    if os.path.exists(vs_npy):
        vg = np.unique(np.load(vs_npy).astype(np.uint64))
        n_vs_npy = int(len(vg))
        bid = len(names)
        names.append('vs_prebuilt13')
        extra_grams.append(vg)
        extra_bench.append(np.full(len(vg), bid, dtype=np.uint16))

    all_g = np.concatenate([base_grams] + extra_grams)
    all_b = np.concatenate([base_bench] + extra_bench)

    # Sort by (gram, bench) so base benchmark attribution wins on ties, then deduplicate grams
    order = np.lexsort((all_b, all_g))
    all_g = all_g[order]
    all_b = all_b[order]
    uniq_mask = np.empty(len(all_g), dtype=bool)
    uniq_mask[0] = True
    uniq_mask[1:] = all_g[1:] != all_g[:-1]

    merged_g = all_g[uniq_mask]
    merged_b = all_b[uniq_mask]
    names_arr = np.array(names, dtype='<U24')

    shm_npz = os.path.join(args.shm_dir, 'master_index13.npz')
    np.savez(shm_npz, grams=merged_g, bench=merged_b, names=names_arr)

    out_npz = os.path.join(args.out_dir, 'master_index13.npz')
    shutil.copyfile(shm_npz, out_npz + '.tmp')
    os.replace(out_npz + '.tmp', out_npz)

    # Copy doc hashes as well
    vs_doc_h = os.path.join(args.valsuite_dir, 'valsuite_doc_hashes.npy')
    if os.path.exists(vs_doc_h):
        shutil.copyfile(vs_doc_h, os.path.join(args.out_dir, 'valsuite_doc_hashes.npy'))

    meta = {
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'base_index': args.base_index,
        'base_benchmarks': int(len(base['names'])),
        'base_13grams': n_base,
        'valsuite_slices_added': len(grouped),
        'valsuite_prebuilt_13grams': n_vs_npy,
        'total_benchmark_and_heldout_sets': int(len(names_arr)),
        'total_unique_13grams': int(len(merged_g)),
        'net_new_13grams_over_base': int(len(merged_g) - n_base),
        'valsuite_slice_breakdown': valsuite_stats,
        'elapsed_sec': round(time.time() - t0, 2),
    }
    meta_path = os.path.join(args.out_dir, 'master_index13.meta.json')
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
