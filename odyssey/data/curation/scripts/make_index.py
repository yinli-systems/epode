#!/usr/bin/env python3
"""make_index.py decon_copy_log.jsonl score_dir -> MANIFEST.json + INDEX_zh.md (for the curated folder) in cwd."""
import collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'make_manifest.py')).read()
exec(_src[_src.index('META = {'):_src.index('agg = collections')])  # META, tok_est
log, sd = sys.argv[1], sys.argv[2]
agg = collections.defaultdict(lambda: dict(files=0, ok=0, bytes=0, din=0, dout=0, bench=collections.Counter(), fail=[]))
for l in open(log):
    r = json.loads(l); k = '/'.join(r['dst'].split('/')[:2])
    if r['dst'].startswith('eval_decontam_indexes/kf_data17__decon65'): k = 'eval_decontam_indexes/kf_data17__decon65_index.npy'
    a = agg[k]; a['files'] += 1
    if r.get('status') == 'OK':
        a['ok'] += 1; a['bytes'] += r['bytes']; a['din'] += r['docs_in']; a['dout'] += r['docs_out']; a['bench'].update(r.get('bench', {}))
    else: a['fail'].append(r['dst'])
ds = []
for k, a in sorted(agg.items()):
    m = META.get(k, (None, k, '?', '?', ''))
    sc = json.load(open(f'{sd}/{m[0]}.json')) if m[0] and os.path.exists(f'{sd}/{m[0]}.json') else {}
    ds.append(dict(path=k, source=m[1], licence=m[2], files=a['files'], files_verified=a['ok'], failed=a['fail'], bytes=a['bytes'],
                   tokens_est=int(tok_est(k, a['bytes'])), docs_before_decon=a['din'], docs_after_decon=a['dout'],
                   decon_removed_by_benchmark=dict(a['bench'].most_common(8)), decon_status='13-gram decontaminated vs data500b index13 (>=1 hit dropped)' if a['din'] else 'n/a (index / verbatim)',
                   quality=dict(sample_n=sc.get('n'), AB=sc.get('AB'), C=sc.get('C'), D=sc.get('D'), bench13_doc_rate_before=sc.get('decon_doc_rate'),
                                score_file=f'quality_scores/{m[0]}.json' if m[0] else None), notes=m[4]))
json.dump(dict(created='2026-11-29', root='/workspace/epode_data_curated_20261129', selection='KEEP = sample A/B >= ~88% and D <= ~6% (heuristic grade), or irreplaceable in-house verified data; drop anything not clearly high quality',
               quality_method='~240 docs/source: filter_docs v1.2 + index13 13-gram + loop / ending checks (heuristic, not human reading)',
               token_estimate='bytes/4.2 en, /4.5 zh, /3.5 code; reels u16 = bytes/2 (old tokenizer ids, re-tokenise before use)', datasets=ds),
          open('MANIFEST.json', 'w'), indent=1, ensure_ascii=False)
L = ['# epode_data_curated_20261129 索引', '', '2026-11-29 整理。每个目录是一份保留下来的数据（已按 data500b index13 做 13-gram 去污染：命中 ≥1 个就整篇丢掉）。',
     '质量分来自抽样（每源约 240 篇）的启发式评分，详见 `quality_scores/` 和 MANIFEST.json。reel（u16）文件是旧分词器的 token id，用 `tokenizers/` 里对应的 json 解码后再重新分词。', '',
     '| 目录 | 内容 | 文件 | 大小 GB | 估计 token(B) | 抽样 A/B | 去污染前→后 文档 |', '|---|---|---:|---:|---:|---:|---|']
for d in ds:
    q = d['quality']['AB']
    L.append(f"| `{d['path']}` | {d['source']} | {d['files_verified']}/{d['files']} | {d['bytes']/1e9:.2f} | {d['tokens_est']/1e9:.2f} | {'' if q is None else f'{q*100:.0f}%'} | {d['docs_before_decon']:,}→{d['docs_after_decon']:,} |")
L += ['', '其他：`tokenizers/`（bpe49152.json、bpe65536_r1.json）、`eval_decontam_indexes/data500b_index13/`（index13.npz + meta，sha256 已核对）、`quality_scores/`（各源评分 json）、`MANIFEST.json`。']
open('INDEX_zh.md', 'w').write('\n'.join(L) + '\n')
for d in ds: print(d['path'], d['files_verified'], d['files'], round(d['bytes'] / 1e9, 2), d['docs_before_decon'], d['docs_after_decon'])
