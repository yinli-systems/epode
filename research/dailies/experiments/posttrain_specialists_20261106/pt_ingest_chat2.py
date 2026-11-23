#!/usr/bin/env python3
"""Turn additional instruction sources into candidate shards for pt_select.py. Single-turn user/assistant pairs only."""
import glob, json, multiprocessing as mp, os, sys
import pyarrow.parquet as pq

D = '/opt/omni-tide-20261102/data'
FILES = glob.glob(f'{D}/hf_quality/allenai__tulu-3-sft-mixture/**/*.parquet', recursive=True) + \
        [f'{D}/sft_source/{n}.parquet' for n in ('coig_cqia', 'nemo_chat', 'nemo_science', 'st2_magpie_ultra', 'st2_personas_if', 'st2_summarize', 'st2_table', 'st2_systemchats', 'st2_mt_reason_if', 'st2_rewrite')]
SKIP = ('numinamath', 'aya', 'wildjailbreak', 'coconot', 'wildguard')   # math lives in the math pool; safety and multilingual sets are off target


def convert(job):
    path, out = job
    name = os.path.basename(os.path.dirname(path)).split('__')[-1][:12] + '_' + os.path.basename(path).replace('.parquet', '')
    pf = pq.ParquetFile(path)
    n = kept = 0
    with open(f'{out}/{name}.candidates.jsonl', 'w') as sink:
        for b in pf.iter_batches(batch_size=512, columns=[c for c in ('messages', 'source', 'id') if c in pf.schema_arrow.names], use_threads=False):
            for r in b.to_pylist():
                n += 1
                src = str(r.get('source') or name)
                if any(s in src.lower() for s in SKIP):
                    continue
                m = r['messages']
                m = json.loads(m) if isinstance(m, str) else m
                m = [x for x in m if x.get('role') != 'system']
                if len(m) != 2 or m[0].get('role') != 'user' or m[1].get('role') != 'assistant':
                    continue
                sink.write(json.dumps(dict(record_uid=f'{name}:{n}', domain='general', source=src, prompt=m[0]['content'], response=m[1]['content'],
                                           token_counts=dict(response=len(m[1]['content']) // 3, total=(len(m[0]['content']) + len(m[1]['content'])) // 3)), ensure_ascii=False) + '\n')
                kept += 1
    return name, n, kept


if __name__ == '__main__':
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    with mp.Pool(10) as p:
        for x in p.imap_unordered(convert, [(f, out) for f in FILES]):
            print(x, flush=True)
