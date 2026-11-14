# PG-19 pilot: one train shard; schema, book stats, paragraph unwrapping, 30 random excerpts for the audit
import glob, json, random, re
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files
R = '/opt/data28/raw/pg19'
fs = sorted(f for f in list_repo_files('emozilla/pg19', repo_type='dataset') if f.startswith('data/train-'))
p = hf_hub_download('emozilla/pg19', fs[0], repo_type='dataset', local_dir=R)
t = pq.read_table(p); print('files', len(fs), 'schema', t.schema.names, 'books in shard', t.num_rows, flush=True)
rows = t.to_pylist(); rng = random.Random(19)
def unwrap(text):
    paras = re.split(r'\n\s*\n', text.replace('\r', ''))
    return '\n\n'.join(re.sub(r'\s*\n\s*', ' ', x).strip() for x in paras if x.strip())
L = sorted(len(r['text']) for r in rows); print('chars per book median', L[len(L) // 2], 'p90', L[int(.9 * len(L))], 'total chars', sum(L))
print('meta example', {k: str(v)[:120] for k, v in rows[0].items() if k != 'text'})
print('RAW head:', repr(rows[0]['text'][2000:2600]))
print('UNWRAPPED:', repr(unwrap(rows[0]['text'])[1500:2300]))
with open('/opt/data28/raw/pg19_pilot.jsonl', 'w') as f:
    for _ in range(30):
        r = rng.choice(rows); u = unwrap(r['text']); s = rng.randrange(max(1, len(u) - 2500))
        f.write(json.dumps(dict(title=str(r.get('short_book_title', ''))[:80], year=r.get('publication_date'), text=u[s:s + 2200]), ensure_ascii=False) + '\n')
print('PILOT_DONE')
