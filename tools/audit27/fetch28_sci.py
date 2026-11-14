# downloads the small science QA sources of sci28 into /opt/data28/raw and prints their schema
import glob
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
R = '/opt/data28/raw'
for repo, pats in [('allenai/openbookqa', ['additional/*', 'main/*']), ('allenai/sciq', ['data/*']), ('allenai/ai2_arc', ['ARC-Easy/*', 'ARC-Challenge/*']),
                   ('allenai/qasc', ['data/*']), ('derek-thomas/ScienceQA', ['data/*'])]:
    snapshot_download(repo, repo_type='dataset', local_dir=f"{R}/{repo.replace('/', '__')}", allow_patterns=pats, max_workers=4)
    print('OK', repo, flush=True)
for f in sorted(glob.glob(f'{R}/*/*/*train*.parquet')):
    t = pq.ParquetFile(f); print(f.split('/')[-3], f.split('/')[-2], t.metadata.num_rows, t.schema_arrow.names)
f = sorted(glob.glob(f'{R}/derek-thomas__ScienceQA/data/train-*'))[0]
r = pq.read_table(f, columns=['image', 'question', 'choices', 'answer', 'hint', 'subject', 'lecture', 'solution']).to_pylist()
noimg = [x for x in r if x['image'] is None]
print('ScienceQA train', len(r), 'without image', len(noimg), {s: sum(1 for x in noimg if x['subject'] == s) for s in set(x['subject'] for x in noimg)},
      'distinct lectures', len(set(x['lecture'] for x in noimg)))
print({k: str(v)[:260] for k, v in noimg[5].items() if k != 'image'})
