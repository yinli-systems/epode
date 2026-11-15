import os, sys, json, csv, zipfile, io
os.environ.update(HF_HUB_ENABLE_HF_TRANSFER='0', HF_HOME='/opt/hf17')
from huggingface_hub import hf_hub_download
W = '/opt/t18/weak/m39'; it = json.load(open(f'{W}/items39.json'))
assert not any(s == 'cmmlu' for s, _, _ in it)
p = hf_hub_download('haonan-li/cmmlu', 'cmmlu_v1_0_1.zip', repo_type='dataset'); n = 0
with zipfile.ZipFile(p) as Z:
    names = Z.namelist(); print('zip entries', len(names), names[:4])
    for nm in names:
        if nm.endswith('.csv') and (nm.startswith('test/') or '/test/' in nm):
            for r in csv.DictReader(io.TextIOWrapper(Z.open(nm), encoding='utf-8')):
                q = (r.get('Question') or '').strip()
                if q: it.append(('cmmlu', q, q + '\n' + ' '.join(r.get(k, '') for k in 'ABCD'))); n += 1
json.dump(it, open(f'{W}/items39.json', 'w'), ensure_ascii=False); print('CMMLU_ADDED', n, 'total', len(it))
