import glob, numpy as np, pyarrow.parquet as pq
f = sorted(glob.glob('/opt/tmp/fpe/data/eng_Latn/train/000_00000.parquet'))
f = f[0] if f else sorted(glob.glob('/opt/fd1t/hf_home/**/000_00000.parquet', recursive=True))[0]
t = pq.read_table(f, columns=['fw_edu_scores', 'full_doc_lid', 'full_doc_lid_score', 'token_count', 'is_truncated', 'text'])
d = t.to_pydict(); n = len(d['token_count'])
sc = np.array([np.mean(x) if x else 0 for x in d['fw_edu_scores']]); mx = np.array([np.max(x) if x else 0 for x in d['fw_edu_scores']])
tok = np.array(d['token_count']); eng = np.array([l == 'eng_Latn' and s >= 0.9 for l, s in zip(d['full_doc_lid'], d['full_doc_lid_score'])])
print('file', f.split('/')[-1], 'docs', n, 'tokens', tok.sum() / 1e9, 'B', 'eng_doc_share', eng.mean().round(3), 'eng_tok_share', (tok[eng].sum() / tok.sum()).round(3))
print('mean page edu score quantiles (eng):', {q: round(float(np.quantile(sc[eng], q)), 2) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.95)})
for th in (2.5, 3.0, 3.25, 3.5, 3.75, 4.0):
    k = eng & (sc >= th); print(f'  mean>={th}: docs {k.mean()*100:5.1f}%  tokens {tok[k].sum()/tok.sum()*100:5.1f}%  -> whole 100 files ~{tok[k].sum()/tok.sum()*140:.0f}B tok')
import random; random.seed(1)
for th in (3.5, 4.0):
    idx = [i for i in range(n) if eng[i] and sc[i] >= th]
    for i in random.sample(idx, 3): print(f'--- mean>={th} sample score={sc[i]:.2f} tok={tok[i]}:', d['text'][i][:300].replace('\n', ' / '))
