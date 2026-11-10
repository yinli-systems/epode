"""Embedding-based document scorer: BAAI/bge-m3 CLS embedding of the first 512 tokens + ridge per kind, trained on the
same DeepSeek labels and targets as scorer17.py; reports the same out-of-fold metrics so the two can be compared.
usage: escorer17.py <out_dir>"""
import json, os, sys, pickle, collections
import numpy as np, torch
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
import scorer17 as S

torch.backends.cuda.enable_cudnn_sdp(False)      # cuDNN has no engine for masked SDPA on B300 (sm_103)
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
from transformers import AutoTokenizer, AutoModel
tok = AutoTokenizer.from_pretrained('BAAI/bge-m3'); enc = AutoModel.from_pretrained('BAAI/bge-m3', torch_dtype=torch.bfloat16).cuda().eval()


@torch.no_grad()
def embed(texts, bs=64):
    outs = []
    for i in range(0, len(texts), bs):
        b = tok([t[:6000] for t in texts[i:i + bs]], padding=True, truncation=True, max_length=512, return_tensors='pt').to('cuda')
        h = enc(**b).last_hidden_state[:, 0].float()
        outs.append(torch.nn.functional.normalize(h, dim=-1).cpu().numpy())
    return np.concatenate(outs)


rows = S.load(); report = {}; models = {}
for kind, r in rows.items():
    texts, doms, y = [x[0] for x in r], [x[1] for x in r], np.array([x[2] for x in r])
    dom_index = {d: i for i, d in enumerate(sorted(set(doms)))}
    E = embed(texts); D = np.eye(len(dom_index))[[dom_index[d] for d in doms]]
    X = np.hstack([E, D])
    np.save(f'{out}/emb_{kind}.npy', E)
    oof = np.zeros(len(y))
    for tr, te in KFold(5, shuffle=True, random_state=17).split(X):
        oof[te] = RidgeCV(alphas=[0.1, 0.3, 1, 3, 10]).fit(X[tr], y[tr]).predict(X[te])
    within, top = [], []
    for dd in dom_index:
        idx = np.array([i for i, d in enumerate(doms) if d == dd])
        if len(idx) < 30 or np.std(y[idx]) == 0: continue
        within.append(spearmanr(oof[idx], y[idx]).correlation)
        k = max(1, int(.3 * len(idx))); top.append(len(set(idx[np.argsort(-oof[idx])[:k]]) & set(idx[np.argsort(-y[idx])[:k]])) / k)
    report[kind] = dict(n=len(y), spearman_all=round(spearmanr(oof, y).correlation, 3), spearman_within_mean=round(float(np.nanmean(within)), 3),
                        top30_overlap=round(float(np.mean(top)), 3))
    print('ESCORER', kind, json.dumps(report[kind]), flush=True)
    models[kind] = dict(model=RidgeCV(alphas=[0.1, 0.3, 1, 3, 10]).fit(X, y), dom_index=dom_index)
pickle.dump(models, open(f'{out}/escorer17.pkl', 'wb')); json.dump(report, open(f'{out}/escorer17_report.json', 'w'), indent=1)
print('ESCORER_DONE', flush=True)

