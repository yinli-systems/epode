#!/usr/bin/env python3
"""Junk filter for dclm16 trained on DeepSeek labels.

dclm16 is the general-web domain (everyday language for HellaSwag), so it is NOT filtered for educational value; only
junk is removed: spam, SEO/ads, boilerplate or navigation, garbled text, incoherent rambling, pseudo-scientific claims
presented as fact.
  label  sample N docs from DCLM-baseline top half (same gate as build_web16) and ask deepseek-chat for {"junk": bool, "kind": str}
  train  hashed unigram+bigram logistic regression (build_cs16 features) on the labels; held-out AUC and the threshold
         that removes the docs with p(junk) above it, chosen so held-out recall of junk >= 70% while dropping <= 25% of
         all docs; writes M.npz (w, b, thr) and a report
usage: junk16.py label --raw DIR --out L.jsonl [--n 4000]
       junk16.py train --labels L.jsonl --model M.npz
Key: file named by DEEPSEEK_KEY_FILE (default /root/.deepseek_key); never printed.
"""
import argparse, concurrent.futures as cf, glob, json, os, random, re, shutil, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

P = ('You filter web text for language-model pretraining. Everyday, casual, narrative or opinion text is FINE and should be '
     'kept. Mark as junk ONLY: spam, SEO keyword pages, ads or product listings, boilerplate/navigation/cookie text, '
     'machine-garbled or broken text, incoherent rambling, auto-generated content, or pseudo-science/conspiracy presented as fact. '
     'Reply with JSON only: {"junk": <true/false>, "kind": "<short label>"}\n\nDOCUMENT:\n')


def label(a):
    import pyarrow.parquet as pq, requests
    key = open(os.environ.get('DEEPSEEK_KEY_FILE', '/root/.deepseek_key')).read().strip()
    files = sorted(f for f in glob.glob(f'{a.raw}/**/shard_*_processed.parquet', recursive=True) if '.cache' not in f)
    rng = random.Random('junk16'); texts = []
    for f in rng.sample(files, 8):
        loc = f'/opt/data16/spool/junk_{os.path.basename(f)}'; shutil.copyfile(f, loc)
        t = pq.read_table(loc, columns=['text', 'url', 'fasttext_score', 'language_score']); os.remove(loc)
        fs = np.asarray(t.column('fasttext_score').to_pylist(), dtype=float); cut = np.median(fs)
        ok = [x for x, u, s, l in zip(t.column('text').to_pylist(), t.column('url').to_pylist(), fs, t.column('language_score').to_pylist())
              if s >= cut and (l or 0) >= .65 and 500 <= len(x or '') <= 60000 and 'wikihow' not in (u or '')]
        texts += rng.sample(ok, min(len(ok), a.n // 8))

    def ask(t):
        body = dict(model='deepseek-chat', temperature=0, max_tokens=60, response_format={'type': 'json_object'},
                    messages=[{'role': 'user', 'content': P + t[:3000]}])
        for _ in range(4):
            try:
                c = requests.post('https://api.deepseek.com/chat/completions', headers={'Authorization': f'Bearer {key}'},
                                  json=body, timeout=120).json()['choices'][0]['message']['content']
                return json.loads(re.search(r'\{.*\}', c, re.S).group(0))
            except Exception:
                continue
        return None
    with cf.ThreadPoolExecutor(32) as ex:
        rs = list(ex.map(ask, texts))
    n = 0
    with open(a.out, 'w') as fh:
        for t, r in zip(texts, rs):
            if isinstance(r, dict) and isinstance(r.get('junk'), bool):
                fh.write(json.dumps(dict(junk=r['junk'], kind=r.get('kind'), text=t[:6000]), ensure_ascii=False) + '\n'); n += 1
    print('LABELED', n, 'junk_rate', round(sum(1 for r in rs if isinstance(r, dict) and r.get('junk') is True) / max(1, n), 3), flush=True)


def train(a):
    import build_cs16 as C
    from scipy.optimize import minimize
    rows = [json.loads(l) for l in open(a.labels)]
    random.Random(0).shuffle(rows)
    y = np.asarray([1.0 if r['junk'] else -1.0 for r in rows]); X = C.matrix([r['text'] for r in rows])
    cut = int(.8 * len(rows)); Xtr, Xte, ytr, yte = X[:cut], X[cut:], y[:cut], y[cut:]
    pw = (ytr < 0).sum() / max(1, (ytr > 0).sum())            # balance classes
    wt = np.where(ytr > 0, pw, 1.0); lam = 1e-4

    def f(p):
        w, b = p[:-1], p[-1]; z = ytr * (Xtr @ w + b)
        loss = np.sum(wt * np.logaddexp(0, -z)) / wt.sum() + lam * w @ w
        s = -wt * ytr / (1 + np.exp(z)) / wt.sum()
        return loss, np.r_[Xtr.T @ s + 2 * lam * w, s.sum()]
    r = minimize(f, np.zeros(X.shape[1] + 1), jac=True, method='L-BFGS-B', options=dict(maxiter=300))
    w, b = r.x[:-1].astype(np.float32), float(r.x[-1]); s = Xte @ w + b
    rank = np.argsort(np.argsort(s)); P_, N_ = (yte > 0).sum(), (yte < 0).sum()
    auc = (rank[yte > 0].sum() - P_ * (P_ - 1) / 2) / (P_ * N_)
    best = None
    for thr in np.quantile(s, np.linspace(.5, .97, 95)):
        drop = s >= thr; rec = (drop & (yte > 0)).sum() / max(1, P_); frac = drop.mean()
        prec = (drop & (yte > 0)).sum() / max(1, drop.sum())
        if frac <= .25 and rec >= .70 and (best is None or frac < best[2]):
            best = (float(thr), rec, frac, prec)
    if best is None:                                            # fall back: drop the top 20%
        thr = float(np.quantile(s, .80)); drop = s >= thr
        best = (thr, (drop & (yte > 0)).sum() / max(1, P_), drop.mean(), (drop & (yte > 0)).sum() / max(1, drop.sum()))
    np.savez(a.model, w=w, b=b, thr=best[0])
    rep = dict(n=len(rows), junk_rate=round(float((y > 0).mean()), 3), auc=round(float(auc), 3), thr=round(best[0], 3),
               heldout_recall=round(float(best[1]), 3), heldout_drop_fraction=round(float(best[2]), 3), heldout_precision=round(float(best[3]), 3),
               residual_junk_after_filter=round(float(((s < best[0]) & (yte > 0)).sum() / max(1, (s < best[0]).sum())), 3))
    json.dump(rep, open(a.model + '.json', 'w'), indent=1); print('JUNK_MODEL', json.dumps(rep), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['label', 'train'])
    for k in ('raw', 'out', 'labels', 'model'):
        ap.add_argument('--' + k)
    ap.add_argument('--n', type=int, default=4000)
    a = ap.parse_args(); os.makedirs('/opt/data16/spool', exist_ok=True)
    label(a) if a.cmd == 'label' else train(a)
