#!/usr/bin/env python3
"""emb_clf.py - quality classifier = frozen multilingual encoder (mean-pooled) + small ridge/MLP head, trained on judge-v3 labels
(A..D -> 3..0, logprob expectation). Pilot: does it agree with the human-style gold set better than fastText (AUC 0.60-0.73)?
  emb_clf.py embed PROMPTS_DIR LABELS_DIR OUT.npz [--model intfloat/multilingual-e5-base] [--max-len 512]
  emb_clf.py embed_gold GOLD.jsonl OUT.npz
  emb_clf.py fit TRAIN.npz GOLD.npz OUT_HEAD.npz     -> held-out metrics vs judge, AUC vs gold per source
Doc view = first 1500 chars + last 400 chars (what the gold readers saw). One head per language family is NOT needed: key is an input feature.
"""
import sys, os, glob, json, hashlib, argparse, time
import numpy as np


def load_rows(pd, ld):
    lab = {}
    for f in glob.glob(f"{ld}/v3_*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if r.get("pmass", 1) >= 0.5: lab[r["id"]] = r
    rows = []
    for f in glob.glob(f"{pd}/*/part-*.jsonl"):
        key = f.split("/")[-2]
        for l in open(f):
            r = json.loads(l); L = lab.get(r["id"])
            if not L: continue
            doc = r["prompt"].split("<document>\n", 1)[1].rsplit("\n</document>", 1)[0]
            rows.append((r["id"], key, r["source"], doc, L["score"]))
    return rows


def view(t):
    return t[:1500] + ("\n" + t[-400:] if len(t) > 1900 else "")


def encoder(name, max_len):
    import torch
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(name); m = AutoModel.from_pretrained(name, torch_dtype=torch.bfloat16).cuda().eval()
    def enc(texts, bs=256):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                b = tok(["passage: " + view(t) for t in texts[i:i + bs]], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to("cuda")
                h = m(**b).last_hidden_state; msk = b["attention_mask"].unsqueeze(-1).to(h.dtype)
                e = (h * msk).sum(1) / msk.sum(1); out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
        return np.concatenate(out)
    return enc


KEYS = ["en", "zh", "math", "code"]


def cmd_embed(a):
    rows = load_rows(a.pd, a.ld); enc = encoder(a.model, a.max_len); t = time.time()
    X = enc([r[3] for r in rows]); print("embedded", len(rows), f"{len(rows) / (time.time() - t):.0f} docs/s", flush=True)
    np.savez(a.out, X=X.astype(np.float16), y=np.array([r[4] for r in rows], np.float32), key=np.array([KEYS.index(r[1]) for r in rows]),
             src=np.array([r[2] for r in rows]), ids=np.array([r[0] for r in rows]))


def cmd_embed_gold(a):
    K = {"stackv2_edu": "code", "megamath_web_pro": "math", "wiki_zh": "zh", "cci4_zh_high": "zh"}
    rows = [json.loads(l) for l in open(a.pd)]; enc = encoder(a.model, a.max_len)
    X = enc([r["text"] for r in rows])
    np.savez(a.ld, X=X.astype(np.float16), g=np.array([r["grade"] for r in rows]), key=np.array([KEYS.index(K.get(r["src"], "en")) for r in rows]), src=np.array([r["src"] for r in rows]))


def feats(X, key):
    oh = np.eye(4, dtype=np.float32)[key]
    return np.concatenate([X.astype(np.float32), oh, X.astype(np.float32) * 0], 1)[:, :X.shape[1] + 4]


def cmd_fit(a):
    z = np.load(a.pd); g = np.load(a.ld)
    X, y, key, ids = z["X"].astype(np.float32), z["y"], z["key"], z["ids"]
    va = np.array([int(hashlib.md5(i.encode()).hexdigest(), 16) % 10 == 0 for i in ids])
    from sklearn.neural_network import MLPRegressor
    from scipy.stats import spearmanr
    F = feats(X, key); m = MLPRegressor(hidden_layer_sizes=(256,), alpha=1e-3, max_iter=60, early_stopping=True, random_state=0)
    m.fit(F[~va], y[~va]); p = m.predict(F[va])
    print("held-out vs judge v3: spearman", round(float(spearmanr(y[va], p).correlation), 3), "n", int(va.sum()))
    for k in range(4):
        s = key[va] == k
        if s.sum() > 30: print("  ", KEYS[k], "spearman", round(float(spearmanr(y[va][s], p[s]).correlation), 3))
    pg = m.predict(feats(g["X"].astype(np.float32), g["key"]))
    for s in sorted(set(g["src"])):
        sel = g["src"] == s; gg = g["g"][sel]; q = pg[sel]
        pos = q[np.isin(gg, ["A", "B"])]; neg = q[np.isin(gg, ["C", "D"])]
        auc = ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / max(1, len(pos) * len(neg))
        cuts = []
        for keep in (0.7, 0.5, 0.3):
            th = np.quantile(q, 1 - keep); ss = gg[q >= th]
            cuts.append(f"top{int(keep * 100)}%: AB {np.isin(ss, ['A', 'B']).mean():.0%} D {(ss == 'D').mean():.1%}")
        print(f"gold {s:18s} n={sel.sum()} AUC={auc:.3f} | " + " | ".join(cuts))
    import pickle; pickle.dump(m, open(a.out, "wb"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("pd"); ap.add_argument("ld"); ap.add_argument("out", nargs="?")
    ap.add_argument("--model", default="intfloat/multilingual-e5-base"); ap.add_argument("--max-len", type=int, default=512)
    a = ap.parse_args(); dict(embed=cmd_embed, embed_gold=cmd_embed_gold, fit=cmd_fit)[a.cmd](a)
