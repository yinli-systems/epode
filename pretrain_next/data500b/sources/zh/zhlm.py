"""zhlm — hashed character-trigram language model trained on clean Chinese text (Simplified Wikipedia). Detects garbled / synonym-spun /
machine-translated / OCR-damaged text via mean per-char log-prob. Usage: zhlm.train(texts, path); m = zhlm.load(path); m.score(text) -> (mean_lp, frac_surprising)."""
import numpy as np, re, glob, sys

BITS3, BITS2, V = 25, 22, 6000
_WS = re.compile(r"\s+")


class LM:
    def __init__(self, vocab, c1, c2, c3):
        self.vocab, self.c1, self.c2, self.c3 = vocab, c1, c2, c3
        self.lut = None

    def ids(self, t):
        t = _WS.sub("", t)
        return np.fromiter((self.vocab.get(ch, 0) for ch in t), dtype=np.int64, count=len(t))

    def score(self, text, n=1500):
        x = self.ids(text[:n * 2])[:n]
        if len(x) < 20: return -20.0, 1.0
        a, b, c = x[:-2], x[1:-1], x[2:]
        h2 = (b * V + c) % (1 << BITS2); h2p = (a * V + b) % (1 << BITS2)
        h3 = ((a * V + b) * V + c) % (1 << BITS3)
        l = 0.5
        p1 = (self.c1[c] + 1) / (self.c1.sum() + V)
        p2 = (self.c2[h2] + l * p1) / (self.c1[b] + l)
        p3 = (self.c3[h3] + l * 2 * p2) / (self.c2[h2p] + l * 2)
        lp = np.log(np.maximum(p3, 1e-12))
        return float(lp.mean()), float((lp < -9).mean())


def train(texts, path):
    from collections import Counter
    cnt = Counter()
    buf = []
    for t in texts:
        t = _WS.sub("", t); cnt.update(t); buf.append(t)
    vocab = {ch: i + 1 for i, (ch, _) in enumerate(cnt.most_common(V - 1))}
    c1 = np.zeros(V, np.int64); c2 = np.zeros(1 << BITS2, np.int64); c3 = np.zeros(1 << BITS3, np.int64)
    for t in buf:
        x = np.fromiter((vocab.get(ch, 0) for ch in t), dtype=np.int64, count=len(t))
        if len(x) < 3: continue
        np.add.at(c1, x, 1)
        np.add.at(c2, (x[:-1] * V + x[1:]) % (1 << BITS2), 1)
        np.add.at(c3, ((x[:-2] * V + x[1:-1]) * V + x[2:]) % (1 << BITS3), 1)
    np.savez(path, c1=c1, c2=c2, c3=c3, chars=np.array(list(vocab.keys())))
    return LM(vocab, c1, c2, c3)


def load(path="/opt/pretrain_next/data500b/models/zh_charlm.npz"):
    z = np.load(path); chars = z["chars"]
    return LM({ch: i + 1 for i, ch in enumerate(chars)}, z["c1"], z["c2"], z["c3"])


if __name__ == "__main__":
    sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib")
    from normlib import read_shard
    def gen():
        k = 0
        for fp in sorted(glob.glob("/opt/pretrain_next/data500b/norm/zh/wikipedia_zh/*.jsonl.zst"))[:3]:
            for r in read_shard(fp):
                if r["meta"]["script"] == "hans":
                    yield r["text"][:6000]; k += 1
        print("articles", k, flush=True)
    train(gen(), "/opt/pretrain_next/data500b/models/zh_charlm.npz"); print("saved")
