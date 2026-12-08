"""decon_ev2.py - contamination checks against the frozen eval requests.

Two checks per candidate text (the item question, plus the full sample for the 13-gram rule):
  * 13-gram: any shared word 13-gram (word = CJK char or letter/digit run, NFKC, lower case) that occurs in < 5 eval items -> contaminated
    (same rule as saga_math/code/sd_pool.ev_index; the flagship master_index13 is applied separately by decontam.py).
  * paraphrase: word 4-gram overlap with a single eval item >= 50% of the candidate's 4-grams or of the eval item's 4-grams
    (>= 8 shared grams); 4-grams found in > 40 eval items are treated as template phrasing and ignored. Catches number-swapped /
    reworded copies that a 13-gram rule misses. Questions with < 6 grams are compared by exact normalised text.
Build once (build_index -> .npz), then load in every worker.
"""
import fmt_env  # noqa: F401
import glob, json, os, re, unicodedata
import numpy as np
import xxhash

REQ = "/opt/epode_ev2/requests"
IDX = "/opt/fd1t/synth/_work/ev2_index.npz"
WORD = re.compile(r"[㐀-鿿]|[^\W_]+", re.UNICODE)


def words(t):
    return WORD.findall(unicodedata.normalize("NFKC", t).lower())


def hgrams(w, n):
    if len(w) < n:
        return np.empty(0, np.uint64)
    return np.unique(np.fromiter((xxhash.xxh64_intdigest(" ".join(w[i:i + n]).encode()) for i in range(len(w) - n + 1)), np.uint64, len(w) - n + 1))


def norm_exact(t):
    return " ".join(words(t))


def eval_texts():
    for p in sorted(glob.glob(f"{REQ}/*.jsonl")):
        b = os.path.basename(p)
        if re.search(r"_(n8|n64|k16)\.jsonl$", b):
            continue
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            t = "\n".join(m.get("content", "") for m in r.get("messages", []) if m.get("role") == "user")
            if t.strip():
                yield b[:-6], t


def build_index():
    names, g13, g4, own4, exact = [], [], [], [], []
    for i, (b, t) in enumerate(eval_texts()):
        w = words(t); names.append(b)
        a13 = hgrams(w, 13); a4 = hgrams(w, 4)
        g13.append((a13, i)); g4.append((a4, i)); own4.append(len(a4)); exact.append(xxhash.xxh64_intdigest(norm_exact(t).encode()))
    G13 = np.concatenate([a for a, _ in g13]); I13 = np.concatenate([np.full(len(a), i, np.int32) for a, i in g13])
    u, c = np.unique(G13, return_counts=True)       # 13-grams in >= 5 eval items are boilerplate
    keep13 = np.sort(u[c < 5])
    G4 = np.concatenate([a for a, _ in g4]); I4 = np.concatenate([np.full(len(a), i, np.int32) for a, i in g4])
    u4, c4 = np.unique(G4, return_counts=True); generic = u4[c4 > 40]
    m = ~np.isin(G4, generic); G4, I4 = G4[m], I4[m]
    o = np.argsort(G4, kind="stable")
    np.savez(IDX, g13=keep13, g4=G4[o], i4=I4[o], own4=np.array(own4, np.int32), exact=np.unique(np.array(exact, np.uint64)),
             names=np.array(names), generic4=generic)
    print("ev2 index:", len(names), "items,", len(keep13), "13-grams,", len(G4), "4-gram postings,", len(generic), "generic 4-grams")


class Ev2:
    def __init__(self, path=IDX):
        z = np.load(path)
        self.g13, self.g4, self.i4, self.own4 = z["g13"], z["g4"], z["i4"], z["own4"]
        self.exact, self.names, self.generic = z["exact"], z["names"], z["generic4"]

    def hit13(self, text):
        g = hgrams(words(text), 13)
        if not len(g):
            return False
        p = np.searchsorted(self.g13, g); p[p >= len(self.g13)] = 0
        return bool((self.g13[p] == g).any())

    def paraphrase(self, question):
        """'' or the name of the eval set the question copies / paraphrases"""
        w = words(question)
        if len(w) < 9:
            e = np.uint64(xxhash.xxh64_intdigest(" ".join(w).encode()))
            p = np.searchsorted(self.exact, e)
            return "exact_short" if p < len(self.exact) and self.exact[p] == e else ""
        g = hgrams(w, 4)
        g = g[~np.isin(g, self.generic)]
        if len(g) < 6:
            return ""
        lo = np.searchsorted(self.g4, g, "left"); hi = np.searchsorted(self.g4, g, "right")
        sel = hi > lo
        if not sel.any():
            return ""
        ids = np.concatenate([self.i4[a:b] for a, b in zip(lo[sel], hi[sel])])
        cnt = np.bincount(ids)
        j = int(cnt.argmax()); shared = int(cnt[j])
        if shared >= 8 and (shared >= 0.5 * len(g) or shared >= 0.5 * max(1, self.own4[j])):
            return str(self.names[j])
        return ""


if __name__ == "__main__":
    build_index()
