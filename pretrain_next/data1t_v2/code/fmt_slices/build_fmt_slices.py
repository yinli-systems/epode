"""build_fmt_slices.py - one worker of the fmt_follow / concise_reason build.

usage: build_fmt_slices.py --worker I --nworkers W --fmt-gen-tokens T1 --cr-gen-tokens T2 [--out DIR] [--no-hf] [--max-hf N]
  * HF / pool Items (/opt/fd1t/synth/_work/items/*.jsonl.zst) with crc32(id) % W == I, each used once (one slice, one sample);
  * then programmatic Items (gen_math / gen_logic / gen_codetable) until this worker has T1 / T2 generated tokens per slice.
Per Item: contract validation, exact question dedup, ev2 paraphrase check; per sample: all fmt_sample hard filters, ev2 13-gram check.
Output: OUT/<slice>/w<I>-<part>.jsonl.zst records {id, text, source, group, lang, license, meta{messages?, ...}, qf{h64}}
        + OUT/stats/w<I>.json (every drop reason, families, templates, tasks, tokens).
"""
import fmt_env  # noqa: F401
import argparse, collections, glob, hashlib, io, json, os, random, re, time, zlib
import numpy as np
import xxhash
import zstandard as zstd
import fmt_item
import fmt_sample as FS
from decon_ev2 import Ev2
import gen_math, gen_logic, gen_codetable

ITEMS = "/opt/fd1t/synth/_work/items"
MODS = [(gen_math, 0.40), (gen_logic, 0.35), (gen_codetable, 0.25)]
ZH_GEN = 0.55            # zh share of programmatic items (HF sources are mostly English)
HF_B = 0.5               # share of HF items with a derivation that go to concise_reason


def h64(s):
    return hashlib.blake2b(re.sub(r"\s+", " ", s.lower()).strip().encode(), digest_size=8).hexdigest()


_A = np.random.RandomState(7).randint(1, 2**62, size=64, dtype=np.int64).astype(np.uint64) | np.uint64(1)
_B = np.random.RandomState(8).randint(1, 2**62, size=64, dtype=np.int64).astype(np.uint64)


def qsig(q):
    """64-value MinHash of the item question (word 3-grams; CJK: character 4-grams) for cross-sample near-dup detection"""
    t = re.sub(r"\s+", " ", q.lower())
    if len(re.findall(r"[\u4e00-\u9fff]", t)) > len(t) * 0.3:
        toks = [c for c in t if not c.isspace()]; n = 4
    else:
        toks = re.findall(r"\w+", t); n = 3
    sh = {" ".join(toks[i:i + n]) for i in range(max(1, len(toks) - n + 1))}
    h = np.fromiter((xxhash.xxh64_intdigest(x.encode()) for x in sh), np.uint64, len(sh))
    with np.errstate(over="ignore"):
        v = (h[None, :] * _A[:, None] + _B[:, None]) >> np.uint64(32)
    return v.min(axis=1).astype(np.uint32)


def chat_text(msgs):
    return "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in msgs)


def count_tokens(s):
    if "messages" in s:
        tot = 1; rep = 0
        for m in s["messages"]:
            n = FS.ntok("\n" + m["content"].strip()); tot += 1 + n + (m["role"] == "assistant"); rep += n if m["role"] == "assistant" else 0
        return tot, rep
    return 1 + FS.ntok(s["text"]), 0


class Writer:
    def __init__(self, out, slice_name, wid):
        self.d = f"{out}/{slice_name}"; os.makedirs(self.d, exist_ok=True); self.wid = wid; self.part = 0; self.n = 0; self.fh = None; self.sigs = []
        self._open()

    def _open(self):
        self.path = f"{self.d}/w{self.wid:02d}-{self.part:03d}.jsonl.zst"
        self.fh = open(self.path + ".tmp", "wb"); self.w = zstd.ZstdCompressor(level=6).stream_writer(self.fh)

    def write(self, rec, sig):
        self.w.write((json.dumps(rec, ensure_ascii=False) + "\n").encode()); self.n += 1; self.sigs.append(sig)
        if self.n >= 50000:
            self.close(); self.part += 1; self.n = 0; self._open()

    def close(self):
        self.w.close(); self.fh.close()
        if self.n:
            np.save(self.path[:-10] + ".qsig.npy", np.stack(self.sigs)); os.replace(self.path + ".tmp", self.path)
        else: os.remove(self.path + ".tmp")
        self.sigs = []


def hf_items(wid, W, max_n, only=""):
    k = 0
    for f in sorted(glob.glob(f"{ITEMS}/*.jsonl.zst")):
        if only and os.path.basename(f).split(".")[0] not in only.split(","): continue
        for l in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf-8"):
            it = json.loads(l)
            if not only and zlib.crc32(it["id"].encode()) % W != wid: continue
            yield it; k += 1
            if max_n and k >= max_n: return


def gen_registry():
    reg = []
    for mod, share in MODS:
        tot = sum(v["weight"] for v in mod.GENERATORS.values())
        for name, v in mod.GENERATORS.items():
            reg.append((name, v, share * v["weight"] / tot))
    return reg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, required=True); ap.add_argument("--nworkers", type=int, required=True)
    ap.add_argument("--fmt-gen-tokens", type=float, default=0); ap.add_argument("--cr-gen-tokens", type=float, default=0)
    ap.add_argument("--out", default="/opt/fd1t/synth/_work/raw"); ap.add_argument("--no-hf", action="store_true"); ap.add_argument("--max-hf", type=int, default=0)
    ap.add_argument("--only-src", default="", help="patch run: only these HF item files (comma list), every item, no generated items")
    a = ap.parse_args(); wid = a.worker
    rng = random.Random(1000003 * (wid + 1) + 20261201)
    ev = Ev2(); os.makedirs(f"{a.out}/stats", exist_ok=True)
    W = {s: Writer(a.out, s, wid) for s in ("fmt_follow", "concise_reason")}
    st = collections.Counter(); fam = collections.Counter(); tmpl = collections.Counter(); task = collections.Counter(); tok = collections.Counter()
    seen = set(); partner = {}; t0 = time.time()

    def emit(it, slice_name, gen):
        bad = fmt_item.validate(it)
        if bad:
            st[f"drop:{slice_name}:invalid_item:{bad}"] += 1; return False
        hq = h64(it["question"] + json.dumps(it.get("choices"), ensure_ascii=False))
        if hq in seen:
            st[f"drop:{slice_name}:dup_question"] += 1; return False
        seen.add(hq)
        p = ev.paraphrase(it["question"])
        if p:
            st[f"drop:{slice_name}:ev2_paraphrase:{p}"] += 1; return False
        s, why = FS.make_sample(it, slice_name, rng, partner=partner.get(it["lang"]))
        partner[it["lang"]] = it
        st[f"tried:{slice_name}"] += 1
        if not s:
            st[f"drop:{slice_name}:{why}"] += 1; return False
        text = chat_text(s["messages"]) if "messages" in s else s["text"]
        if ev.hit13(text):
            st[f"drop:{slice_name}:ev2_13gram"] += 1; return False
        n, nr = count_tokens(s)
        info = s["info"]
        meta = dict(slice=slice_name, task=it["task"], item_family=it["family"], item_id=it.get("id"), item_src=it["source"], gen=gen,
                    difficulty=it.get("difficulty"), n_tok=n, n_tok_reply=nr, checks=s["checks"], **info)
        if "messages" in s: meta["messages"] = s["messages"]
        rid = f"{slice_name}:w{wid}:{hashlib.sha1((hq + text[:200]).encode()).hexdigest()[:16]}"
        W[slice_name].write(dict(id=rid, text=text, source=slice_name, group="synth", lang=it["lang"], license=it["license"], meta=meta, qf=dict(h64=hq)), qsig(it["question"] + " " + " ".join(map(str, it.get("choices") or []))))
        k = f"{slice_name}:{it['lang']}"
        st[f"kept:{slice_name}"] += 1; tok[k] += n; tok[k + ":reply"] += nr; tok[f"{slice_name}:{'gen' if gen else 'hf'}"] += n
        fam[f"{slice_name}:{info['fam']}"] += 1; task[f"{slice_name}:{it['task']}:{it['lang']}"] += 1
        for t in info["tmpl"]: tmpl[f"{slice_name}:{t}"] += 1
        st[f"{slice_name}:variant:{info['variant']}"] += 1; st[f"{slice_name}:turns:{info['turns']}"] += 1
        if info.get("budget"): st[f"{slice_name}:budget:{info['budget']}"] += 1
        return True

    def dump(final=False):
        json.dump(dict(stats=st, families=fam, templates=tmpl, tasks=task, tokens=tok, secs=time.time() - t0, final=final),
                  open(f"{a.out}/stats/w{wid:02d}.json", "w"), indent=0)

    if not a.no_hf:
        for i, it in enumerate(hf_items(wid, a.nworkers, a.max_hf, a.only_src)):
            elig_b = bool(it.get("steps") or it.get("rationale"))
            sl = "concise_reason" if elig_b and rng.random() < HF_B else "fmt_follow"
            if not emit(it, sl, False) and sl == "concise_reason":
                st["hf_b_fallback_to_a"] += 1
            if i % 20000 == 0: dump()
    reg = gen_registry(); names = [r[0] for r in reg]; ws = [r[2] for r in reg]
    want = {"fmt_follow": a.fmt_gen_tokens, "concise_reason": a.cr_gen_tokens}; n_it = 0
    while not a.only_src and any(tok[f"{s}:gen"] < want[s] for s in want):
        sl = "concise_reason" if tok["concise_reason:gen"] / max(1, want["concise_reason"]) < tok["fmt_follow:gen"] / max(1, want["fmt_follow"]) else "fmt_follow"
        if want[sl] <= 0: sl = "fmt_follow" if sl == "concise_reason" else "concise_reason"
        j = rng.choices(range(len(reg)), ws)[0]; name, g, _ = reg[j]
        lang = "zh" if ("zh" in g["langs"] and (rng.random() < ZH_GEN or "en" not in g["langs"])) else "en"
        try:
            it = g["fn"](rng, lang)
        except Exception as e:  # noqa
            st[f"gen_error:{name}:{type(e).__name__}"] += 1; continue
        if not it:
            st["gen_none"] += 1; continue
        it["id"] = f"gen:w{wid}:{n_it}"; n_it += 1
        emit(it, sl, True)
        if n_it % 20000 == 0: dump()
    for w in W.values(): w.close()
    dump(True); print("DONE", wid, dict(tok), flush=True)


if __name__ == "__main__":
    main()
