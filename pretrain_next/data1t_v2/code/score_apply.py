#!/usr/bin/env python3
"""score_apply.py - decon/text shards -> scored/<g>/<s>/ : drop global dups (dedup/keep masks), add classifier score qs (0-9) + rule flags.

  score_apply.py run  --models clf --procs 32 [--groups zh,math]      (resumable: .sdone per shard)
  score_apply.py curve [--groups ...]                                  -> scored/YIELD_CURVES.tsv (source, threshold, docs, bytes, est tok17)
Rules (from reading audits r1, applied before the threshold, reason counted in .stats.json):
  code: only programming-language files (Markdown / text / reStructuredText / HTML docs kept only if qs>=7 later, flagged docs_lang);
        stack-edu int_score >= 3 (dataset edu score; cheap prefilter, classifier decides the rest); PII placeholders (<EMAIL_ADDRESS>, [FAKER]) dropped.
  wiki_*: articles < 600 chars (bot stubs) dropped; -{zh-hans:...}- conversion markup stripped; disambiguation / list pages dropped.
  all: literal special-token strings were already removed by filter_docs; documents must not be empty after rules.
Token estimate = bytes / bytes-per-token (tok17, measured per group; refined by tokcount on final text).
"""
import argparse, glob, io, json, os, re, sys, time, collections, multiprocessing as mp
import numpy as np
R = "/opt/fd1t"
BPT = dict(en_web=4.6, en_ref=4.14, math=3.6, code=3.63, zh=3.95, chat=4.2, synth=3.8)  # tok17 measured 2026-11-30 (bpt_tok17.py; en_web pending)
DOC_LANGS = {"markdown", "text", "restructuredtext", "html", "unknown", "asciidoc", "org", "tex", "json", "yaml", "xml", "csv"}
PII = re.compile(r"<(EMAIL_ADDRESS|PHONE_NUMBER|NAME|ADDRESS|IP_ADDRESS)>|\[FAKER\]")
ZHCONV = re.compile(r"-\{(?:[^{}]*?zh-hans:([^;{}]*);?[^{}]*?|([^{}:;]*))\}-")
WIKI_BAD = re.compile(r"(消歧义|disambiguation|^List of |列表$)", re.I | re.M)


def key_of(g, lang):
    if g == "code" or str(lang).startswith("code"): return "code"
    if g == "math": return "math"
    if g == "zh" or lang == "zh": return "zh"
    return "en"


def rules(rec, g, s):
    t = rec["text"]; meta = rec.get("meta") or {}
    if g == "code":
        lang = str(rec.get("lang", "")).split(":", 1)[-1]
        if PII.search(t): return None, "pii_placeholder"
        if s == "stackv2_edu" and (meta.get("int_score") or 0) < 3: return None, "edu_score_lt3"
        if lang in DOC_LANGS: rec.setdefault("qf", {})["docs_lang"] = True
    if s.startswith("wiki_"):
        if s == "wiki_zh": t = ZHCONV.sub(lambda m: m.group(1) or m.group(2) or "", t)
        if len(t) < 600: return None, "wiki_stub"
        if WIKI_BAD.search(t[:200]): return None, "wiki_list_disambig"
        rec["text"] = t
    return rec, None


def feats(t):
    import unicodedata
    CJK = re.compile('([㐀-鿿豈-﫿　-〿＀-￯])')
    t = unicodedata.normalize('NFKC', t).lower(); t = t[:3000] + ' ' + t[-600:]
    return ' '.join(CJK.sub(r' \1 ', t).split())


M = {}
def model(models, key):
    if key not in M:
        import fasttext
        M[key] = fasttext.load_model(f"{models}/{key}.bin")
    return M[key]


def shard(a):
    path, models = a
    g, s = path.split("/")[-3:-1]; out = f"{R}/scored/{g}/{s}/{os.path.basename(path)}"
    if os.path.exists(out + ".sdone"): return out, "skip"
    kf = f"{R}/dedup/keep/{g}__{s}__{os.path.basename(path)}.npz"
    if not os.path.exists(kf): return out, "no_keep_mask"
    keep = np.load(kf)["keep"]; cl = np.load(kf)["cluster"]
    import zstandard as zstd
    os.makedirs(os.path.dirname(out), exist_ok=True)
    st = collections.Counter(); hist = collections.Counter()
    fh = open(out + ".tmp", "wb"); zw = zstd.ZstdCompressor(level=6, threads=1).stream_writer(fh)
    for i, l in enumerate(io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(path, "rb")), encoding="utf-8")):
        st["in"] += 1
        if not keep[i]: st["dup"] += 1; continue
        rec = json.loads(l); rec, why = rules(rec, g, s)
        if why: st[why] += 1; continue
        k = key_of(g, rec.get("lang"))
        ls, ps = model(models, k).predict(feats(rec["text"]).replace("\n", " "), k=10)
        q = sum(int(x[9:]) * p for x, p in zip(ls, ps)) / max(1e-9, sum(ps))
        rec.setdefault("qf", {}).update(qs=round(q, 3), qs_key=k, dup_cluster=int(cl[i]))
        b = len(rec["text"].encode()); hist[(int(q * 2) / 2)] += b; st["kept"] += 1; st["kept_bytes"] += b
        zw.write((json.dumps(rec, ensure_ascii=False) + "\n").encode())
    zw.close(); fh.close(); os.replace(out + ".tmp", out)
    json.dump(dict(stats=st, qs_bytes_hist={str(k): v for k, v in sorted(hist.items())}), open(out + ".stats.json", "w"))
    open(out + ".sdone", "w").write("ok\n")
    return out, st["kept"]


def curve(groups):
    rows = collections.defaultdict(lambda: collections.Counter()); stats = collections.defaultdict(collections.Counter)
    for f in glob.glob(f"{R}/scored/*/*/*.stats.json"):
        g, s = f.split("/")[-3:-1]
        if groups and g not in groups: continue
        d = json.load(open(f)); stats[(g, s)].update(d["stats"])
        for k, v in d["qs_bytes_hist"].items(): rows[(g, s)][float(k)] += v
    with open(f"{R}/scored/YIELD_CURVES.tsv", "w") as fo:
        fo.write("group\tsource\tqs_ge\tbytes\test_tok17_B\tdocs_in\tdup\trule_drops\n")
        for (g, s), h in sorted(rows.items()):
            st = stats[(g, s)]; rd = sum(v for k, v in st.items() if k not in ("in", "dup", "kept", "kept_bytes"))
            for th in [x / 2 for x in range(0, 19)]:
                b = sum(v for k, v in h.items() if k >= th)
                fo.write(f"{g}\t{s}\t{th}\t{b}\t{b / BPT.get(g, 4.2) / 1e9:.3f}\t{st['in']}\t{st['dup']}\t{rd}\n")
    print(open(f"{R}/scored/YIELD_CURVES.tsv").read()[:4000])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--models", default=f"{R}/clf")
    ap.add_argument("--procs", type=int, default=32); ap.add_argument("--groups", default="")
    a = ap.parse_args(); groups = a.groups.split(",") if a.groups else None
    if a.cmd == "curve": curve(groups); sys.exit()
    jobs = [(p, a.models) for p in sorted(glob.glob(f"{R}/decon/text/*/*/part-*.jsonl.zst"))
            if os.path.exists(p + ".cdone") and (not groups or p.split("/")[-3] in groups)]
    print("jobs", len(jobs), flush=True)
    with mp.get_context("fork").Pool(a.procs) as pool:
        for i, (o, n) in enumerate(pool.imap_unordered(shard, jobs)):
            if i % 20 == 0 or i == len(jobs) - 1: print(time.strftime("%H:%M:%S"), i + 1, len(jobs), o, n, flush=True)
    print("SCORE_DONE", flush=True)
