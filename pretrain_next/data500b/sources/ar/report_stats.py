"""report_stats.py <norm src dirs...>: yield-vs-q curve, top domains by chars, tashkeel/tatweel/digit shares, fastText-lid dialect/other-language shares (sampled)."""
import sys, glob, collections, os, re
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib")
from normlib import read_shard
import fasttext
lid = fasttext.load_model("/opt/pretrain_next/data500b/work/ar_lid/model.bin")
def lang(x):
    r = lid.f.predict(re.sub(r"\s+", " ", x[:600]) + "\n", 1, 0.0, "strict"); return r[0][1].replace("__label__", "")
QS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
for d in sys.argv[1:]:
    cum = collections.Counter(); chars_q = collections.Counter(); dom = collections.Counter(); n = 0; tash = 0; tat = 0; dig_ar = 0; lids = collections.Counter(); ends = 0
    for fn in sorted(glob.glob(d + "/part-*.jsonl.zst")):
        for i, r in enumerate(read_shard(fn)):
            m = r.get("meta", {}); q = m.get("q", 1.0); L = len(r["text"]); n += 1
            for t in QS:
                if q >= t: cum[t] += 1; chars_q[t] += L
            dom[m.get("domain", "?")] += L; tash += m.get("tashkeel_word_frac", 0) > 0.05; tat += m.get("tatweel_frac", 0) > 0.001; dig_ar += m.get("digits_ar", 0) > 0; ends += bool(m.get("ends_ok"))
            if i % 50 == 0: lids[lang(r["text"])] += 1
    tot = sum(dom.values()); print("==", d, "docs", n, "chars", tot)
    print(" yield by q:", {t: (cum[t], round(chars_q[t] / 1e9, 3)) for t in QS})
    print(" share docs with >5% diacritised words", round(tash / max(1, n), 4), "tatweel>0.1%", round(tat / max(1, n), 4), "Arabic-Indic digits", round(dig_ar / max(1, n), 4), "ends with sentence punct", round(ends / max(1, n), 3))
    s = sum(lids.values()); print(" lid(sample)", {k: round(v / s, 3) for k, v in lids.most_common(12)})
    print(" top domains by chars:", [(k, round(v / tot, 4)) for k, v in dom.most_common(50)])
