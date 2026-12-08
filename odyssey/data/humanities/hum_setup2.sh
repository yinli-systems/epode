#!/bin/bash
# hum_setup2.sh (FLAGSHIP pod; 2026-12-03 01:50Z): v2 of the humanities sources after the probe.
#  1 sources.py = backup (pre-humanities) + sources_humanities_append.py v2
#  2 ingest_hf.py: "join" option (re-join line-level / per-book records into documents before rendering)
#  3 calibrate FFW_UFW_MIN on one FineFineWeb philosophy file: 70th percentile of the Ultra-FineWeb EN score (keep ~30%), with samples
#  4 dry check of the joined sources (doc count / length on their first file)
set -u; cd /opt/fd1t/code; H=/opt/flag_setup/humanities; export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp HF_HUB_OFFLINE=0
until grep -q UFW_EN_OK $H/hum_get_ufw.out 2>/dev/null; do grep -q MISMATCH $H/hum_get_ufw.out 2>/dev/null && { echo "ufw copy failed"; exit 1; }; sleep 20; done
cp sources.py.bak_pre_humanities_20261203 sources.py && cat $H/sources_humanities_append.py >> sources.py && echo "sources v2 installed"
/opt/fd1t/venv/bin/python - <<'PY'
p = "/opt/fd1t/code/ingest_hf.py"; s = open(p).read()
if "def _joined(" not in s:
    s = s.replace("def job(a):", '''def _joined(c, it):
    """12-03 humanities: re-join records into documents: c["join"] = dict(key=field or None, marker=line or None, piece=fn(row)->str, maxchars)"""
    j = c["join"]; key, mk, mx = j.get("key"), j.get("marker"), j.get("maxchars", 20000); buf, cur, n = [], None, 0
    for r in it:
        piece = j["piece"](r)
        if not piece: continue
        k = r.get(key) if key else None
        if buf and ((key and k != cur) or (mk and piece == mk) or n >= mx):
            yield {"text": "\\n".join(buf)}; buf, n = [], 0
        cur = k; buf.append(piece); n += len(piece) + 1
    if buf: yield {"text": "\\n".join(buf)}


def job(a):''', 1)
    old = "    for r in rows(p):\n        t = doc_of(c, r)"
    assert old in s, "job loop pattern"
    s = s.replace(old, "    for r in (_joined(c, rows(p)) if c.get(\"join\") else rows(p)):\n        t = doc_of(c, r)", 1)
    open(p, "w").write(s); print("ingest_hf join patched")
else: print("join already patched")
PY
cd /opt/fd1t && /opt/fd1t/venv/bin/python - <<'PY'
import sys, json, re, itertools, statistics
sys.path.insert(0, "code")
from sources import S
import ufw_score
from huggingface_hub import hf_hub_download
p = hf_hub_download("m-a-p/FineFineWeb", "philosophy/philosophy_000137.jsonl", repo_type="dataset")
rs = [json.loads(l) for l in itertools.islice(open(p), 3000)]
sc = sorted((ufw_score.score(r["text"], "en"), r["text"][:110].replace("\n", " ")) for r in rs if (r.get("language_score") or 0) >= 0.8)
xs = [s for s, _ in sc]; q = lambda f: xs[int(f * (len(xs) - 1))]
print("ufw score p10 %.3f p30 %.3f p50 %.3f p70 %.3f p90 %.3f n=%d" % (q(.1), q(.3), q(.5), q(.7), q(.9), len(xs)))
T = round(q(.7), 3); print("FFW_UFW_MIN ->", T)
for s, t in sc[-3:]: print("  TOP %.3f %s" % (s, t))
for s, t in sc[int(.7 * len(sc)):int(.7 * len(sc)) + 2]: print("  AT_THRESHOLD %.3f %s" % (s, t))
for s, t in sc[:2]: print("  LOW %.3f %s" % (s, t))
src = open("code/sources.py").read(); src = re.sub(r"^FFW_UFW_MIN = .*$", f"FFW_UFW_MIN = {T}          # calibrated 2026-12-03 on philosophy_000137 (keep ~30%)", src, count=1, flags=re.M)
open("code/sources.py", "w").write(src); print("FFW_UFW_MIN written")
import os; os.remove(p)
import importlib, ingest_hf
for src_name in ("zh_classical_gujilab", "zh_classical_daizhige"):
    c = S[src_name]; fl = ingest_hf.files_of(src_name); rel = fl[-1][0] if src_name == "zh_classical_gujilab" else fl[0][0]
    fp = ingest_hf.fetch(src_name, rel); docs = [d["text"] for d in itertools.islice(ingest_hf._joined(c, ingest_hf.rows(fp)), 400)]
    L = [len(d) for d in docs]; print(src_name, rel, "docs", len(docs), "chars median", int(statistics.median(L)), "| sample:", docs[min(5, len(docs)-1)][:160].replace("\n", " / "))
    os.remove(fp)
PY
