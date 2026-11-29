"""Arabic Wikipedia (wikimedia/wikipedia 20231101.ar) -> norm/ar/wikipedia_ar. Real articles only (DATA_SPEC runbook ar).
Selection: >= 1500 chars; no list pages; no bot/template stubs (frame of the first sentence repeated >= 100 times); no MDWiki machine translations.
Text is kept exactly as published (it ends with the reference / category-name tail of the dump; recorded in meta)."""
import glob, re, sys, collections, os
import pyarrow.parquet as pq
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normlib import ShardWriter
import arlib

OUT = "/opt/pretrain_next/data500b/norm/ar/wikipedia_ar"
RAW = "/opt/pretrain_next/data500b/raw/ar/wiki/20231101.ar"
REV = "wikimedia/wikipedia@b04c8d1c (20231101.ar)"
rows = []
for f in sorted(glob.glob(RAW + "/*.parquet")):
    t = pq.read_table(f).to_pandas()
    rows += list(zip(t.id, t.title, t.url, t.text))
def frame(title, text):
    s = re.split(r"[.\n]", text.strip(), 1)[0][:300]
    tw = set(title.split())
    w = [x for x in s.split() if x not in tw]
    return " ".join(w[:6])
fr = collections.Counter(frame(ti, tx) for _, ti, _, tx in rows if len(tx) >= 300)
if ShardWriter.is_done(OUT, "all"):
    sys.exit("done")
w = ShardWriter(OUT, source="wikipedia_ar", group="ar", license="CC-BY-SA-3.0 + GFDL (wikimedia/wikipedia card)", repo="wikimedia/wikipedia",
                config="20231101.ar", revision="b04c8d1c", shard_tag="all",
                selection=">=1500 chars; title not قائمة/ملحق/تصنيف/بوابة; no 'Translated from MDWiki'; first-sentence frame (6 words after title) occurring <100 times; arlib.reject_reason; no normalisation")
why = collections.Counter()
for id_, title, url, text in rows:
    if len(text) < 1500: why["short"] += 1; continue
    if re.match(r"(قائمة|ملحق|تصنيف|بوابة|قالب)", title): why["list_page"] += 1; continue
    if "Translated from MDWiki" in text: why["mdwiki_mt"] += 1; continue
    if fr[frame(title, text)] >= 100: why["template_stub"] += 1; continue
    f = arlib.features(text); rr = arlib.reject_reason(f, check_url=False, min_chars=1500)
    if rr: why[rr] += 1; continue
    w.add(text, "ar", orig_id=id_, url=url, meta=dict(title=title, register="msa", **f))
print(dict(why)); w.close(); print(w.stats)
