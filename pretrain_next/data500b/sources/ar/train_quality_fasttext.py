"""Train the Arabic web-quality fastText classifier (PU style) used as a SOURCE-LEVEL pre-selector for fineweb-2 / HPLT / 101B (group ar).
positives: Arabic Wikipedia articles (>=1500 chars), Hindawi books (random 1500-char windows), docs from reputable news / reference domains in fineweb-2.
negatives: random fineweb-2 documents + documents rejected by arlib (listing pages, kashida spam, repeated lines, tag lines ...).
Output: q_ar.bin.  Score = P(good) of the first 1500 characters (whitespace folded), via fasttext. Text is never modified in the corpus."""
import sys, os, re, random, glob, collections
import pyarrow.parquet as pq, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arlib, fasttext
random.seed(1)
GOOD_DOMS = """aljazeera.net ara.reuters.com radiosawa.com arabic.euronews.com alittihad.ae arabic.cnn.com iraqhurr.org albayan.ae alhurra.com al-ain.com alarabiya.net
swissinfo.ch bbc.com france24.com mc-doualiya.com dw.com news.un.org aawsat.com independentarabia.com alquds.co.uk alaraby.co.uk arabi21.com sasapost.com arageek.com noonpost.com
project-syndicate.org mayoclinic.org webteb.com nasainarabic.net alriyadh.com alwatan.com emaratalyoum.com al-jazirah.com ahram.org.eg almasryalyoum.com alghad.com addustour.com alayam.com
cnbcarabia.com skynewsarabia.com huffpostarabi.com globalvoices.org qantara.de elaph.com annahar.com aleqt.com okaz.com.sa alquds.com maannews.net arab48.com alwasat.ly""".split()
RAW = "/opt/pretrain_next/data500b/raw/ar"
def snip(x): return re.sub(r"\s+", " ", x[:1500])
dom_re = re.compile(r"https?://(?:www\.|m\.|ar\.)?([^/:]+)")
pos, neg = [], []
f = RAW + "/fw2/data/arb_Arab/train/000_00000.parquet"
pf = pq.ParquetFile(f)
for g in range(0, pf.num_row_groups, 6):
    t = pf.read_row_group(g, columns=["text", "url"]).to_pandas()
    for x, u in zip(t.text, t.url):
        if len(x) < 300: continue
        d = (dom_re.match(u or "") or [None, ""])[1]
        rr = arlib.reject_reason(arlib.features(x[:20000]), u)
        if rr: neg.append(snip(x)); continue
        if any(d == g_ or d.endswith("." + g_) for g_ in GOOD_DOMS) and random.random() < 0.5: pos.append(snip(x))
        if random.random() < 0.25: neg.append(snip(x))
print("fw2 pos", len(pos), "neg", len(neg), flush=True)
npos_web = len(pos)
for fn in sorted(glob.glob(RAW + "/wiki/20231101.ar/*.parquet")):
    t = pq.read_table(fn, columns=["title", "text"]).to_pandas()
    for ti, x in zip(t.title, t.text):
        if len(x) >= 1500 and not re.match(r"(قائمة|ملحق)", ti) and "MDWiki" not in x and random.random() < 0.25: pos.append(snip(x))
print("with wiki", len(pos), flush=True)
for fn in sorted(glob.glob(RAW + "/obooks/data/books/*.parquet")):
    for x in pq.read_table(fn, columns=["text_raw"]).column(0).to_pylist():
        for _ in range(20):
            i = random.randrange(0, max(1, len(x) - 1500)); pos.append(snip(x[i:i + 1500]))
print("with books", len(pos), flush=True)
random.shuffle(pos); random.shuffle(neg)
n = min(len(pos), 150000)
rows = [("__label__good " + s) for s in pos[:n]] + [("__label__other " + s) for s in neg]
random.shuffle(rows)
hold = rows[:20000]; train = rows[20000:]
open("/tmp/q_train.txt", "w").write("\n".join(train)); open("/tmp/q_hold.txt", "w").write("\n".join(hold))
m = fasttext.train_supervised("/tmp/q_train.txt", lr=0.1, epoch=5, wordNgrams=2, dim=64, minCount=5, bucket=2000000, thread=24, verbose=1)
print("holdout", m.test("/tmp/q_hold.txt"))
m.save_model(os.path.dirname(os.path.abspath(__file__)) + "/q_ar.bin")
