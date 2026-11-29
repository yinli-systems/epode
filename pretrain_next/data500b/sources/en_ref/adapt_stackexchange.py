"""adapt_stackexchange.py -- HuggingFaceH4/stack-exchange-preferences (Stack Exchange dump, CC-BY-SA-4.0, scored answers) -> norm/en_ref/stackexchange.
Replaces common-pile/stackexchange_filtered (rejected after pilot reading: unlabeled comment threads fused with answers, no scores).
text = "Question:\n<q>\n\nAnswer (accepted, score N):\n<a>\n\n..." rendered from HTML by se_html.html_to_text; meta keeps site, qid, date, and per-answer
(score, selected, char span) so the pieces can be re-rendered; author names/ids are dropped.
Selection: non-meta sites; answers kept when score>=3 or (accepted and score>=1) [Stack Overflow (separate source `stackoverflow`, second pass after audit): score>=10 or (accepted and score>=5), question >= 200 chars], best 3 by
(accepted, score); question >=80 chars, each answer >=60 chars, document >=500 chars.
"""
import os, sys, re, time, argparse
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", "/opt/hf_home"); os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"
from multiprocessing import Pool
from normlib import ShardWriter
from se_html import html_to_text

REPO = "HuggingFaceH4/stack-exchange-preferences"
OUT = os.environ.get("NORM_OVERRIDE", "/opt/pretrain_next/data500b/norm/en_ref") + "/stackexchange"
OUT_SO = os.environ.get("NORM_OVERRIDE", "/opt/pretrain_next/data500b/norm/en_ref") + "/stackoverflow"
RAW = "/opt/pretrain_next/data500b/raw/en_ref/stackexchange"
SEL = __doc__.split("Selection:")[1].strip()


def render(row, so):
    q = html_to_text(row["question"])
    if len(q) < (200 if so else 80):
        return None
    keep = []
    for a in row["answers"] or []:
        s, sel = a["pm_score"], a["selected"]
        ok = (s >= 10 or (sel and s >= 5)) if so else (s >= 3 or (sel and s >= 1))
        if ok:
            keep.append(a)
    keep.sort(key=lambda a: (not a["selected"], -a["pm_score"]))
    parts, spans, pos = [], [], 0
    qt = "Question:\n" + q
    parts.append(qt); spans.append(["q", 0, len(qt)]); pos = len(qt)
    n = 0
    for a in keep[:3]:
        at = html_to_text(a["text"])
        if len(at) < 60:
            continue
        head = f"Answer ({'accepted, ' if a['selected'] else ''}score {a['pm_score']}):\n"
        seg = "\n\n" + head + at
        spans.append(["a", pos + 2, pos + len(seg), a["pm_score"], bool(a["selected"])]); pos += len(seg)
        parts.append(seg); n += 1
    if n == 0:
        return None
    t = "".join(parts)
    return (t, spans) if len(t) >= 500 else None


def work(unit):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    tag, site, files = unit
    if ShardWriter.is_done(OUT_SO if site.lower().startswith("stackoverflow") else OUT, tag):
        return tag, "skip"
    so = site.lower().startswith("stackoverflow")
    out = OUT_SO if so else OUT
    w = ShardWriter(out, "stackoverflow" if so else "stackexchange", "en_ref", "CC-BY-SA-4.0 (dataset card)", REPO, "", SEL, shard_tag=tag)
    for f in files:
        for attempt in range(4):
            try:
                p = hf_hub_download(REPO, f, repo_type="dataset", local_dir=RAW); break
            except Exception as e:
                print("download retry", f, repr(e)[:200], flush=True); time.sleep(10 * (attempt + 1))
        else:
            return tag, "FAILED download " + f
        pf = pq.ParquetFile(p)
        for rg in range(pf.num_row_groups):
            for row in pf.read_row_group(rg).to_pylist():
                r = render(row, so)
                if r is None:
                    w.reject(); continue
                t, spans = r
                url = (row.get("metadata") or [None])[0]
                w.add(t, "en", orig_id=f"{site}:{row['qid']}", url=url, meta={"site": site, "qid": row["qid"], "date": row["date"], "n_chars": len(t), "parts": spans})
        os.remove(p)
    return tag, w.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--sites", default=""); ap.add_argument("--only-so", action="store_true"); ap.add_argument("--no-so", action="store_true")
    a = ap.parse_args()
    from huggingface_hub import HfApi
    by = {}
    for s in HfApi().dataset_info(REPO).siblings:
        if s.rfilename.startswith("data/") and s.rfilename.endswith(".parquet"):
            site = s.rfilename.split("/")[1]
            if ".meta." in site or site.startswith("meta."):
                continue
            by.setdefault(site, []).append(s.rfilename)
    if a.sites:
        by = {k: v for k, v in by.items() if k in a.sites.split(",")}
    if a.only_so:
        by = {k: v for k, v in by.items() if k.lower().startswith("stackoverflow")}
    if a.no_so:
        by = {k: v for k, v in by.items() if not k.lower().startswith("stackoverflow")}
    units = []
    for site, fs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        fs.sort()
        if site.lower().startswith("stackoverflow"):
            units += [(f"so-{i:05d}", site, [f]) for i, f in enumerate(fs)]
        else:
            units.append((site, site, fs))
    print(time.strftime("%F %T"), "start", len(units), "units", flush=True)
    with Pool(a.workers) as pool:
        for tag, st in pool.imap_unordered(work, units):
            print(time.strftime("%F %T"), tag, st, flush=True)
    print("ALL DONE", flush=True)
