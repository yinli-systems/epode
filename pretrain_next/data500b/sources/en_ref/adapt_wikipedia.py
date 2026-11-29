"""adapt_wikipedia.py -- wikimedia/wikipedia 20231101.en (newest English dump on the Hub) -> norm/en_ref/wikipedia.
Usage: adapt_wikipedia.py [--workers 6] [--limit-shards N]
Selection: drop list/index/outline/disambiguation titles; trim trailing reference/category residue (recorded in meta.trimmed);
keep only articles with >= 1200 chars after trimming and >= 700 chars in long prose lines; digit share < 0.25.
"""
import os, sys, re, json, time, argparse
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib")
os.environ.setdefault("HF_HOME", "/opt/hf_home"); os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"
from multiprocessing import Pool
from normlib import ShardWriter

REPO, DUMP = "wikimedia/wikipedia", "20231101.en"
OUT = os.environ.get("NORM_OVERRIDE", "/opt/pretrain_next/data500b/norm/en_ref") + "/wikipedia"
RAW = "/opt/pretrain_next/data500b/raw/en_ref/wikipedia"
SEL = ("title not List/Lists/Index/Outline/Timeline/Glossary-of or (disambiguation); trailing References/External links/See also/"
       "category residue trimmed when it holds no prose; >=1200 chars after trim and >=700 chars (>=65% of the text) in prose lines (>=100 chars) after dropping trailing list/heading/short-line blocks; digit share<0.25; not ending in : , ;; template-hole density < 0.6 per 1000 chars")
BAD_TITLE = re.compile(r"^(List|Lists|Index|Outline|Timeline|Glossary|Bibliography|Chronology|Comparison) of |\(disambiguation\)$|^Wikipedia:|^Category:")
TRAILER = {"references", "external links", "see also", "further reading", "notes", "footnotes", "sources", "bibliography", "citations",
           "notes and references", "references and notes", "works cited", "selected bibliography", "gallery", "images", "publications",
           "discography", "filmography", "external link", "references and sources", "sources and references"}
STOP = (" the ", " of ", " and ", " in ", " was ", " is ", " to ", " a ")


# template residue: the dump drops templates/math/units, leaving holes such as "measure  and", "was an  of", "weighs ." , "(; "
HOLE = re.compile(r"[a-z,)] {2,}[a-z(]|\s\.(?=\s|$)|\(\s*[;,:]?\s*\)|\(\s*;|\b(?:of|is|to|by|as|at) {2,}[,.]")


def prose_line(l):
    if len(l) < 150:
        return False
    low = " " + l.lower() + " "
    return sum(low.count(w) for w in STOP) >= 4


def trim(text):
    lines = text.split("\n")
    # 1) earliest trailer heading with no prose after it
    idx = [i for i, l in enumerate(lines) if l.strip().lower() in TRAILER]
    cut = None
    for i in idx:
        if not any(prose_line(l) for l in lines[i + 1:]):
            cut = i
            break
    if cut is not None:
        lines = lines[:cut]
    # 2) strip trailing short unpunctuated lines (category names, dangling headings)
    while lines and (not lines[-1].strip() or (len(lines[-1].strip()) < 60 and not lines[-1].rstrip().endswith((".", "!", "?", '"', ")", "]")))):
        lines.pop()
    # 3) a final heading-like line left right after trimming (e.g. "Winners") is already handled by 2)
    return "\n".join(lines).strip("\n")


def tail_prune(t):
    """drop trailing blocks that are headings or list-like (track listings, credits, filmographies, schedules)"""
    blocks = t.split("\n\n")
    while len(blocks) > 1:
        ls = [l for l in blocks[-1].strip("\n").split("\n") if l.strip()]
        if not ls:
            blocks.pop(); continue
        short = sum(1 for l in ls if len(l) < 70 and not l.rstrip().endswith((".", "!", "?")))
        if (len(ls) == 1 and len(ls[0]) < 60 and not ls[0].rstrip().endswith((".", "!", "?", '"', ")"))) or (len(ls) >= 3 and short / len(ls) >= 0.6):
            blocks.pop(); continue
        if len(ls) >= 2 and max(len(l) for l in ls) < 100:
            blocks.pop(); continue                      # multi-line block of short lines: honours / sources / track notes / bibliography residue
        break
    return "\n\n".join(blocks).rstrip()


def select(row):
    title, text = row["title"], row["text"]
    if BAD_TITLE.search(title) or len(text) < 1200:
        return None
    t = tail_prune(trim(text))
    if len(t) < 1200:
        return None
    long_chars = sum(len(l) for l in t.split("\n") if len(l) >= 100)
    if long_chars < 700 or long_chars / len(t) < 0.65:
        return None                                    # list/table-dominated article (pilot: <0.65 reads as discography/filmography/stub-list, C grade)
    if sum(c.isdigit() for c in t) / len(t) >= 0.25:
        return None
    if t.rstrip()[-1] in ":,;" or len(HOLE.findall(t)) / len(t) * 1000 >= 0.6:
        return None                                    # dangling end (dropped block quote) / template holes (pilot: density>=0.6 reads as damaged)
    return t, len(text) - len(t)


def work(shard):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    tag = shard.split("/")[-1].replace(".parquet", "")
    if ShardWriter.is_done(OUT, tag):
        return tag, "skip"
    for attempt in range(4):
        try:
            p = hf_hub_download(REPO, shard, repo_type="dataset", local_dir=RAW)
            break
        except Exception as e:
            print("download retry", shard, repr(e)[:200], flush=True); time.sleep(10 * (attempt + 1))
    else:
        return tag, "FAILED download"
    w = ShardWriter(OUT, "wikipedia", "en_ref", "CC-BY-SA-4.0 / GFDL (wikimedia/wikipedia card)", REPO, DUMP, SEL, shard_tag=tag)
    pf = pq.ParquetFile(p)
    for rg in range(pf.num_row_groups):
        for row in pf.read_row_group(rg).to_pylist():
            r = select(row)
            if r is None:
                w.reject(); continue
            t, trimmed = r
            meta = {"title": row["title"], "n_chars": len(t), "dump": DUMP}
            if trimmed:
                meta["trimmed"] = trimmed
            w.add(t, "en", orig_id=row["id"], url=row["url"], meta=meta)
    st = w.close()
    os.remove(p)
    return tag, st


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--limit-shards", type=int, default=0)
    a = ap.parse_args()
    from huggingface_hub import HfApi
    files = sorted(s.rfilename for s in HfApi().dataset_info(REPO).siblings if s.rfilename.startswith(DUMP + "/") and s.rfilename.endswith(".parquet"))
    if a.limit_shards:
        files = files[:a.limit_shards]
    print(time.strftime("%F %T"), "start", len(files), "shards", flush=True)
    with Pool(a.workers) as pool:
        for tag, st in pool.imap_unordered(work, files):
            print(time.strftime("%F %T"), tag, st, flush=True)
    print("ALL DONE", flush=True)
