"""Adapter: wikimedia/wikipedia 20231101.zh (6 parquet files; title,text,url,id) -> norm/zh/wikipedia_zh.
Only real articles: >=400 chars, not disambiguation/list-stub/redirect. meta.script by character-set check (hans/hant/mixed)."""
import sys, os, re, collections
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib"); sys.path.insert(0, "/opt/pretrain_next/data500b/sources/zh")
from normlib import ShardWriter
import zhq, pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
REPO = "wikimedia/wikipedia"; OUT = "/opt/pretrain_next/data500b/norm/zh/wikipedia_zh"; RAW = "/opt/pretrain_next/data500b/raw/zh/wikipedia_zh"
DISAMB = re.compile(r"(可以指|可指|可能指|可能是指|通常指|有以下几种含义|也可以指|可以是指)[:：]?\s*$|^.{0,60}(可以指|可指|可能指)")
def body_end(t):
    """char index where the trailing run of short unpunctuated lines (references/category tags/link lists) begins; text itself is NOT modified."""
    pos = len(t)
    for line in reversed(t.split("\n")):
        ls = line.strip()
        if not ls or (len(ls) < 32 and ls[-1] not in "。！？.!?”」）)"):
            pos -= len(line) + 1
        else:
            break
    return max(pos, 0)


for i in range(6):
    tag = f"zh_{i:05d}"
    if ShardWriter.is_done(OUT, tag): continue
    p = hf_hub_download(REPO, f"20231101.zh/train-{i:05d}-of-00006.parquet", repo_type="dataset", local_dir=RAW)
    w = ShardWriter(OUT, "wikipedia_zh", "zh", "cc-by-sa-3.0 / gfdl", REPO, "20231101.zh", "b04c8d1c", "articles >=400 chars, cjk>=0.6, not disambiguation, no mojibake", tag)
    cnt = collections.Counter()
    for b in pq.ParquetFile(p).iter_batches(batch_size=2000):
        for r in b.to_pylist():
            t = r["text"]; f = zhq.feats(t)
            if f["n"] < 400: cnt["short"] += 1; continue
            if f["cjk"] < 0.6: cnt["low_cjk"] += 1; continue
            if f["moji"]: cnt["mojibake"] += 1; continue
            if DISAMB.search(t[:200]) and f["n"] < 1500: cnt["disambig"] += 1; continue
            w.add(t, "zh", r["id"], r["url"], {"title": r["title"], "script": f["script"], "n_chars": f["n"], "n_chars_body": body_end(t), "empty_paren": len(re.findall(r"（[，、；;,\s]*）", t)), "conv_markup": "-{" in t, "n_lines": f["nlines"]}); cnt["kept"] += 1
    w.stats["rejected"] += sum(v for k, v in cnt.items() if k != "kept")
    w.close(); os.remove(p); print(tag, dict(cnt), flush=True)
