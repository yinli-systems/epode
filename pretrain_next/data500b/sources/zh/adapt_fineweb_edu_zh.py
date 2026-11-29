"""Adapter: opencsg/chinese-fineweb-edu-v2.1 (parquet text,score,source in folders 4_5 / 3_4 / 2_3) -> norm/zh/fineweb_edu_zh.
Usage: adapt_fineweb_edu_zh.py FOLDER MIN_SCORE NPROC GROUP_SIZE [group indices...]; each group of GROUP_SIZE consecutive files -> one shard tag.
Sources whose punctuation is half-width (Map-CC, WuDao, IndustryCorpus2) are dropped by zhq.reject_reason('halfwidth_punct')."""
import sys, os, json, collections, time
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib"); sys.path.insert(0, "/opt/pretrain_next/data500b/sources/zh")
from normlib import ShardWriter
import zhq, pyarrow.parquet as pq
from multiprocessing import Pool
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import hf_hub_download
REPO = "opencsg/chinese-fineweb-edu-v2.1"; REV = "a5b574ef"; OUT = "/opt/pretrain_next/data500b/norm/zh/fineweb_edu_zh"; RAW = "/opt/pretrain_next/data500b/raw/zh/fineweb_edu_zh"
ZQ_MIN = float(os.environ.get("ZQ_MIN", "0.75"))
FOLDER, MIN_SCORE, NPROC, GS = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
NFILES = {"4_5": 9745, "3_4": 9767, "2_3": 9767}[FOLDER]

def dl(i):
    for a in range(4):
        try: return hf_hub_download(REPO, f"{FOLDER}/{i:06d}.parquet", repo_type="dataset", local_dir=RAW)
        except Exception: time.sleep(3 * (a + 1))
    return None

def work(g):
    tag = f"{FOLDER}_g{g:04d}"
    if ShardWriter.is_done(OUT, tag): return tag, None
    ids = list(range(g * GS, min(NFILES, (g + 1) * GS)))
    with ThreadPoolExecutor(4) as ex: paths = list(ex.map(dl, ids))
    w = ShardWriter(OUT, "fineweb_edu_zh", "zh", "apache-2.0 + OpenCSG community licence", REPO, FOLDER, REV,
                    f"folder {FOLDER}, score>={MIN_SCORE}, zhq.zq>={ZQ_MIN}, zhq.reject_reason is None", tag)
    cnt = collections.Counter()
    for p in paths:
        if p is None: cnt["download_failed"] += 1; continue
        for b in pq.ParquetFile(p).iter_batches(batch_size=1000):
            for r in b.to_pylist():
                if r["score"] < MIN_SCORE: cnt["low_score"] += 1; continue
                f = zhq.feats(r["text"]); rs = zhq.reject_reason(f)
                if rs: cnt[rs + ":" + r["source"]] += 1; continue
                zq = zhq.zq(r["text"])
                if zq < ZQ_MIN: cnt["low_zq"] += 1; continue
                w.add(r["text"], "zh", None, None, {"score": round(r["score"], 4), "zq": round(zq, 3), "orig_source": r["source"], "folder": FOLDER, "script": f["script"], "n_lines": f["nlines"]}); cnt["kept"] += 1
        os.remove(p)
    w.stats["rejected"] += sum(v for k, v in cnt.items() if k != "kept")
    w.close(); json.dump(cnt, open(os.path.join(OUT, tag + ".rejects.json"), "w"))
    return tag, dict(cnt)

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    groups = [int(x) for x in sys.argv[5:]] or list(range((NFILES + GS - 1) // GS))
    with Pool(NPROC) as pl:
        for tag, c in pl.imap_unordered(work, groups): print(time.strftime("%H:%M:%S"), tag, c, flush=True)
