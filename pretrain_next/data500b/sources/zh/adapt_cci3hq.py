"""Adapter: BAAI/CCI3-HQ (jsonl parts, fields id/text/score) -> norm/zh/cci3_hq. Run: adapt_cci3hq.py MIN_SCORE NPROC [part indices...]
Resumable (per-part .done), deletes each raw part after normalising. Trivial rejects come from zhq.reject_reason."""
import sys, os, json, collections, time
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib"); sys.path.insert(0, "/opt/pretrain_next/data500b/sources/zh")
from normlib import ShardWriter
import zhq
from multiprocessing import Pool
from huggingface_hub import hf_hub_download

REPO = "BAAI/CCI3-HQ"; OUT = "/opt/pretrain_next/data500b/norm/zh/cci3_hq"; RAW = "/opt/pretrain_next/data500b/raw/zh/cci3_hq"
MIN_SCORE = float(sys.argv[1]); ZQ_MIN = float(os.environ.get("ZQ_MIN", "0.75")); REV = "d6f3aa30"

def work(i):
    tag = f"part_{i:06d}"
    if ShardWriter.is_done(OUT, tag): return tag, None
    for attempt in range(4):
        try:
            p = hf_hub_download(REPO, f"data/{tag}.jsonl", repo_type="dataset", local_dir=RAW); break
        except Exception as e:
            time.sleep(5 * (attempt + 1)); p = None
    if p is None: return tag, "download_failed"
    w = ShardWriter(OUT, source="cci3_hq", group="zh", license="CCI3 terms (BAAI; card states none, gated auto)", repo=REPO, config="default", revision=REV,
                    selection=f"score>={MIN_SCORE} and zhq.zq>={ZQ_MIN} and zhq.reject_reason is None (cjk>=.7, halfwidth punct<=.1, ends with terminal punct, no repeats/boilerplate/marketing, >=300 chars)",
                    shard_tag=tag)
    cnt = collections.Counter()
    with open(p, "rb") as fh:
        for line in fh:
            r = json.loads(line); sc = float(r["score"])
            if sc < MIN_SCORE: cnt["low_score"] += 1; continue
            f = zhq.feats(r["text"]); rs = zhq.reject_reason(f)
            if rs: cnt[rs] += 1; continue
            zq = zhq.zq(r["text"])
            if zq < ZQ_MIN: cnt["low_zq"] += 1; continue
            w.add(r["text"], lang="zh", orig_id=r["id"], meta={"score": sc, "zq": round(zq, 3), "script": f["script"], "n_lines": f["nlines"], "halfw": round(f["halfw"], 3), "part": tag})
            cnt["kept"] += 1
    w.stats["rejected"] += sum(v for k, v in cnt.items() if k != "kept")
    w.close(); os.remove(p)
    json.dump(cnt, open(os.path.join(OUT, tag + ".rejects.json"), "w"))
    return tag, dict(cnt)

if __name__ == "__main__":
    nproc = int(sys.argv[2]); idx = [int(x) for x in sys.argv[3:]] or list(range(672))
    os.makedirs(OUT, exist_ok=True)
    with Pool(nproc) as pl:
        for tag, c in pl.imap_unordered(work, idx):
            print(time.strftime("%H:%M:%S"), tag, c, flush=True)
