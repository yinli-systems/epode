"""Adapter: BAAI/CCI4.0-M2-Base-v1 Chinese dirs zh_cc-* (jsonl: text + metadata{source,loss,quality{roberta_qwen,roberta_deepseek,fasttext..},domain,toxicity})
-> norm/zh/cci4_zh. Usage: adapt_cci4_zh.py DIR MIN_QWEN MIN_DS NPROC [file indices...]. Keeps all metadata. One shard tag per input file; raw deleted after.
Sources whose punctuation is half-width etc. drop through zhq.reject_reason. toxicity>0.3 dropped."""
import sys, os, json, collections, time
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib"); sys.path.insert(0, "/opt/pretrain_next/data500b/sources/zh")
from normlib import ShardWriter
import zhq
from multiprocessing import Pool
from huggingface_hub import hf_hub_download, HfApi
REPO = "BAAI/CCI4.0-M2-Base-v1"; OUT = "/opt/pretrain_next/data500b/norm/zh/cci4_zh"; RAW = "/opt/pretrain_next/data500b/raw/zh/cci4_zh"
D, MINQ, MIND, NPROC = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])

def work(fn):
    tag = fn.replace("/", "_").replace(".jsonl", "")
    if ShardWriter.is_done(OUT, tag): return tag, None
    p = None
    for a in range(5):
        try: p = hf_hub_download(REPO, fn, repo_type="dataset", local_dir=RAW); break
        except Exception as e:
            time.sleep(20 * (a + 1))
    if p is None: return tag, "download_failed"
    w = ShardWriter(OUT, "cci4_zh", "zh", "see BAAI CCI4.0-M2 card (Apache-2.0 subsets / verified institutional data)", REPO, D, "f8d5c95f",
                    f"roberta_qwen>={MINQ} and roberta_deepseek>={MIND} and toxicity<=0.3 and zhq.reject_reason is None", tag)
    cnt = collections.Counter()
    with open(p, "rb") as fh:
        for line in fh:
            r = json.loads(line); m = r["metadata"]; q = m["quality"]
            if q["roberta_qwen"] < MINQ or q["roberta_deepseek"] < MIND: cnt["low_score"] += 1; continue
            if m.get("toxicity", 0) > 0.3: cnt["toxic"] += 1; continue
            f = zhq.feats(r["text"]); rs = zhq.reject_reason(f)
            if rs: cnt[rs] += 1; continue
            w.add(r["text"], "zh", None, None, {"qwen": round(q["roberta_qwen"], 3), "deepseek": round(q["roberta_deepseek"], 3), "ft": round(q.get("fasttext_400k_train_1gram", 0), 3),
                  "loss": round(m["loss"], 3), "orig_source": m["source"], "domain": m["domain"], "toxicity": round(m.get("toxicity", 0), 4), "script": f["script"], "n_lines": f["nlines"], "dir": D})
            cnt["kept"] += 1
    w.stats["rejected"] += sum(v for k, v in cnt.items() if k != "kept")
    w.close(); os.remove(p); json.dump(cnt, open(os.path.join(OUT, tag + ".rejects.json"), "w"))
    return tag, dict(cnt)

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    files = sorted(s for s in HfApi().list_repo_files(REPO, repo_type="dataset") if s.startswith(D + "/"))
    if len(sys.argv) > 5: files = [files[int(i)] for i in sys.argv[5:]]
    with Pool(NPROC) as pl:
        for tag, c in pl.imap_unordered(work, files): print(time.strftime("%H:%M:%S"), tag, c, flush=True)
