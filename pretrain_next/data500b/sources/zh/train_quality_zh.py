"""Train a small fastText quality classifier (char n-grams) for Chinese web text. Weak labels, see AUDIT/RUNLOG.
 positives: CCI3-HQ docs with score>=4.0 that pass zhq rules + (optional) Wikipedia zh article heads
 negatives: CCI3-HQ docs rejected by marketing/list/boilerplate/repeat/spam rules + docs with score<3.2 passing rules
Output: models/zh_quality.bin ; prints holdout accuracy / AUC-ish and score quantiles."""
import sys, os, json, random, glob
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib"); sys.path.insert(0, "/opt/pretrain_next/data500b/sources/zh")
import zhq, fasttext, re
from huggingface_hub import hf_hub_download
from multiprocessing import Pool
RAW = "/opt/pretrain_next/data500b/raw/zh/qtrain"; WORK = "/opt/pretrain_next/data500b/work/zh_quality"; os.makedirs(WORK, exist_ok=True)
NEG_R = {"marketing", "short_lines_list", "boilerplate", "repeated_lines", "double_punct", "cjk_spaced", "spam_phrases", "repeated_blocks", "digit_heavy"}
_ws = re.compile(r"\s+")
def prep(t): return " ".join(_ws.sub("", t)[:1000])
def part(i):
    p = hf_hub_download("BAAI/CCI3-HQ", f"data/part_{i:06d}.jsonl", repo_type="dataset", local_dir=RAW)
    rng = random.Random(i); pos, neg = [], []
    with open(p, "rb") as fh:
        for n, line in enumerate(fh):
            if n % 3: continue
            r = json.loads(line); sc = float(r["score"]); f = zhq.feats(r["text"]); rs = zhq.reject_reason(f)
            if rs is None and sc >= 4.0: pos.append(prep(r["text"]))
            elif rs in NEG_R and f["halfw"] <= 0.1: neg.append(prep(r["text"]))
            elif rs is None and sc < 3.2 and rng.random() < 0.4: neg.append(prep(r["text"]))
    os.remove(p); return pos, neg
if __name__ == "__main__":
    with Pool(5) as pl: res = pl.map(part, [100, 227, 395, 451, 619])
    pos = [x for r in res for x in r[0]]; neg = [x for r in res for x in r[1]]
    import pyarrow  # wikipedia heads
    from normlib import read_shard
    wk = []
    for fp in sorted(glob.glob("/opt/pretrain_next/data500b/norm/zh/wikipedia_zh/*.jsonl.zst"))[:2]:
        for r in read_shard(fp):
            if r["meta"]["script"] == "hans" and r["meta"]["n_chars"] > 800: wk.append(prep(r["text"]))
            if len(wk) >= len(pos) // 3: break
    print("pos", len(pos), "wiki", len(wk), "neg", len(neg), flush=True)
    pos += wk; random.seed(0)
    k = min(len(pos), len(neg)); random.shuffle(pos); random.shuffle(neg); pos, neg = pos[:int(k * 1.0)], neg[:k]
    data = [("__label__1 " + x) for x in pos] + [("__label__0 " + x) for x in neg]; random.shuffle(data)
    cut = int(len(data) * 0.9)
    open(WORK + "/train.txt", "w").write("\n".join(data[:cut])); open(WORK + "/val.txt", "w").write("\n".join(data[cut:]))
    m = fasttext.train_supervised(WORK + "/train.txt", wordNgrams=3, dim=48, epoch=5, lr=0.3, minCount=5, bucket=2000000, thread=16, loss="softmax")
    print("val (n, precision, recall)", m.test(WORK + "/val.txt"))
    os.makedirs("/opt/pretrain_next/data500b/models", exist_ok=True); m.save_model("/opt/pretrain_next/data500b/models/zh_quality.bin")
