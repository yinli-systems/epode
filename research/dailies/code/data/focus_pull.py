"""focus_pull: bounded GPU perplexity probe for spun ("伪原创") Chinese text in a reel build. Read-only on shards.

Samples docs per source from a few shards, scores mean token NLL with a small base LM on one GPU, writes
<out>/focus_pull_scores.jsonl. Used only to decide whether PPL filtering is worth adding to the pipeline.
  python focus_pull.py <reel_dir> <out_dir> [model]
"""
import os, sys, json, math, random
import numpy as np, torch, tiktoken
from transformers import AutoTokenizer, AutoModelForCausalLM

REEL, OUT = sys.argv[1], sys.argv[2]
MODEL = sys.argv[3] if len(sys.argv) > 3 else "Qwen/Qwen2.5-1.5B"
PLAN = {"fwe_zh": 3000, "zhwiki": 300, "zh_cosmo": 300, "fwe": 300}
SHARDS = [7, 41, 83]
MAXLEN = 1024
os.makedirs(OUT, exist_ok=True)
enc = tiktoken.get_encoding("cl100k_base")
man = [json.loads(l) for l in open(f"{REEL}/manifest.jsonl")]
sid = man[0]["source_ids"]
rng = random.Random(0)
docs = []
for name, n in PLAN.items():
    per = -(-n // len(SHARDS))
    for s in SHARDS:
        base = f"{REEL}/shards/reel_{s:05d}"
        z = np.load(base + ".idx.npz"); arr = np.memmap(base + ".bin", dtype=np.uint32, mode="r")
        cand = np.nonzero(z["source"] == sid[name])[0].tolist()
        for j in rng.sample(cand, min(per, len(cand))):
            o, l = int(z["offset"][j]), int(z["length"][j])
            docs.append(dict(source=name, shard=s, doc=j, text=enc.decode(arr[o + 1:o + l].tolist())))
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()
ids = [tok(d["text"], add_special_tokens=False)["input_ids"][:MAXLEN] for d in docs]
order = sorted(range(len(docs)), key=lambda i: len(ids[i]))
with torch.no_grad(), open(f"{OUT}/focus_pull_scores.jsonl", "w") as f:
    for b in range(0, len(order), 32):
        idx = [i for i in order[b:b + 32] if len(ids[i]) >= 16]
        if not idx:
            continue
        L = max(len(ids[i]) for i in idx)
        x = torch.full((len(idx), L), tok.pad_token_id or 0, dtype=torch.long)
        m = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            x[r, :len(ids[i])] = torch.tensor(ids[i]); m[r, :len(ids[i])] = 1
        x, m = x.cuda(), m.cuda()
        logits = model(input_ids=x, attention_mask=m).logits[:, :-1].float()
        nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none") * m[:, 1:]
        mean = (nll.sum(1) / m[:, 1:].sum(1)).tolist()
        for r, i in enumerate(idx):
            d = docs[i]
            f.write(json.dumps(dict(source=d["source"], shard=d["shard"], doc=d["doc"], n=len(ids[i]), nll=round(mean[r], 4),
                                    ppl=round(math.exp(mean[r]), 2), text=d["text"][:600]), ensure_ascii=False) + "\n")
print("scored", len(docs), "peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 1))
