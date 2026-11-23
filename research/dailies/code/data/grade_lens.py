"""grade_lens: score sampled training docs per source with public quality classifiers (CPU only, read-only on shards).

FineWeb-Edu classifier (0-5 educational value) for English text sources; Stack-Edu Python classifier for Python code.
Also simple heuristics (length, short-doc share, line repetition, non-ASCII share). Writes JSON + prints a table.
  python grade_lens.py <reel_dir> <out.json> [docs_per_source]
"""
import os, sys, json, re, random, collections
import numpy as np, torch, tiktoken
from transformers import AutoTokenizer, AutoModelForSequenceClassification
torch.set_num_threads(48)
REEL, OUT = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 300
EN = ["fwe", "dclm", "cosmo", "wiki", "fact", "rqa", "stem_sft", "math3", "math4", "mind", "math_tb", "infinibyte"]
ZH = ["fwe_zh", "zhwiki", "zh_cosmo"]
CODE = ["code", "cc_code", "synth_code", "code_concepts"]
enc = tiktoken.get_encoding("cl100k_base")
man = [json.loads(l) for l in open(f"{REEL}/manifest.jsonl")]
sid = man[0]["source_ids"]
rng = random.Random(7)
shards = rng.sample(range(len(man)), 4)
docs = collections.defaultdict(list)
for s in shards:
    z = np.load(f"{REEL}/shards/reel_{s:05d}.idx.npz"); arr = np.memmap(f"{REEL}/shards/reel_{s:05d}.bin", dtype=np.uint32, mode="r")
    for name in EN + ZH + CODE:
        if name not in sid: continue
        cand = np.nonzero(z["source"] == sid[name])[0].tolist()
        for j in rng.sample(cand, min(N // len(shards) + 1, len(cand))):
            o, l = int(z["offset"][j]), int(z["length"][j])
            docs[name].append((l, enc.decode(arr[o + 1:o + min(l, 3000)].tolist())))

def heur(name):
    L = [l for l, _ in docs[name]]; T = [t for _, t in docs[name]]
    rep = [1 - len(set(x.splitlines())) / max(1, len(x.splitlines())) for x in T]
    return dict(n=len(L), median_tokens=int(np.median(L)), short_lt100=round(float(np.mean([l < 100 for l in L])), 3),
                dup_line_frac=round(float(np.mean(rep)), 3))

def score(model_id, names, maxlen=512):
    tok = AutoTokenizer.from_pretrained(model_id); m = AutoModelForSequenceClassification.from_pretrained(model_id).eval()
    res = {}
    for name in names:
        T = [t for _, t in docs[name]]
        sc = []
        with torch.no_grad():
            for i in range(0, len(T), 32):
                b = tok(T[i:i + 32], truncation=True, max_length=maxlen, padding=True, return_tensors="pt")
                sc += m(**b).logits.squeeze(-1).float().tolist()
        a = np.array(sc)
        res[name] = dict(mean=round(float(a.mean()), 2), p25=round(float(np.percentile(a, 25)), 2), median=round(float(np.median(a)), 2),
                         ge3=round(float((a >= 2.5).mean()), 3), lt2=round(float((a < 1.5).mean()), 3))
        print(model_id.split("/")[-1], name, res[name], flush=True)
    return res

out = dict(shards=shards, heuristics={n: heur(n) for n in docs})
out["fineweb_edu"] = score("HuggingFaceFW/fineweb-edu-classifier", [n for n in EN + CODE if docs[n]])
py = collections.defaultdict(list)
for n in CODE:  # Python-looking files only for the Stack-Edu python classifier
    py[n] = [d for d in docs[n] if re.search(r"^\s*(def |import |from \w+ import|class \w+[:(])", d[1], re.M)]
saved = dict(docs); docs.update(py)
out["stack_edu_python"] = score("HuggingFaceTB/stack-edu-classifier-python", [n for n in CODE if docs[n]])
docs.clear(); docs.update(saved)
json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps(out["heuristics"]))
