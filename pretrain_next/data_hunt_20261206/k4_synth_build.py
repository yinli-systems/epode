#!/usr/bin/env python3
"""k4_synth_build.py.
Arm K4 of the knowledge A/B (same shape as K1-K3, exp_1m_format_20261204/k_build.py): replacement rows from PleIAs/SYNTH (CC-BY-4.0).
  1 download NFILES parquet files spread evenly over the 500 (hf_hub_download into /opt/hf_home; ~0.47 GB each);
  2 English rows only; text = query + blank line + synthetic_answer (Pleias' reasoning notation dropped; the answer is plain prose);
  3 13-gram decontamination against every eval file on this pod (raw_evals/, lm_tasks/, hf_eval datasets arrow, ueval, epodecode, gsm8k ...);
    exact-duplicate texts dropped;
  4 fixed hashed order until BUDGET tokens; packing = k_build.py's ([EOT] + tokens per doc, shuffled, rows of 4097) -> K4/rows.u16.
K4/DATA_CARD.json: files, rows read, language / exercise counts, decon drops, tokens, bytes/token."""
import collections, glob, hashlib, json, os, re, sys, time
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download, list_repo_files
O = os.environ.get("OUTDIR", "/opt/flag_eval/data_hunt/K4"); os.makedirs(O, exist_ok=True)
NFILES = int(os.environ.get("NFILES", "8")); BUDGET = int(os.environ.get("BUDGET", "40000000")); SEQ = 4097; EOT = 0
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json")
H = lambda *a: int(hashlib.sha256("|".join(map(str, a)).encode()).hexdigest()[:12], 16)
card = collections.Counter(); t0 = time.time()
def log(*a): print(f"{time.time() - t0:7.0f}s", *a, flush=True)
# ---------------- 1 download
files = sorted(f for f in list_repo_files("PleIAs/SYNTH", repo_type="dataset") if f.endswith(".parquet"))
pick = [files[int(len(files) * (i + 0.5) / NFILES)] for i in range(NFILES)]
paths = []
for f in pick:
    paths.append(hf_hub_download("PleIAs/SYNTH", f, repo_type="dataset")); log("got", f, os.path.getsize(paths[-1]))
# ---------------- 2 rows
docs, ex = [], collections.Counter(); seen = set()
for p in paths:
    t = pq.read_table(p, columns=["language", "exercise", "query", "synthetic_answer"]).to_pylist(); card["rows_read"] += len(t)
    for r in t:
        card[f"lang_{r['language']}"] += 1
        if r["language"] != "en": continue
        q, a = (r["query"] or "").strip(), (r["synthetic_answer"] or "").strip()
        if not q or not a: card["empty"] += 1; continue
        txt = q + "\n\n" + a; h = hash(txt)
        if h in seen: card["exact_dup"] += 1; continue
        seen.add(h); docs.append((txt, r["exercise"])); ex[r["exercise"]] += 1
log("docs", len(docs), dict(ex.most_common()))
# ---------------- 3 decontamination index
def words(t): return re.findall(r"[a-z0-9]+", t.lower())
def grams(t, n=13):
    w = words(t); return {hash(" ".join(w[i:i + n])) for i in range(len(w) - n + 1)}
def strings(v):
    if isinstance(v, str): yield v
    elif isinstance(v, dict):
        for x in v.values(): yield from strings(x)
    elif isinstance(v, (list, tuple)):
        for x in v: yield from strings(x)
EVAL13, nsrc = set(), collections.Counter()
roots = ["/opt/flag_eval/raw_evals", "/opt/flag_eval/lm_tasks", "/opt/flag_eval/ueval_v1/data", "/opt/flag_eval/tasks_epodecode", "/opt/flag_eval/gpqa_local",
         "/opt/flag_eval/epodebench_full", "/opt/hf_eval/datasets"]
for root in roots:
    for p in glob.glob(f"{root}/**/*", recursive=True):
        if os.path.isdir(p) or os.path.getsize(p) > 2_000_000_000: continue
        try:
            if p.endswith(".parquet"): rows = pq.read_table(p).to_pylist()
            elif p.endswith(".arrow"):
                with pa.memory_map(p) as src:
                    try: rows = pa.ipc.open_stream(src).read_all().to_pylist()
                    except Exception: rows = pa.ipc.open_file(src).read_all().to_pylist()
            elif p.endswith((".jsonl", ".json")):
                txt = open(p, errors="ignore").read()
                try: rows = [json.loads(txt)]
                except Exception: rows = [json.loads(l) for l in txt.splitlines() if l.strip().startswith(("{", "["))]
            else: continue
        except Exception as e:
            nsrc["read_fail"] += 1; continue
        n0 = len(EVAL13)
        for row in rows:
            for s in strings(row):
                if len(s) > 40: EVAL13 |= grams(s)
        nsrc[root.split("/")[-1]] += 1
log("EVAL13", len(EVAL13), dict(nsrc))
# ---------------- 4 take + pack
out, ntok, nbyte, exk = [], 0, 0, collections.Counter()
for i in sorted(range(len(docs)), key=lambda i: H("K4", i)):
    t, e = docs[i]
    if any(g in EVAL13 for g in grams(t)): card["decon_dropped"] += 1; card[f"decon_{e}"] += 1; continue
    ids = [EOT] + tok.encode(t, add_special_tokens=False).ids
    out.append(ids); ntok += len(ids); nbyte += len(t.encode()); exk[e] += 1
    if ntok >= BUDGET: break
stream = []
for i in sorted(range(len(out)), key=lambda i: H("pack", "K4", i)): stream.extend(out[i])
n = len(stream) // SEQ; arr = np.array(stream[:n * SEQ], dtype=np.uint16).reshape(n, SEQ); arr.tofile(f"{O}/rows.u16")
card.update(dict(docs_kept=len(out), tokens=ntok, rows=n, bytes_per_tok=round(nbyte / ntok, 3)))
json.dump(dict(card=dict(card), files=pick, exercise_kept=dict(exk.most_common()), exercise_all=dict(ex.most_common()), eval13=len(EVAL13),
               eval_sources=dict(nsrc), sha256=hashlib.sha256(arr.tobytes()).hexdigest()), open(f"{O}/DATA_CARD.json", "w"), indent=1)
with open(f"{O}/examples.txt", "w") as f:
    for i in range(0, len(out), max(1, len(out) // 30)): f.write(tok.decode(out[i][1:]) + "\n\n==========\n\n")
log("K4_BUILD_DONE rows", n, "tokens", ntok, "decon_dropped", card["decon_dropped"])
