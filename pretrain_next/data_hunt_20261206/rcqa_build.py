#!/usr/bin/env python3
"""rcqa_build.py (EVAL pod, CPU, nice 19; 2026-12-06 05:15 Dubai). Arm RCQA of the proxy A/B: allenai/dolma3_dolmino_pool wiki_to_rcqa
(Wikipedia passage + extractive question + answer; the only candidate that passed the manual audit, A+B 96% / D 0%, audit/AUDIT_SYNTH_zh.md).
  1 NFILES jsonl.zst files spread over part1-3 (curl | zstd -dc); 2 keep docs with "Passage:", "Question:", "Answer:" and a non-empty answer,
  strip stray "</code>" lines, passage >= 150 chars; exact-duplicate texts dropped; 3 13-gram decontamination (same eval index as K4);
  4 fixed hashed order until BUDGET tokens; pack [EOT] + tokens, rows of 4097 -> OUTDIR/rows.u16 + DATA_CARD.json + examples.txt."""
import collections, glob, hashlib, json, os, re, subprocess, sys, time, urllib.request
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
from tokenizers import Tokenizer
O = os.environ.get("OUTDIR", "/opt/flag_eval/data_hunt/RCQA"); os.makedirs(O, exist_ok=True)
NFILES = int(os.environ.get("NFILES", "600")); BUDGET = int(os.environ.get("BUDGET", "80000000")); SEQ = 4097; EOT = 0
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json")
H = lambda *a: int(hashlib.sha256("|".join(map(str, a)).encode()).hexdigest()[:12], 16)
card = collections.Counter(); t0 = time.time()
def log(*a): print(f"{time.time() - t0:7.0f}s", *a, flush=True)
DS = "allenai/dolma3_dolmino_pool"; HF = "https://huggingface.co"
def list_files(folder):
    out, url = [], f"{HF}/api/datasets/{DS}/tree/main/{folder}?recursive=true"
    while url:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "data-hunt"}), timeout=120) as r:
            out += [x["path"] for x in json.load(r) if x.get("type") == "file" and x["path"].endswith(".jsonl.zst")]
            nxt = [p.split(";")[0].strip("<> ") for p in (r.headers.get("Link") or "").split(",") if 'rel="next"' in p]
        url = nxt[0] if nxt else None
    return out
files = sorted(sum((list_files(f"data/wiki_to_rcqa-part{i}") for i in (1, 2, 3)), []))
pick = [files[int(len(files) * (i + 0.5) / NFILES)] for i in range(NFILES)]
log("files", len(files), "picked", len(pick))
docs, seen = [], set(); POOL = []
for k, f in enumerate(pick):
    p = subprocess.run(f"curl -sL --max-time 300 '{HF}/datasets/{DS}/resolve/main/{f}' | zstd -dc 2>/dev/null", shell=True, capture_output=True, text=True)
    for l in p.stdout.splitlines():
        try: t = json.loads(l).get("text") or ""
        except Exception: card["bad_json"] += 1; continue
        card["read"] += 1
        t = "\n".join(x for x in t.split("\n") if x.strip() not in ("</code>", "<code>")).strip()
        m = re.match(r"(?s)Passage:\s*(.*?)\n\s*\nQuestion:\s*(.+?)\nAnswer:\s*(.+)$", t)
        if not m: card["no_format"] += 1; continue
        if len(m.group(1)) < 150: card["short_passage"] += 1; continue
        if not m.group(3).strip(): card["empty_answer"] += 1; continue
        if os.environ.get("TEMPLATES") == "2":   # 12-06 07:35: + balanced yes/no verification (4 templates alone left BoolQ at 40.6 vs 57.7)
            p_, q_, a_ = m.group(1).strip(), m.group(2).strip(), m.group(3).strip(); r_ = H("tpl", t) % 100
            if r_ < 32: pass
            elif r_ < 44: t = f"{p_}\n\nQ: {q_}\nA: {a_}"
            elif r_ < 56: t = f"{p_}\n\n{q_}\n{a_}"
            elif r_ < 68: t = f"{p_}\n\nIn the passage above, the answer to the question \"{q_}\" is: {a_}"
            else:
                wrong = POOL[H("w", t) % len(POOL)] if POOL else None
                if wrong is None or wrong.lower() == a_.lower() or H("yn", t) % 2 == 0:
                    t = f"{p_}\n\nQuestion: {q_} Is the answer \"{a_}\"?\nAnswer: Yes, the answer is {a_}."; card["yn_yes"] += 1
                else:
                    t = f"{p_}\n\nQuestion: {q_} Is the answer \"{wrong}\"?\nAnswer: No, according to the passage the answer is {a_}."; card["yn_no"] += 1
            POOL.append(m.group(3).strip());  POOL[:] = POOL[-2000:]
        if os.environ.get("TEMPLATES") == "1":   # 12-06 06:25: BoolQ fell 57.7 -> 38.0 with one fixed "Passage/Question/Answer" template
            p_, q_, a_ = m.group(1).strip(), m.group(2).strip(), m.group(3).strip(); r_ = H("tpl", t) % 100
            if r_ < 40: pass                                                       # original format
            elif r_ < 60: t = f"{p_}\n\nQ: {q_}\nA: {a_}"
            elif r_ < 80: t = f"{p_}\n\n{q_}\n{a_}"
            else: t = f"{p_}\n\nIn the passage above, the answer to the question \"{q_}\" is: {a_}"
            card[f"tpl_{min(3, r_ // 20 if r_ >= 40 else 0)}"] += 1
        h = hash(t)
        if h in seen: card["exact_dup"] += 1; continue
        seen.add(h); docs.append(t)
    if k % 100 == 0: log("file", k, "docs", len(docs))
log("docs", len(docs), dict(card))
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
for i in sorted(range(len(docs)), key=lambda i: H("RCQA", i)):
    t = docs[i]
    if any(g in EVAL13 for g in grams(t)): card["decon_dropped"] += 1; continue
    ids = [EOT] + tok.encode(t, add_special_tokens=False).ids
    out.append(ids); ntok += len(ids); nbyte += len(t.encode())
    if ntok >= BUDGET: break
stream = []
for i in sorted(range(len(out)), key=lambda i: H("pack", "RCQA", i)): stream.extend(out[i])
n = len(stream) // SEQ; arr = np.array(stream[:n * SEQ], dtype=np.uint16).reshape(n, SEQ); arr.tofile(f"{O}/rows.u16")
card.update(dict(docs_kept=len(out), tokens=ntok, rows=n, bytes_per_tok=round(nbyte / ntok, 3)))
json.dump(dict(card=dict(card), files=pick, eval13=len(EVAL13),
               eval_sources=dict(nsrc), sha256=hashlib.sha256(arr.tobytes()).hexdigest()), open(f"{O}/DATA_CARD.json", "w"), indent=1)
with open(f"{O}/examples.txt", "w") as f:
    for i in range(0, len(out), max(1, len(out) // 30)): f.write(tok.decode(out[i][1:]) + "\n\n==========\n\n")
log("RCQA_BUILD_DONE rows", n, "tokens", ntok, "decon_dropped", card["decon_dropped"])
