#!/usr/bin/env python3
"""k_build.py. Builds the replacement rows of the three knowledge arms from
the samples in /opt/exp/kdata/raw, ~40M tokens each (an arm replaces 1 row in 20 for 150 x 4M steps = ~7,700 rows = 31.5M tokens, so nothing
repeats). Every document passes the same 13-gram decontamination as the format data (23 eval sets in /opt/exp/fmt/decon_raw).
  K1 FinePhrase, cleaned (synth_research_20261204/compact_transform.py rules): empty / refusal / "No table" / truncated outputs dropped; chat
     boilerplate lines stripped; markdown tables compacted (no alignment rows or outer pipes; 2-column tables -> "key: value"); bold markers
     and rules removed. Equal token budget for table, faq and tutorial.
  K2 Nemotron-CC v2.1: Diverse-QA 2/3 + extract_knowledge 1/3 of the budget; docs under 200 characters dropped.
  K3 Fact-Seeking (Specialized v1.2), de-biased: exact duplicates dropped; docs mentioning films capped at 5% of the kept docs; every opening
     (first 4 words) capped at 1%; MC and open items both kept (gold letters are already balanced).
Packing = the format data's: each doc is [EOT] + tokens, docs shuffled with a fixed seed, the stream cut into rows of 4097 -> K*/rows.u16;
K*/DATA_CARD.json holds every count."""
import collections, glob, hashlib, json, os, random, re
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
K = "/opt/exp/kdata"; RAW = f"{K}/raw"; SEQ = 4097; EOT = 0; BUDGET = 40_000_000
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json")
H = lambda *a: int(hashlib.sha256("|".join(map(str, a)).encode()).hexdigest()[:12], 16)
# ---------------- decontamination index (same as the format data)
def words(t): return re.findall(r"[a-z0-9]+", t.lower())
def grams(t, n=13):
    w = words(t); return {hash(" ".join(w[i:i + n])) for i in range(len(w) - n + 1)}
def strings(v):
    if isinstance(v, str): yield v
    elif isinstance(v, dict):
        for x in v.values(): yield from strings(x)
    elif isinstance(v, (list, tuple)):
        for x in v: yield from strings(x)
EVAL13 = set()
for p in sorted(glob.glob("/opt/exp/fmt/decon_raw/**/*.parquet", recursive=True)):
    for row in pq.read_table(p).to_pylist():
        for s in strings(row):
            if len(s) > 40: EVAL13 |= grams(s)
print("EVAL13", len(EVAL13), flush=True)
def clean_decon(t): return not any(g in EVAL13 for g in grams(t))
# ---------------- FinePhrase clean-up (compact_transform.py)
DEGEN = re.compile(r"^\s*no (?:table|question|math|problem|faq)|i(?:'m| am) sorry|cannot (?:create|generate)|not possible to (?:create|generate)|"
                   r"does not contain (?:any )?(?:numerical|data|information)", re.I | re.M)
HEAD = re.compile(r"^\s*(?:sure[!,.]?|certainly[!,.]?|of course[!,.]?|here(?:'s| is| are) (?:the|a|an|your) [^\n]{0,120}?:|"
                  r"(?:the )?(?:rewritten|revised) (?:document|text)[^\n]{0,80}:)\s*\n", re.I)
TAIL = re.compile(r"\n[^\n]*(?:i hope this (?:helps|tutorial|faq)|let me know if|feel free to (?:ask|reach))[^\n]*\s*$", re.I)
def table_compact(block):
    rows = [l.strip() for l in block if l.strip()]
    rows = [r for r in rows if not re.fullmatch(r"\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?", r)]
    cells = []
    for r in rows:
        c = [x.strip() for x in r.strip("|").split("|")]
        if cells and len(c) == len(cells[-1]) and c[0] == "" and any(c[1:]):
            cells[-1] = [(a + " " + b).strip() if b else a for a, b in zip(cells[-1], c)]
        else: cells.append(c)
    if cells and all(len(c) == 2 for c in cells): return [f"{a}: {b}" for a, b in cells]
    return [" | ".join(c) for c in cells]
def compact(t):
    t = HEAD.sub("", t, count=1); t = TAIL.sub("", t); out, buf = [], []
    for line in t.split("\n"):
        if line.lstrip().startswith("|"): buf.append(line); continue
        if buf: out += table_compact(buf); buf = []
        out.append(line)
    if buf: out += table_compact(buf)
    t = "\n".join(l for l in out if not re.fullmatch(r"\s*(?:-{3,}|\*{3,}|_{3,})\s*", l))
    t = re.sub(r"(\*\*|__)(.+?)\1", r"\2", t); t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()
def read(name): return [json.loads(l) for l in open(f"{RAW}/{name}.jsonl")]
def take(docs, budget, card, tag):
    """docs in a fixed hashed order until the token budget is met; decon applied here"""
    out, ntok = [], 0
    for i in sorted(range(len(docs)), key=lambda i: H(tag, i)):
        t = docs[i]
        if not clean_decon(t): card[f"{tag}_decon_dropped"] += 1; continue
        ids = [EOT] + tok.encode(t, add_special_tokens=False).ids
        out.append(ids); ntok += len(ids)
        if ntok >= budget: break
    card[f"{tag}_docs"] = len(out); card[f"{tag}_tokens"] = ntok
    return out
def pack(name, docs, card):
    os.makedirs(f"{K}/{name}", exist_ok=True)
    stream = []
    for i in sorted(range(len(docs)), key=lambda i: H("pack", name, i)): stream.extend(docs[i])
    n = len(stream) // SEQ
    np.asarray(stream[:n * SEQ], dtype=np.uint16).reshape(n, SEQ).tofile(f"{K}/{name}/rows.u16")
    card.update(rows=n, tokens=n * SEQ)
    json.dump(card, open(f"{K}/{name}/DATA_CARD.json", "w"), indent=1)
    with open(f"{K}/{name}/SAMPLES.md", "w") as f:
        for d in docs[:: max(1, len(docs) // 12)][:12]: f.write("---\n" + tok.decode(d[1:])[:1200] + "\n")
    print("BUILT", name, json.dumps(card), flush=True)
# ---------------- K1
card = collections.Counter(); docs = []
for cfg in ("table", "faq", "tutorial"):
    keep = []
    for r in read(f"fp_{cfg}"):
        t = r["text"] or ""
        if r.get("finish") == "length": card[f"{cfg}_truncated"] += 1; continue
        if len(t.strip()) < 40 or DEGEN.search(t[:400]): card[f"{cfg}_degenerate"] += 1; continue
        c = compact(t)
        if cfg in ("faq", "tutorial") and len(c.split()) < 60: card[f"{cfg}_short"] += 1; continue
        keep.append(c)
    card[f"{cfg}_read"] = len(keep)
    docs += take(keep, BUDGET // 3, card, cfg)
pack("K1", docs, dict(card))
# ---------------- K2
card = collections.Counter()
dqa = [r["text"] for r in read("nvcc_dqa") if len(r["text"]) >= 200]; ext = [r["text"] for r in read("nvcc_extract") if len(r["text"]) >= 200]
card["dqa_read"], card["extract_read"] = len(dqa), len(ext)
docs = take(dqa, 2 * BUDGET // 3, card, "dqa") + take(ext, BUDGET // 3, card, "extract")
pack("K2", docs, dict(card))
# ---------------- K3
card = collections.Counter(); seen = set(); fs = []
for r in read("factseek"):
    t = r["text"].strip()
    if t in seen: card["dup"] += 1; continue
    seen.add(t); fs.append(t)
card["read_unique"] = len(fs); order = sorted(range(len(fs)), key=lambda i: H("k3", i))
film, opens, keep = 0, collections.Counter(), []
cap_n = len(fs)
for i in order:
    t = fs[i]; o = " ".join(re.findall(r"\w+", t.lower())[:4]); is_film = bool(re.search(r"\bfilms?\b|\bmovie", t.lower()))
    n = len(keep) + 1
    if is_film and film + 1 > max(50, 0.05 * n): card["film_capped"] += 1; continue
    if opens[o] + 1 > max(20, 0.01 * n): card["opening_capped"] += 1; continue
    keep.append(t); film += is_film; opens[o] += 1
card["film_share"] = round(film / max(1, len(keep)), 4); card["top_opening_share"] = round(opens.most_common(1)[0][1] / max(1, len(keep)), 4)
gl = collections.Counter(m.group(1) for t in keep for m in [re.search(r"Answer:\s*\(?([A-D])\b", t)] if m)
card["gold_letters"] = dict(gl); card["mc_share"] = round(sum(gl.values()) / max(1, len(keep)), 3)
docs = take(keep, BUDGET, card, "factseek")
pack("K3", docs, dict(card))
print("K_BUILD_DONE", flush=True)
