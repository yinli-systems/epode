#!/usr/bin/env python3
"""verify_reels.py ROOT [--samples 5] - READ-ONLY integrity check of a reels tree built by anyone (kf12 format).
(1) shard reuse: every shard path appears at most once across all _used/*.txt; doc-level duplicates across chunks via a hash of each
    document's first 48 tokens (exact-duplicate documents in two chunks are reported with counts)
(2) per part: first token is EOT; EOT count per chunk == CHUNK.json stats.kept; END(9) appears only in documents that contain a role token
(3) decoded samples per chunk
(4) _used shards all live under decon/text/<group>/<source>/ with .cdone and <source> in accepted_cuts.json
(5) tokens per STAGES group (make_mix DOM2G) vs target shares
Writes /opt/fd1t/logs/VERIFY_REPORT.json (never writes inside ROOT) and prints a summary."""
import sys, os, glob, json, collections, hashlib, random
import numpy as np
R = sys.argv[1]; NS = int(sys.argv[sys.argv.index("--samples") + 1]) if "--samples" in sys.argv else 3
HERE = os.path.dirname(os.path.abspath(__file__)); EOT, USER, ASSIST, SYSTEM, END = 0, 4, 5, 6, 9
class _mm:  # copied from make_mix.py (STAGES shares; importing make_mix would run it)
    SH = dict(s1=dict(en_web=0.33, zh=0.22, code=0.17, math=0.15, ref=0.10, synth=0.01, chat=0.005, charlevel=0.005))
    DOM2G = dict(nemohq="en_web", dclm="en_web", fwedu4="en_web", web_misc="en_web", se="en_web", wiki="ref", sci="ref", ref_long="ref", bench_train="ref",
                 zh="zh", zh_ref="zh", code="code", code_syn="code", math_web="math", math_syn="math", synth_misc="synth", synth_verified="synth", chat="chat", ifcons="charlevel")
rep = dict(problems=[], chunks={})
# (1) shard reuse
seen = collections.defaultdict(list)
for f in glob.glob(f"{R}/_used/*.txt"):
    for l in open(f):
        p = l.strip()
        if p: seen[p].append(os.path.basename(f))
dups = {p: v for p, v in seen.items() if len(v) > 1}
if dups: rep["problems"].append(dict(kind="shard_used_twice", n=len(dups), examples=list(dups.items())[:5]))
# (4) accepted decon outputs
cuts = json.load(open(f"{HERE}/accepted_cuts.json"))
bad4 = [p for p in seen if not (("/decon/text/" in p) and os.path.exists(p + ".cdone") and p.split("/")[-2] in cuts)]
if bad4: rep["problems"].append(dict(kind="non_accepted_or_non_decon_input", n=len(bad4), examples=bad4[:5]))
# (2),(3),(1b)
try:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json")
except Exception:
    tok = None
hashes = collections.Counter(); owner = {}; cross = collections.Counter(); groups = collections.Counter()
for cj in sorted(glob.glob(f"{R}/*/CHUNK.json")):
    c = json.load(open(cj)); d = os.path.dirname(cj); name = c["chunk"]; dom = c["group"]; eot = 0; ntok = 0; endbad = 0; starts_ok = True; samples = []
    for part in sorted(glob.glob(f"{d}/part-*.u16")):
        a = np.memmap(part, np.uint16, "r"); ntok += len(a)
        if len(a) and a[0] != EOT: starts_ok = False
        e = np.flatnonzero(a == EOT); eot += len(e); bounds = np.r_[e, len(a)]
        for i in range(len(e)):
            s, t = bounds[i], bounds[i + 1]; doc = a[s + 1:t]
            h = hashlib.blake2b(doc.tobytes(), digest_size=8).digest()   # full-document hash (first-48 gave false positives on shared licence headers)
            if h in owner and owner[h] != name: cross[(owner[h], name)] += 1
            owner.setdefault(h, name)
            if (doc == END).any() and not ((doc == USER).any() or (doc == ASSIST).any()): endbad += 1
        if tok is not None and len(e) > 2:
            for i in random.Random(1).sample(range(len(e) - 1), min(NS, len(e) - 1)):
                samples.append(tok.decode(a[bounds[i] + 1:min(bounds[i + 1], bounds[i] + 80)].tolist())[:200])
    kept = c["stats"].get("kept")
    ok = (eot == kept) and starts_ok and endbad == 0
    rep["chunks"][name] = dict(domain=dom, tokens=int(ntok), eot=int(eot), kept=kept, starts_with_eot=starts_ok, end_outside_chat=int(endbad), ok=ok, samples=samples)
    if not ok: rep["problems"].append(dict(kind="chunk_integrity", chunk=name, eot=int(eot), kept=kept, starts_with_eot=starts_ok, end_outside_chat=int(endbad)))
    groups[_mm.DOM2G.get(dom, dom)] += ntok
if cross: rep["problems"].append(dict(kind="duplicate_docs_across_chunks", pairs={f"{a}|{b}": n for (a, b), n in cross.most_common(10)}))
tot = sum(groups.values()) or 1; sh = _mm.SH["s1"]
rep["mixture"] = {g: dict(tokens_B=round(v / 1e9, 3), share_built=round(v / tot, 4), target=sh.get(g)) for g, v in groups.items()}
json.dump(rep, open("/opt/fd1t/logs/VERIFY_REPORT.json", "w"), indent=1, ensure_ascii=False)   # never write inside the reels tree
print(json.dumps(dict(problems=rep["problems"], mixture=rep["mixture"], chunks={k: {x: v[x] for x in ("domain", "tokens", "eot", "kept", "ok")} for k, v in rep["chunks"].items()}), indent=1, ensure_ascii=False)[:6000])
