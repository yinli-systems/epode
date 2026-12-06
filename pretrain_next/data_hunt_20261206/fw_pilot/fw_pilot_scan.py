"""fw_pilot_scan.py (flagship): FineWeb-Edu-score-2 pilot — score distribution, bad-content drops per band, and samples for reading/judging.
Bands: B1 2.5-2.8, B2 2.8-3.2, B3 3.2-3.6 (all below our current fwedu cut 3.6), ref B4 >= 3.6 (already in s1 as fwedu4).
Out: /opt/tmp/fw_pilot/{stats.json, judge_<band>.jsonl (1000 kept docs each), read_<band>.txt (60 each), drops_<reason>.txt}"""
import sys, os, glob, json, random, collections, pyarrow.parquet as pq
sys.path.insert(0, "/opt/tmp"); from en_clean_v1 import repair, verdict
O = "/opt/tmp/fw_pilot"; os.makedirs(O, exist_ok=True); R = random.Random(2026)
B = lambda s: "B0" if s < 2.5 else "B1" if s < 2.8 else "B2" if s < 3.2 else "B3" if s < 3.6 else "B4"
st = collections.Counter(); tok = collections.Counter(); drop = collections.Counter(); keep = collections.defaultdict(list); dx = collections.defaultdict(list)
for f in sorted(glob.glob("/opt/fd1t/raw/fwpilot_20261206/data/CC-MAIN-2025-26/*.parquet")):
    for b in pq.ParquetFile(f).iter_batches(batch_size=4096, columns=["text", "score", "token_count", "url"]):
        for t, s, tc, u in zip(*[b.column(c).to_pylist() for c in ["text", "score", "token_count", "url"]]):
            k = B(s); st[k] += 1; tok[k] += tc
            if k in ("B0", "B4"): continue
            t2 = repair(t); ok, why = verdict(t2)
            if not ok:
                drop[(k, why)] += 1; tok[f"{k}_dropped"] += tc
                if len(dx[why]) < 40 and R.random() < 0.05: dx[why].append(f"{u}\n{t2[:500]}")
                continue
            tok[f"{k}_kept"] += tc
            if len(keep[k]) < 3000 and R.random() < 0.02: keep[k].append(dict(id=u, band=k, score=s, text=t2[:3000]))
    print(f, dict(st), flush=True)
for k, L in keep.items():
    R.shuffle(L)
    with open(f"{O}/judge_{k}.jsonl", "w") as f:
        for d in L[:1000]: f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(f"{O}/read_{k}.txt", "w") as f:
        for i, d in enumerate(L[1000:1060]): f.write(f"##### {k} #{i} score={d['score']:.2f} {d['id']}\n{d['text'][:700]}\n\n")
for why, L in dx.items():
    with open(f"{O}/drops_{why}.txt", "w") as f: f.write("\n\n#####\n".join(L))
json.dump(dict(docs=dict(st), tokens=dict(tok), drops={f"{a}|{b}": v for (a, b), v in drop.items()}), open(f"{O}/stats.json", "w"), indent=1)
print("FW_PILOT_SCAN_DONE", flush=True)
