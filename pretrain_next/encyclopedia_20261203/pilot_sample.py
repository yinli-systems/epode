#!/usr/bin/env python3
"""pilot_sample.py.
Pilot before any full download: up to N random docs per candidate knowledge source -> /opt/flag_eval/know_pilot/samples/<name>.jsonl
{name, sub, title, text}. Reads only a few files per dataset (public HF datasets, anonymous):
  wikimedia_filtered: 6 of 35 shards spread over the file list, grouped by wiki (wikibooks, wikiversity, wikivoyage, wikisource, ...)
  cosmopedia: one parquet per textbook-like config (stanford, openstax, khanacademy, wikihow) + web_samples_v2
  baidu_baike (BIT): first 400 MB of the single JSON file via an HTTP range request (lines parsed until the cut)
  stanford-encyclopedia-philosophy, wikihowAll, eb1911, huatuo_encyclopedia_qa: whole (small) datasets"""
import gzip, io, json, os, random, sys, urllib.request, collections
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
O = "/opt/flag_eval/know_pilot/samples"; os.makedirs(O, exist_ok=True); N = 1500; rnd = random.Random(1203); api = HfApi()
def save(name, rows):
    rnd.shuffle(rows); rows = rows[:N]
    with open(f"{O}/{name}.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("SAMPLED", name, len(rows), flush=True)
def files(repo, ext):
    return sorted(x for x in api.list_repo_files(repo, repo_type="dataset") if x.endswith(ext))
def dl(repo, fn): return hf_hub_download(repo, fn, repo_type="dataset")
# 1 Wikimedia sister projects
fs = files("common-pile/wikimedia_filtered", ".json.gz"); pick = [fs[i] for i in sorted({0, 6, 13, 20, 27, len(fs) - 1})]
byw = collections.defaultdict(list)
for fn in pick:
    with gzip.open(dl("common-pile/wikimedia_filtered", fn), "rt") as f:
        for line in f:
            d = json.loads(line); m = d.get("metadata") or {}
            if isinstance(m, str):
                try: m = eval(m)
                except Exception: m = {}
            w = (m.get("wiki") or d.get("source", "?")).replace(".com", "").replace(".org", "")
            if len(byw[w]) < 20000: byw[w].append(dict(name="wikimedia", sub=w, title=m.get("title"), text=d["text"]))
    print("read", fn, {k: len(v) for k, v in byw.items()}, flush=True)
for w, rows in byw.items(): save(f"wikimedia_{w}", rows)
# 2 Cosmopedia textbook-like configs + web_samples_v2
for cfg in ("stanford", "openstax", "khanacademy", "wikihow", "web_samples_v2"):
    fn = [x for x in files("HuggingFaceTB/cosmopedia", ".parquet") if f"/{cfg}/" in x][0]
    t = pq.read_table(dl("HuggingFaceTB/cosmopedia", fn), columns=["text", "format", "audience"]).to_pylist()
    save(f"cosmopedia_{cfg}", [dict(name="cosmopedia", sub=f"{cfg}/{r.get('format')}/{r.get('audience')}", title=None, text=r["text"]) for r in rnd.sample(t, min(len(t), 6000))])
# 3 Baidu Baike (BIT-ENGD mirror): first 400 MB by HTTP range
req = urllib.request.Request("https://huggingface.co/datasets/lars1234/baidu-baike-dataset/resolve/main/563w_baidubaike.json", headers={"Range": "bytes=0-400000000"})
raw = urllib.request.urlopen(req, timeout=600).read().decode("utf-8", "ignore"); rows = []
for line in raw.split("\n")[:-1]:
    line = line.strip().rstrip(",")
    if not line.startswith("{"): continue
    try: d = json.loads(line)
    except Exception: continue
    secs = d.get("sections") or []
    body = "\n\n".join(f"{s.get('title', '')}\n{s.get('content', '')}" for s in secs if isinstance(s, dict))
    rows.append(dict(name="baidu_baike", sub="|".join((d.get("tags") or [])[:3]), title=d.get("title"), text=f"{d.get('title')}\n{d.get('summary', '')}\n\n{body}"))
save("baidu_baike", rows)
# 4 small whole datasets
def small(repo, name, textf, titlef=None, subf=None, ext=(".parquet", ".jsonl", ".json", ".csv")):
    rows = []
    for fn in [x for x in api.list_repo_files(repo, repo_type="dataset") if x.endswith(ext)]:
        p = dl(repo, fn)
        if p.endswith(".parquet"): T = pq.read_table(p).to_pylist()
        elif p.endswith(".csv"):
            import csv; T = list(csv.DictReader(open(p, encoding="utf-8", errors="ignore")))
        else:
            txt = open(p, encoding="utf-8", errors="ignore").read().strip()
            T = json.loads(txt) if txt.startswith("[") else [json.loads(l) for l in txt.split("\n") if l.strip().startswith("{")]
        for r in T:
            t = textf(r)
            if t: rows.append(dict(name=name, sub=subf(r) if subf else "", title=titlef(r) if titlef else None, text=t))
    save(name, rows)
for args in (("AiresPucrs/stanford-encyclopedia-philosophy", "sep", lambda r: r.get("text") or r.get("content"), lambda r: r.get("title") or r.get("category")),
             ("Lajvi/wikihowAll", "wikihow_full", lambda r: ((r.get("title") or "") + "\n" + (r.get("text") or r.get("article") or "")).strip(), lambda r: r.get("title")),
             ("britannica11/eb1911", "eb1911", lambda r: r.get("text") or r.get("body"), lambda r: r.get("title")),
             ("FreedomIntelligence/huatuo_encyclopedia_qa", "huatuo_qa", lambda r: ("\n".join(r["questions"][0]) + "\n" + "\n".join(r["answers"])) if isinstance(r.get("questions"), list) else None, None)):
    try: small(*args)
    except Exception as e: print("SMALL_FAIL", args[1], repr(e)[:300], flush=True)
print("PILOT_SAMPLE_DONE", flush=True)
