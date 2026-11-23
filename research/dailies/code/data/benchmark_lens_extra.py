"""benchmark_lens_extra: adds script-only benchmarks (CMMLU zip CSVs, PIQA raw files) to the contamination index."""
import os, io, csv, json, pickle, zipfile, sys
assert os.environ.get("PYTHONHASHSEED") == "0"
sys.path.insert(0, os.path.dirname(__file__))
from huggingface_hub import hf_hub_download, list_repo_files
import importlib.util
spec = importlib.util.spec_from_file_location("bl", os.path.join(os.path.dirname(__file__), "benchmark_lens.py"))
src = open(spec.origin).read().split("# (name, repo, config, splits)")[0]  # reuse tokens()/ngrams() without rerunning the build
exec(src)
out = sys.argv[1]
index = pickle.load(open(out, "rb"))
meta = json.load(open(out.replace(".pkl", ".json")))
added = {}
# CMMLU
fs = list_repo_files("haonan-li/cmmlu", repo_type="dataset")
z = [f for f in fs if f.endswith(".zip")]
grams, items = set(), 0
for f in z:
    zf = zipfile.ZipFile(hf_hub_download("haonan-li/cmmlu", f, repo_type="dataset"))
    for n in zf.namelist():
        if n.endswith(".csv") and (n.startswith(("test/", "dev/")) or "/test/" in n or "/dev/" in n):
            for row in csv.reader(io.TextIOWrapper(zf.open(n), "utf-8")):
                t = tokens(" ".join(row))
                if len(t) >= N:
                    grams |= ngrams(t); items += 1
added["cmmlu"] = (grams, items, z)
# PIQA
fs = list_repo_files("ybisk/piqa", repo_type="dataset")
grams, items = set(), 0
cand = [f for f in fs if any(k in f for k in ("valid", "dev", "test")) and f.endswith((".jsonl", ".json", ".zip", ".parquet"))]
for f in cand:
    p = hf_hub_download("ybisk/piqa", f, repo_type="dataset")
    if f.endswith(".zip"):
        zf = zipfile.ZipFile(p); blobs = [zf.open(n).read().decode() for n in zf.namelist() if n.endswith((".jsonl", ".json"))]
    else:
        blobs = [open(p).read()]
    for b in blobs:
        for line in b.splitlines():
            try:
                row = json.loads(line)
            except Exception:
                continue
            t = tokens(" ".join(str(v) for v in row.values()) if isinstance(row, dict) else str(row))
            if len(t) >= N:
                grams |= ngrams(t); items += 1
added["piqa"] = (grams, items, cand)
for name, (g, items, files) in added.items():
    new = 0
    for x in g:
        if x not in index:
            index[x] = name; new += 1
    meta["benchmarks"][name] = dict(repo={"cmmlu": "haonan-li/cmmlu", "piqa": "ybisk/piqa"}[name], items=items, ngrams=len(g), added=new, files=files, errors=[])
    print(name, meta["benchmarks"][name])
meta["total_ngrams"] = len(index)
pickle.dump(index, open(out + ".tmp", "wb")); os.rename(out + ".tmp", out)
json.dump(meta, open(out.replace(".pkl", ".json"), "w"), indent=1)
print("index ngrams:", len(index))
