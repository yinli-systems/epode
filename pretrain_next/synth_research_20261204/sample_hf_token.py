#!/usr/bin/env python3
"""sample_hf_token.py OUT_DIR.
Uses the pod's HF token (read by huggingface_hub from HF_HOME/token; never printed) for what the anonymous datasets-server could not do:
  1 access check of the gated datasets (Nemotron-CC v2 / v2.1): can this account read them? (no terms are accepted here)
  2 FinePhrase-FAQ sample: the datasets-server returned HTTP 500 twice. Reads ONE row group from each of 4 parquet files spread over
    faq/ (HTTP range reads; footer first, then that row group's columns only) and keeps 300 random rows per file -> fp_faq.jsonl,
    same format as sample_rows.py (text = rollout_results[0].text, src = FineWeb-Edu source)."""
import ast, json, os, random, sys
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError
O = sys.argv[1]; os.makedirs(O, exist_ok=True); api = HfApi(); fs = HfFileSystem(); rnd = random.Random(1204)
for rid in ("nvidia/Nemotron-CC-v2.1", "nvidia/Nemotron-CC-v2"):
    try:
        api.auth_check(rid, repo_type="dataset"); print("ACCESS", rid, "yes", flush=True)
    except GatedRepoError:
        print("ACCESS", rid, "gated: this account has not been granted access", flush=True)
    except RepositoryNotFoundError:
        print("ACCESS", rid, "not found / no access", flush=True)
files = sorted(x for x in api.list_repo_files("HuggingFaceFW/finephrase", repo_type="dataset") if x.startswith("faq/") and x.endswith(".parquet"))
pick = [files[i] for i in sorted({len(files) // 8, 3 * len(files) // 8, 5 * len(files) // 8, 7 * len(files) // 8})]
rows = []
for fn in pick:
    with fs.open(f"datasets/HuggingFaceFW/finephrase/{fn}", "rb", block_size=8 << 20) as fh:
        pf = pq.ParquetFile(fh); md = pf.metadata; g = rnd.randrange(md.num_row_groups)
        print("FILE", fn, "row_groups", md.num_row_groups, "rows", md.num_rows, "rg", g, "rg_bytes", md.row_group(g).total_byte_size, flush=True)
        t = pf.read_row_group(g, columns=["text", "score", "url", "rollout_results"]).to_pylist()
    for r in rnd.sample(t, min(300, len(t))):
        rr = r["rollout_results"]; rr = ast.literal_eval(rr) if isinstance(rr, str) else rr; g0 = rr[0] if rr else {}
        rows.append(dict(name="fp_faq", sub="faq", text=g0.get("text") or "", src=r.get("text"),
                         meta=dict(finish=g0.get("finish_reason"), ctok=(g0.get("usage") or {}).get("completion_tokens"), score=r.get("score"), url=r.get("url"))))
with open(f"{O}/fp_faq.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("SAMPLED fp_faq", len(rows), flush=True)
