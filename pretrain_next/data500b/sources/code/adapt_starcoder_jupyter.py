"""Adapter: bigcode/starcoderdata `jupyter-scripts-dedup-filtered` (notebooks converted to .py by jupytext: markdown cells -> comments, no outputs).
Per-file licence list is present; no star count. Selection: licence list intersects permissive set; ast.parse OK (drops %magics-broken / py2 notebooks); code_filters.keep_file;
2k..120k chars; at least 8 non-comment code lines; jupytext YAML header kept as published (it is part of the file)."""
import os, sys, json, re, ast, hashlib, collections
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from normlib import ShardWriter
from code_filters import keep_file
import warnings; warnings.simplefilter("ignore")
OUT = "/opt/pretrain_next/data500b/norm/code/starcoder_jupyter"; RAW = "/opt/pretrain_next/data500b/raw/code/starcoder_jupyter"
OK = re.compile(r"mit|apache|bsd|isc|unlicense|cc0|zlib", re.I)
SEL = __doc__.split("Selection:")[1].strip()
def run(rel):
    tag = os.path.basename(rel).replace(".parquet", "")
    if ShardWriter.is_done(OUT, tag): print("skip", tag); return
    p = hf_hub_download("bigcode/starcoderdata", rel, repo_type="dataset", local_dir=RAW)
    w = ShardWriter(OUT, "starcoder_jupyter", "code", "permissive (per file, meta.licenses)", "bigcode/starcoderdata", "jupyter-scripts-dedup-filtered", os.environ.get("SC_REV", ""), SEL, tag)
    st = collections.Counter(); f = pq.ParquetFile(p); n = 0
    for i in range(f.metadata.num_row_groups):
        for r in f.read_row_group(i).to_pylist():
            n += 1; lic = r["max_stars_repo_licenses"] or ""
            if not OK.search(lic) or re.search(r"gpl|agpl|lgpl|mpl|epl|cc-by-sa|cc-by-nc", lic, re.I): st["license"] += 1; continue
            t = r["content"]
            if not (2000 <= len(t) <= 120000): st["size"] += 1; continue
            ok, why = keep_file(t, r["max_stars_repo_path"].replace(".ipynb", ".py"), r["max_stars_repo_name"], allow_ext=())
            if not ok: st[why] += 1; continue
            if sum(1 for l in t.split("\n") if l.strip() and not l.lstrip().startswith("#")) < 8: st["few_code_lines"] += 1; continue
            try: ast.parse(t)
            except Exception: st["ast_fail"] += 1; continue
            w.add(t, "code:python", orig_id=hashlib.sha1((r["max_stars_repo_name"] + "\0" + r["max_stars_repo_path"]).encode()).hexdigest()[:20],
                  meta=dict(repo=r["max_stars_repo_name"], path=r["max_stars_repo_path"], language="python", licenses=lic, kind="notebook_script"))
    w.reject(sum(st.values())); w.close(); os.remove(p); print("done", tag, "in", n, "kept", w.stats["docs"], "bytes", w.stats["bytes"], dict(st), flush=True)
if __name__ == "__main__":
    for rel in sys.argv[1:]: run(rel)
