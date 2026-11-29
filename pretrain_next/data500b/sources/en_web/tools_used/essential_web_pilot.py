import pyarrow.parquet as pq, pyarrow as pa, pandas as pd, glob, sys, numpy as np, os
HEAD=int(os.environ.get("HEAD",800)); TAIL=int(os.environ.get("TAIL",250))
p=sys.argv[1]; n=int(sys.argv[2]); seed=int(sys.argv[3]); fwe_min=float(sys.argv[4]); mode=sys.argv[5]
TYPES={"Knowledge Article","Academic Writing","Tutorial","Nonfiction Writing","Documentation","News Article","News (Org.)","Personal Blog","Creative Writing"}
f=pq.ParquetFile(p); out=[]; tot=0
for g in range(f.num_row_groups):
    t=f.read_row_group(g,columns=["id","text","metadata","eai_taxonomy","quality_signals"]).to_pylist()
    for r in t:
        tot+=1
        e=r["eai_taxonomy"]; q=r["quality_signals"]["fasttext"]
        if e["extraction_artifacts"]["primary"]["label"]!="No Artifacts" or e["missing_content"]["primary"]["label"]!="No missing content": continue
        dt=e["document_type_v2"]["primary"]["label"]
        if mode=="strict" and dt not in {"Knowledge Article","Academic Writing","Tutorial","Nonfiction Writing","Documentation"}: continue
        if mode=="news" and dt not in {"News Article","News (Org.)","Personal Blog"}: continue
        if q["fineweb_edu_approx"]<fwe_min: continue
        if e["reasoning_depth"]["primary"]["label"] in ("No Reasoning",) : continue
        out.append(r)
print("total",tot,"kept",len(out))
rng=np.random.RandomState(seed); idx=rng.permutation(len(out))[:n]
import collections; print(collections.Counter(o["eai_taxonomy"]["document_type_v2"]["primary"]["label"] for o in out).most_common(8))
for i in idx:
    r=out[i]; x=r["text"]; s=x[:HEAD]+("\n[...]\n"+x[-TAIL:] if len(x)>HEAD+TAIL else x[HEAD:])
    print(f"===== fwe={r['quality_signals']['fasttext']['fineweb_edu_approx']:.2f} dclm={r['quality_signals']['fasttext']['dclm']:.2f} {r['eai_taxonomy']['document_type_v2']['primary']['label']} len={len(x)} url={r['metadata']['url']}\n{s}\n")
