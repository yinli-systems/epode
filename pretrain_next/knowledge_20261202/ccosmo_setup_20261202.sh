#!/bin/bash
# ccosmo_setup_20261202.sh: register ccosmo_zh_textbook (sources.py + accepted_cuts, backups first), self-test the render on the probe file
cd /opt/fd1t; source code/env.sh; K=/opt/pretrain_next/knowledge_20261202
grep -q '"ccosmo_zh_textbook"' code/sources.py || { cp code/sources.py code/sources.py.bak_pre_ccosmo_20261202; cat $K/sources_ccosmo_append.py >> code/sources.py; echo "sources.py patched"; }
$PY - <<'PY'
import json, shutil, glob, sys, collections
p = "/opt/fd1t/code/accepted_cuts.json"; d = json.load(open(p))
if "ccosmo_zh_textbook" not in d:
    shutil.copy(p, p + ".bak_pre_ccosmo_20261202")
    d["ccosmo_zh_textbook"] = dict(group="zh", domain="zh_syn", top=None, synthetic=True,
        gate="2026-12-02 (no commercial use planned): textbook formats only, prompt-echo labels stripped, char-8 rep <= 0.2; "
             "filter v1.2 + decon + dedup + paragraph Bloom; SYNTHETIC: zh_syn fixed at 1 epoch in s1; 200-doc sample audit + chunk_qa")
    json.dump(d, open(p, "w"), ensure_ascii=False, indent=1); print("accepted_cuts patched")
sys.path.insert(0, "/opt/fd1t/code"); from sources import S; import ingest_hf as I, pyarrow.parquet as pq
rows = pq.read_table(glob.glob("/opt/fd1t/raw/chinese_cosmopedia_probe/data/*.parquet")[0]).slice(0, 20000).to_pylist()
out = [(r["data_format"], I.doc_of(S["ccosmo_zh_textbook"], r)) for r in rows]
C = collections.Counter((f, bool(t)) for f, t in out); print(sorted(C.items()))
kept = [t for f, t in out if t]; print("first lines after strip:", collections.Counter(t.split("\n")[0][:14] for t in kept).most_common(8))
PY
$PY code/ingest_hf.py list ccosmo_zh_textbook 2>&1 | tail -1
