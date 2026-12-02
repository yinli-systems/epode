#!/bin/bash
# knowledge_setup_20261202.sh: opencc into the fd1t venv, FineWiki sources + accepted_cuts entries
# (backups first), then probe the first enwiki and zhwiki files.
cd /opt/fd1t; source code/env.sh
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/xdg_cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_home/datasets \
  TRITON_CACHE_DIR=/opt/triton_cache PIP_CACHE_DIR=/opt/pip_cache UV_CACHE_DIR=/opt/uv_cache VIRTUALENV_OVERRIDE_APP_DATA=/opt/venv_appdata
mkdir -p $TMPDIR $PIP_CACHE_DIR $UV_CACHE_DIR
K=/opt/pretrain_next/knowledge_20261202
$PY -c "import opencc" 2>/dev/null || $PY -m pip install -q opencc 2>&1 | tail -2
$PY -c "import opencc; c=opencc.OpenCC('t2s.json'); print('opencc', c.convert('中華人民共和國的歷史與發展，資訊軟體'))"
grep -q '"finewiki_en"' code/sources.py || { cp code/sources.py code/sources.py.bak_pre_finewiki_20261202; cat $K/sources_knowledge_append.py >> code/sources.py; echo "sources.py patched"; }
$PY - <<'PY'
import json, shutil
p = "/opt/fd1t/code/accepted_cuts.json"; d = json.load(open(p))
if "finewiki_en" not in d:
    shutil.copy(p, p + ".bak_pre_finewiki_20261202")
    g = "2026-12-02 (knowledge audit): FineWiki Aug 2025; filter v1.2 + decon + near-dup + paragraph Bloom against the packed 2023 wiki; 200-doc sample audit + chunk_qa"
    d["finewiki_en"] = dict(group="en_ref", domain="wiki", top=None, gate=g)
    d["finewiki_zh"] = dict(group="zh", domain="zh_ref", top=None, gate=g + "; OpenCC t2s")
    json.dump(d, open(p, "w"), ensure_ascii=False, indent=1); print("accepted_cuts patched")
print({k: v["domain"] for k, v in d.items() if not k.startswith("_") and v.get("domain") == "zh_ref"})
PY
$PY code/ingest_hf.py list finewiki_zh 2>&1 | tail -2
$PY code/ingest_hf.py list finewiki_en 2>&1 | tail -1
