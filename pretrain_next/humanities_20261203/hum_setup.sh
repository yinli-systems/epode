#!/bin/bash
# hum_setup.sh: add the humanities sources to the pipeline.
#  1 backups of code/sources.py, code/accepted_cuts.json, code/ingest_hf.py (.bak_pre_humanities_20261203)
#  2 ingest_hf.py: also read .jsonl.xz (pile-of-law) and .json files holding one JSON array (SylvanL TCM)
#  3 append sources_humanities_append.py to sources.py; accepted_cuts entries (top None: no e5 gate, filter v1.2 + rules + dedup + decon)
#  4 import check; list sizes of every new source (metadata only)
set -u; cd /opt/fd1t/code; H=/opt/flag_setup/humanities
for f in sources.py accepted_cuts.json ingest_hf.py; do [ -f $f.bak_pre_humanities_20261203 ] || cp -p $f $f.bak_pre_humanities_20261203; done
/opt/fd1t/venv/bin/python - <<'PY'
p = "/opt/fd1t/code/ingest_hf.py"; s = open(p).read()
if '".jsonl.xz"' not in s:
    s = s.replace('".jsonl.zst", ".jsonl.zstd", ".json"))', '".jsonl.zst", ".jsonl.zstd", ".json", ".jsonl.xz"))', 1)
    old = '    if path.endswith((".zst", ".zstd")):'
    new = '''    if path.endswith(".json"):                               # 12-03 humanities: a file holding ONE JSON array (SylvanL TCM)
        with open(path, encoding="utf-8") as f0:
            head = f0.read(4096).lstrip()
        if head.startswith("["):
            for r in json.load(open(path, encoding="utf-8")):
                if isinstance(r, dict): yield r
            return
    if path.endswith(".xz"):                                 # 12-03 humanities: pile-of-law ships .jsonl.xz
        import lzma
        for l in lzma.open(path, "rt", encoding="utf-8"):
            if l.strip(): yield json.loads(l)
        return
    if path.endswith((".zst", ".zstd")):'''
    assert old in s; s = s.replace(old, new, 1); open(p, "w").write(s); print("ingest_hf patched")
else: print("ingest_hf already patched")
PY
grep -q "humanities / social-science supplement" sources.py || { cat $H/sources_humanities_append.py >> sources.py; echo "sources appended"; }
/opt/fd1t/venv/bin/python - <<'PY'
import json
p = "/opt/fd1t/code/accepted_cuts.json"; a = json.load(open(p))
gate = "2026-12-03 (humanities supplement for s2): filter v1.2 + rules + dedup + decon, no e5 gate"
new = {f"ffw_{d}": dict(group="en_web", domain="hum_en", top=None, gate=gate) for d in ["philosophy", "law", "christianity", "economics", "finance",
       "history", "politics", "sociology", "psychology", "public_administration", "literature"]}
new.update({"pol_law": dict(group="en_ref", domain="hum_ref", top=None, gate=gate)})
new.update({s: dict(group="zh", domain="zh_hum", top=None, gate=gate) for s in ("zh_law_statutes", "zh_classical_gujilab", "zh_classical_daizhige", "zh_tcm_pretrain")})
add = {k: v for k, v in new.items() if k not in a}; a.update(add); json.dump(a, open(p, "w"), ensure_ascii=False, indent=1); print("accepted_cuts +", len(add))
PY
cd /opt/fd1t && /opt/fd1t/venv/bin/python -c "import sys; sys.path.insert(0,'code'); from sources import S; print('sources OK', len([k for k in S if k.startswith(('ffw_','pol_','zh_law','zh_classical','zh_tcm'))]))"
for s in ffw_philosophy pol_law zh_law_statutes zh_classical_gujilab zh_classical_daizhige zh_tcm_pretrain; do
  echo "$s: $(HF_HUB_OFFLINE=0 timeout 120 /opt/fd1t/venv/bin/python code/ingest_hf.py list $s 2>/dev/null | tail -1)"; done
