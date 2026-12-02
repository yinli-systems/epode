# add finepdfs_edu_en_top / finepdfs_edu_zh_top to sources.py and accepted_cuts.json
import json, re
p = '/opt/fd1t/code/sources.py'; s = open(p).read()
assert 'finepdfs_edu_en_top' not in s
fn = '''

def _fpe_top(r, lid):
    """FinePDFs-Edu top tier (2026-12-02): mean page edu score >= 3.0 (top ~14% of docs, ~6% of tokens on the 000_00000 sample),
    whole-document language id == lid with score >= 0.9, >= 400 tokens."""
    sc = r.get("fw_edu_scores") or []
    if not sc or sum(sc) / len(sc) < 3.0: return False
    if r.get("full_doc_lid") != lid or (r.get("full_doc_lid_score") or 0) < 0.9: return False
    return (r.get("token_count") or 0) >= 400

'''
i = s.index('\nS = {'); s = s[:i] + fn + s[i:]
new = ('    # ---------------- 2026-12-02 top-tier education PDFs ----------------\n'
       '    "finepdfs_edu_en_top": dict(repo="HuggingFaceFW/finepdfs-edu", pat=["data/eng_Latn/*"], group="en_ref", lang="en", license="odc-by",\n'
       '        sel_desc="FinePDFs-Edu English, mean page edu score >= 3.0, doc lid eng >= 0.9, >= 400 tokens", keep=lambda r: _fpe_top(r, "eng_Latn"),\n'
       '        meta=_meta(["url", "token_count"])),\n'
       '    "finepdfs_edu_zh_top": dict(repo="HuggingFaceFW/finepdfs-edu", pat=["data/cmn_Hani/*"], group="zh", lang="zh", license="odc-by",\n'
       '        sel_desc="FinePDFs-Edu Chinese, mean page edu score >= 3.0, doc lid cmn >= 0.9, >= 400 tokens", keep=lambda r: _fpe_top(r, "cmn_Hani"),\n'
       '        meta=_meta(["url", "token_count"])),\n')
j = s.rindex('\n}'); s = s[:j] + '\n' + new.rstrip('\n') + s[j:]
open(p, 'w').write(s)
c = '/opt/fd1t/code/accepted_cuts.json'; a = json.load(open(c))
gate = "saga-native (v12 method): native thresholds + filter v1.2 + rules + dedup + decon; top edu PDFs (mean edu score >= 3.0)"
a['finepdfs_edu_en_top'] = dict(group='en_ref', domain='sci', top=None, gate=gate)
a['finepdfs_edu_zh_top'] = dict(group='zh', domain='zh_ref', top=None, gate=gate)
json.dump(a, open(c, 'w'), indent=1, ensure_ascii=False); print('ok')
