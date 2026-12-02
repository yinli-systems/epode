import json
p = '/opt/fd1t/code/sources.py'; s = open(p).read()
assert 'finepdfs_edu_en_top35' not in s
fn = '''

def _fpe_top35(r):
    """FinePDFs-Edu English top tier v2: mean page edu score >= 3.5, doc lid eng >= 0.9, >= 800 tokens
    (drops short worksheets, colouring packs and brochures that the >= 3.0 / 400-token cut let in)."""
    sc = r.get("fw_edu_scores") or []
    if not sc or sum(sc) / len(sc) < 3.5: return False
    if r.get("full_doc_lid") != "eng_Latn" or (r.get("full_doc_lid_score") or 0) < 0.9: return False
    return (r.get("token_count") or 0) >= 800

'''
i = s.index('\nS = {'); s = s[:i] + fn + s[i:]
new = ('    "finepdfs_edu_en_top35": dict(repo="HuggingFaceFW/finepdfs-edu", pat=["data/eng_Latn/*"], group="en_ref", lang="en", license="odc-by",\n'
       '        sel_desc="FinePDFs-Edu English, mean page edu score >= 3.5, doc lid eng >= 0.9, >= 800 tokens (replaces the >= 3.0 cut)", keep=_fpe_top35,\n'
       '        meta=_meta(["url", "token_count"])),\n')
j = s.rindex('\n}'); s = s[:j] + '\n' + new.rstrip('\n') + s[j:]
open(p, 'w').write(s)
c = '/opt/fd1t/code/accepted_cuts.json'; a = json.load(open(c))
a['finepdfs_edu_en_top35'] = dict
json.dump(a, open(c, 'w'), indent=1, ensure_ascii=False); print('ok')
