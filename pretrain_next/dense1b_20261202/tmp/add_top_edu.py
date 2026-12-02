# FineWeb-Edu score-5 upweighted as its own domain; DCLM-Baseline expanded; open textbooks (OpenStax, OER Commons)
import json
p = '/opt/fd1t/code/sources.py'; s = open(p).read()
assert 'fineweb_edu_s5' not in s
new = '''    # ---------------- top English edu text ----------------
    "fineweb_edu_s5": dict(repo="HuggingFaceFW/fineweb-edu", pat=["data/*/*.parquet"], group="en_ref", lang="en", license="odc-by",
        sel_desc="FineWeb-Edu int_score == 5 (score >= 4.5), all dumps; own domain fwedu5 so it is deduplicated only within en_ref and upweighted",
        keep=lambda r: (r.get("int_score") or 0) >= 5, meta=_meta(["score", "int_score", "dump", "url", "token_count"])),
    "dclm_hq2": dict(repo="mlfoundations/dclm-baseline-1.0-parquet", pat=["filtered/*/*.parquet", "filtered/*/*/*.parquet", "filtered/*/*/*/*.parquet"],
        group="en_web", lang="en", license="cc-by-4.0 (DCLM-Baseline 1.0)",
        sel_desc="DCLM-Baseline expansion: files 1,5,9,... (--every 4 --offset 1, disjoint from dclm_hq's every-28th from 0); fasttext_score >= 0.5",
        keep=lambda r: float(r.get("fasttext_score") or 0) >= 0.5, meta=_meta(["url", "fasttext_score", "language_score"])),
    "oercommons": dict(repo="common-pile/oercommons_filtered", pat=["*"], group="en_ref", lang="en", license="open licences (common-pile OER Commons)",
        sel_desc="OER Commons open educational resources (common-pile filtered)", meta=_meta(["id", "license"])),
    "openstax": dict(repo="crumb/openstax-text", pat=["*"], group="en_ref", lang="en", license="cc-by-4.0 (OpenStax textbooks)",
        sel_desc="OpenStax open textbooks (full text)", meta=_meta(["id"])),
'''
j = s.rindex('\n}'); s = s[:j] + '\n' + new.rstrip('\n') + s[j:]
open(p, 'w').write(s)
c = '/opt/fd1t/code/accepted_cuts.json'; a = json.load(open(c))
gate = "saga-native (v12 method): filter v1.2 + rules + dedup + decon; top English edu text"
a['fineweb_edu_s5'] = dict(group='en_ref', domain='fwedu5', top=None, gate=gate)
a['dclm_hq2'] = dict(group='en_web', domain='dclm', top=None, gate=gate)
a['oercommons'] = dict(group='en_ref', domain='ref_long', top=None, gate=gate)
a['openstax'] = dict(group='en_ref', domain='ref_long', top=None, gate=gate)
json.dump(a, open(c, 'w'), indent=1, ensure_ascii=False); print('ok')
