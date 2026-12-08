p = '/opt/fd1t/code/fix_blockers/make_mix_1t.py'
s = open(p).read()
assert 'ind_en' not in s
old = '        c = json.load(open(f)); d = os.path.basename(os.path.dirname(f))\n'
assert s.count(old) == 1
new = old + ('        if c["group"] == "web_misc" and c.get("tokens_by_source") and set(c["tokens_by_source"]) <= {"industry2_en_hq"} and c["stats"]["tokens"] > 0:\n'
             '            c["group"] = "ind_en"   # industry2_en (patents/papers/tech; 60-doc audit clean) joins en_web; rest of web_misc stays out\n')
s = s.replace(old, new)
s = s.replace('DOM2G = dict(nemohq="en_web",', 'DOM2G = dict(ind_en="en_web", nemohq="en_web",')
assert 'ind_en="en_web"' in s
open(p, 'w').write(s); print('patched')
