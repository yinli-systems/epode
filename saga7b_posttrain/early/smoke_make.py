"""Make tiny smoke-test copies of the generators (same code, tiny sizes) -> /opt/saga_loop/code/smoke/*.py"""
import re, os
C = '/opt/saga_loop/code'; O = f'{C}/smoke'; os.makedirs(O, exist_ok=True)
SUB = {
 'r15_reason.py': [(r'select\(range\(3000\)\)', 'select(range(15))'), (r'select\(range\(2000\)\)', 'select(range(10))'), (r'max_tokens=12000', 'max_tokens=3000')],
 'r17_code.py': [(r'select\(range\(6000\)\)', 'select(range(20))'), (r"load_dataset\('yale-nlp/FOLIO', split='train'\)", "load_dataset('yale-nlp/FOLIO', split='train').select(range(20))")],
 'r18_style.py': [(r'for _ in range\(110\)', 'for _ in range(1)'), (r'for _ in range\(60\)', 'for _ in range(1)'), (r'for _ in range\(28\)', 'for _ in range(1)'),
                  (r'range\(2600\)', 'range(20)'), (r'range\(3200\)', 'range(20)'), (r'range\(2500\)', 'range(20)'), (r'TC\[:1200\]', 'TC[:20]')],
 'r19_long.py': [(r'>= 1400', '>= 3'), (r'wiki\(path, 160000,', 'wiki(path, 3000,'), (r'len\(sets\) < 1600', 'len(sets) < 4'), (r'^NC = 700$', 'NC = 4'), (r'R\.randint\(45, 85\)', 'R.randint(31, 33)')],
}
for f, subs in SUB.items():
    s = open(f'{C}/{f}').read()
    for a, b in subs:
        s2 = re.sub(a, b, s, flags=re.M)
        if s2 == s: print('WARN no match', f, a)
        s = s2
    s = s.replace("sys.path.insert(0, '/opt/saga_loop/code')", "sys.path.insert(0, '/opt/saga_loop/code')", 1)
    open(f'{O}/{f}', 'w').write(s); print('SMOKE_MADE', f)
