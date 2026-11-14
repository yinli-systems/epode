"""stage30: every new domain in one place, per worker, with md5 sums and token counts.
/opt/t18/weak/stage30/w{0,1}/<domain>/part_*.u16 + MD5SUMS + manifest30.json.  Hard links (same filesystem), so no
second copy on disk; law29 / life29 are written here directly by refilter30.py."""
import os, glob, json, hashlib, subprocess, sys, numpy as np
ST = '/opt/t18/weak/stage30'
SRC = {d: f'/opt/t18/weak/reason30/out/w{{w}}/{d}' for d in ('aqua30', 'med30', 'rev30', 'dis30', 'long30', 'moral30', 'yn30')}
SRC['var30'] = '/opt/t18/weak/var30/out/w{w}/var30'
for d, pat in SRC.items():
    for w in (0, 1):
        od = f'{ST}/w{w}/{d}'; os.makedirs(od, exist_ok=True)
        for f in glob.glob(f'{od}/part_*.u16'): os.remove(f)
        for f in sorted(glob.glob(pat.format(w=w) + '/part_*.u16')): os.link(f, f'{od}/{os.path.basename(f)}')
man = {}
for w in (0, 1):
    for od in sorted(glob.glob(f'{ST}/w{w}/*')):
        d = os.path.basename(od); toks = docs = 0; lines = []
        for f in sorted(glob.glob(od + '/part_*.u16')):
            a = np.fromfile(f, dtype=np.uint16); z = int((a == 0).sum()); docs += max(0, z - 1); toks += len(a) - z
            h = hashlib.md5(open(f, 'rb').read()).hexdigest(); lines.append(f'{h}  {os.path.basename(f)}')
        open(od + '/MD5SUMS', 'w').write('\n'.join(lines) + '\n')
        man.setdefault(d, {})[f'w{w}'] = dict(tokens=toks, docs=docs, parts=len(lines))
json.dump(man, open(f'{ST}/manifest30.json', 'w'), indent=1)
for d, v in man.items(): print(f"{d:10s} w0 {v.get('w0',{}).get('tokens',0)/1e6:8.2f}M ({v.get('w0',{}).get('docs',0)} docs)  w1 {v.get('w1',{}).get('tokens',0)/1e6:8.2f}M")
print(subprocess.run(f'du -sh {ST}', shell=True, capture_output=True, text=True).stdout)
