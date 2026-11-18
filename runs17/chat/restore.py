"""Rebuilds /opt/chat17 work files from /workspace/chat17_persist/MANIFEST.jsonl (written by persist.py) on a new pod.
append files: parts concatenated in offset order (gaps or overlaps abort that file); file: latest copy; tree: every tar in
time order. Every object is md5-checked before use. Then writes persist.state.json so persist.py continues where it was.
usage: restore.py [--dry]"""
import hashlib, json, os, sys, tarfile
C = '/opt/chat17'; W = '/workspace/chat17_persist'; dry = '--dry' in sys.argv


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()


recs = [json.loads(l) for l in open(f'{W}/MANIFEST.jsonl')]
void = {r['obj'] for r in recs if r['kind'] == 'void'}                 # objects declared invalid (e.g. rows from a dead server)
recs = [r for r in recs if r['kind'] != 'void' and r['obj'] not in void]
last_epoch = {}
for r in recs:
    if r['kind'] == 'append': last_epoch[r['local']] = r.get('epoch')    # parts of an earlier epoch (file replaced) are dropped
recs = [r for r in recs if r['kind'] != 'append' or r.get('epoch') == last_epoch[r['local']]]
st = {}; by = {}
for r in recs: by.setdefault((r['kind'], r['local']), []).append(r)
for (kind, local), rs in sorted(by.items()):
    rs.sort(key=lambda r: r['time'])
    for r in rs:
        if md5(r['obj']) != r['md5']: raise SystemExit(f'RESTORE_MD5_FAIL {r["obj"]}')
    if dry: print('WOULD', kind, local, len(rs), sum(r['bytes'] for r in rs)); continue
    os.makedirs(os.path.dirname(local), exist_ok=True)
    if kind == 'append':
        rs.sort(key=lambda r: r['offset']); off = 0
        with open(local + '.restore', 'wb') as g:
            for r in rs:
                if r['offset'] != off: raise SystemExit(f'RESTORE_GAP {local} at {off} next part {r["offset"]}')
                g.write(open(r['obj'], 'rb').read()); off += r['length']
        os.replace(local + '.restore', local); st['off:' + local] = off
    elif kind == 'file':
        r = rs[-1]
        with open(r['obj'], 'rb') as f, open(local + '.restore', 'wb') as g:
            for b in iter(lambda: f.read(1 << 24), b''): g.write(b)
        os.replace(local + '.restore', local); st['sig:' + local] = f'{os.path.getsize(local)}:{os.path.getmtime(local)}'
    elif kind == 'tree':
        seen = {}
        for r in rs:
            with tarfile.open(r['obj']) as t: t.extractall(C)
        for dp, _, fs in os.walk(local):
            for fn in fs:
                fp = os.path.join(dp, fn); seen[fp] = f'{os.path.getsize(fp)}:{os.path.getmtime(fp)}'
        st['tree:' + local] = seen
    print('RESTORED', kind, local, len(rs), flush=True)
if not dry:
    json.dump(st, open(f'{C}/persist.state.json', 'w')); print('RESTORE_DONE', len(by))
