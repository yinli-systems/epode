"""Backup of this session's data to /workspace/saga_loop/backup_1126 (2026-11-26)
token and data"). Copies, fsyncs and md5-verifies (read back from /workspace) every file of:
  distill/out (teacher generation so far), reels_s5c (decontaminated 5.24B-token synthetic reels), reels_s5 (before the second pass),
  kshards3 (converted synthetic text), dl/synth (raw public downloads), code + distill scripts and logs.
The teacher model weights (re-downloadable from Hugging Face) are not copied. Writes MANIFEST.json (path, bytes, md5) at the end.
usage: backup_1126.py [workers]"""
import hashlib, json, os, shutil, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
L = '/opt/saga_loop'; DST = '/workspace/saga_loop/backup_1126'; W = int(sys.argv[1]) if len(sys.argv) > 1 else 8
SRC = ['distill/out', 'reels_s5c', 'reels_s5', 'kshards3', 'dl/synth', 'code', 'distill']
SKIP_EXT = ('.nsys-rep', '.qdstrm')


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(64 << 20), b''): h.update(b)
    return h.hexdigest()


def one(rel):
    s, d = f'{L}/{rel}', f'{DST}/{rel}'; os.makedirs(os.path.dirname(d), exist_ok=True)
    m = md5(s)
    for t in range(4):
        if not (os.path.exists(d) and os.path.getsize(d) == os.path.getsize(s) and md5(d) == m):
            shutil.copyfile(s, d + '.part'); os.replace(d + '.part', d)
            subprocess.run(['sync', d], check=False)          # coreutils fsync works on geesefs; os.fsync(O_RDONLY) gives ENXIO
        if md5(d) == m: return rel, os.path.getsize(s), m, True
    return rel, os.path.getsize(s), m, False


files = []
for top in SRC:
    for r, ds, fs in os.walk(f'{L}/{top}'):
        if top == 'distill' and os.path.relpath(r, L) != 'distill': continue   # distill/out handled separately; skip nested dirs
        for x in fs:
            p = os.path.join(r, x)
            if os.path.isfile(p) and not os.path.islink(p) and not x.endswith(SKIP_EXT): files.append(os.path.relpath(p, L))
files = sorted(set(files)); tot = sum(os.path.getsize(f'{L}/{f}') for f in files)
print('BACKUP files', len(files), 'bytes', tot, flush=True)
out = []; bad = 0
with ProcessPoolExecutor(W) as ex:
    for i, (rel, n, m, ok) in enumerate(ex.map(one, files, chunksize=4)):
        out.append(dict(path=rel, bytes=n, md5=m, ok=ok)); bad += not ok
        if i % 200 == 0: print('BACKUP progress', i, 'of', len(files), flush=True)
json.dump(out, open(f'{DST}/MANIFEST.json', 'w'), indent=0)
subprocess.run(['sync', f'{DST}/MANIFEST.json'], check=False)
print('BACKUP_DONE', len(out), 'files', tot, 'bytes', 'failed', bad, flush=True)
