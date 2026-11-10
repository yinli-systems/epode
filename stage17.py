#!/usr/bin/env python3
"""Move a directory (or one big file) between pods through the shared /workspace volume (geesefs object storage).

Object storage pays per object, so many small files are packed into tar chunks of about --chunk-gb, and a file larger
than that is cut into raw byte ranges. Many chunks move at once (one object per writer/reader). Every chunk carries an
md5 computed while it is written; the reader recomputes it while unpacking.

  pack   (source pod)  manifest.json (every file: path, size, kind), then chunk_NNNNN.{tar|bin} + chunk_NNNNN.ok
         {md5, bytes}. Resumable: chunks whose .ok exists are skipped.
  unpack (target pod)  unpacks each chunk as soon as its .ok appears (so it can run while pack is still going), checks
         the md5, then at the end checks every file's size (and, for a single file, its sha256) against the manifest.
         Resumable: local markers in <dst parent>/.unstage17_<name>/.

usage: stage17.py pack   --src DIR|FILE --stage /workspace/.../xfer/NAME [--chunk-gb 4] [--jobs 12] [--exclude top-level names]
       stage17.py unpack --stage /workspace/.../xfer/NAME --dst DIR|FILE [--jobs 8]
"""
import argparse, fnmatch, hashlib, json, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

BUF = 16 << 20


def log(**d):
    print(json.dumps(dict(time=time.strftime('%H:%M:%S'), **d)), flush=True)


def put_json(path, obj):
    with open(path + '.tmp', 'w') as f:
        json.dump(obj, f); f.flush(); os.fsync(f.fileno())
    os.replace(path + '.tmp', path)


def plan(src, chunk, exclude):
    if os.path.isfile(src):
        z = os.path.getsize(src); n = max(1, -(-z // chunk))
        step = -(-z // n)
        return dict(single=True, files=[[os.path.basename(src), z, 'f']],
                    chunks=[dict(kind='range', file=os.path.basename(src), off=i * step, len=min(step, z - i * step)) for i in range(n)])
    files = []
    for root, dirs, names in os.walk(src):
        rel_root = os.path.relpath(root, src)
        if rel_root == '.':
            dirs[:] = [d for d in dirs if not any(fnmatch.fnmatch(d, p) for p in exclude)]
            names = [n for n in names if not any(fnmatch.fnmatch(n, p) for p in exclude)]
        dirs[:] = [d for d in dirs if d != '__pycache__']
        for n in names:
            p = os.path.join(root, n); rel = os.path.normpath(os.path.join(rel_root, n))
            if os.path.islink(p):
                files.append([rel, 0, 'l'])
            elif os.path.isfile(p):
                files.append([rel, os.path.getsize(p), 'f'])
        for d in dirs:                                   # symlinked directories are links, not walked
            p = os.path.join(root, d)
            if os.path.islink(p):
                files.append([os.path.normpath(os.path.join(rel_root, d)), 0, 'l'])
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(root, d))]
    files.sort()
    chunks, cur, cz = [], [], 0
    for rel, z, k in files:                              # files in path order, so a chunk is mostly one directory
        if cur and cz + z > chunk:
            chunks.append(dict(kind='tar', files=cur)); cur, cz = [], 0
        cur.append(rel); cz += z
    if cur:
        chunks.append(dict(kind='tar', files=cur))
    return dict(single=False, files=files, chunks=chunks)


def pack(a):
    os.makedirs(a.stage, exist_ok=True)
    mf = f'{a.stage}/manifest.json'
    if os.path.exists(mf):
        m = json.load(open(mf))
    else:
        m = plan(a.src, int(a.chunk_gb * 1e9), a.exclude); m['src'] = a.src
        if m['single']:
            m['sha256'] = None                            # filled in below, while the ranges are written
        put_json(mf, m)
    total = sum(z for _, z, _ in m['files'])
    log(event='pack_plan', files=len(m['files']), chunks=len(m['chunks']), gb=round(total / 1e9, 1))
    base = a.src if not m['single'] else os.path.dirname(a.src)
    def one(i):
        c = m['chunks'][i]; name = f'{a.stage}/chunk_{i:05d}'
        if os.path.exists(name + '.ok'):
            return 0
        h = hashlib.md5(); n = 0
        out = name + ('.bin' if c['kind'] == 'range' else '.tar')
        with open(out, 'wb') as g:
            if c['kind'] == 'range':
                with open(os.path.join(base, c['file']), 'rb') as f:
                    f.seek(c['off']); left = c['len']
                    while left:
                        b = f.read(min(BUF, left))
                        if not b:
                            raise IOError('short read ' + c['file'])
                        h.update(b); g.write(b); n += len(b); left -= len(b)
            else:
                p = subprocess.Popen(['tar', '-C', base, '--no-recursion', '-cf', '-', '-T', '-'], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                threading.Thread(target=lambda: (p.stdin.write(('\n'.join(c['files']) + '\n').encode()), p.stdin.close()), daemon=True).start()
                while b := p.stdout.read(BUF):
                    h.update(b); g.write(b); n += len(b)
                if p.wait():
                    raise RuntimeError(f'tar failed for chunk {i}')
            g.flush(); os.fsync(g.fileno())
        put_json(name + '.ok', dict(md5=h.hexdigest(), bytes=n, file=os.path.basename(out)))
        return n
    t0 = time.time(); done = 0
    with ThreadPoolExecutor(a.jobs) as pool:
        for k, n in enumerate(pool.map(one, range(len(m['chunks']))), 1):
            done += n
            if k % 25 == 0 or k == len(m['chunks']):
                dt = time.time() - t0
                log(event='pack_progress', chunks=k, of=len(m['chunks']), gb=round(done / 1e9, 1), mb_s=round(done / 1e6 / max(1, dt)))
    if m['single'] and not m.get('sha256'):
        h = hashlib.sha256()
        with open(a.src, 'rb') as f:                      # page cache: the ranges were just read
            while b := f.read(64 << 20):
                h.update(b)
        m['sha256'] = h.hexdigest(); put_json(mf, m)
    put_json(f'{a.stage}/PACK_DONE', dict(chunks=len(m['chunks']), sha256=m.get('sha256'), s=round(time.time() - t0)))
    log(event='pack_done', chunks=len(m['chunks']), s=round(time.time() - t0), sha256=(m.get('sha256') or '')[:16])


def unpack(a):
    mf = f'{a.stage}/manifest.json'
    while not os.path.exists(mf):
        time.sleep(5)
    m = json.load(open(mf))
    dst = a.dst if not m['single'] else os.path.dirname(os.path.abspath(a.dst))
    os.makedirs(dst, exist_ok=True)
    mark = os.path.join(os.path.dirname(os.path.abspath(a.dst)), '.unstage17_' + os.path.basename(a.stage.rstrip('/')))
    os.makedirs(mark, exist_ok=True)
    target = a.dst + '.part' if m['single'] else None
    if target and not os.path.exists(target):
        with open(target, 'wb') as f:
            f.truncate(m['files'][0][1])
    n_ch = len(m['chunks']); t0 = time.time(); moved = [0]
    def one(i):
        c = m['chunks'][i]; name = f'{a.stage}/chunk_{i:05d}'
        while not os.path.exists(name + '.ok'):
            time.sleep(3)
        ok = json.load(open(name + '.ok')); src = f'{a.stage}/{ok["file"]}'
        for attempt in range(5):
            h = hashlib.md5(); n = 0
            try:
                with open(src, 'rb') as f:
                    if c['kind'] == 'range':
                        with open(target, 'r+b') as g:
                            g.seek(c['off'])
                            while b := f.read(BUF):
                                h.update(b); g.write(b); n += len(b)
                    else:
                        p = subprocess.Popen(['tar', '-C', dst, '-xf', '-'], stdin=subprocess.PIPE)
                        while b := f.read(BUF):
                            h.update(b); p.stdin.write(b); n += len(b)
                        p.stdin.close()
                        if p.wait():
                            raise RuntimeError('tar -x failed')
                if n == ok['bytes'] and h.hexdigest() == ok['md5']:
                    open(f'{mark}/{i:05d}', 'w').write(ok['md5']); moved[0] += n
                    return True
                log(event='chunk_mismatch', chunk=i, got=n, want=ok['bytes'], attempt=attempt + 1)
            except Exception as e:
                log(event='chunk_error', chunk=i, err=str(e)[:200], attempt=attempt + 1)
            time.sleep(10 * (attempt + 1))                # eventual consistency: the object may still be arriving
        return False
    todo = [i for i in range(n_ch) if not os.path.exists(f'{mark}/{i:05d}')]
    log(event='unpack_plan', chunks=n_ch, todo=len(todo))
    fails = []
    with ThreadPoolExecutor(a.jobs) as pool:
        for k, (i, ok) in enumerate(zip(todo, pool.map(one, todo)), 1):
            if not ok:
                fails.append(i)
            if k % 25 == 0 or k == len(todo):
                dt = time.time() - t0
                log(event='unpack_progress', chunks=k, of=len(todo), gb=round(moved[0] / 1e9, 1), mb_s=round(moved[0] / 1e6 / max(1, dt)))
    bad = []
    if m['single']:
        h = hashlib.sha256()
        with open(target, 'rb') as f:
            while b := f.read(64 << 20):
                h.update(b)
        while not os.path.exists(f'{a.stage}/PACK_DONE'):
            time.sleep(5)
        want = json.load(open(f'{a.stage}/PACK_DONE')).get('sha256')
        if h.hexdigest() != want:
            bad.append(f'sha256 {h.hexdigest()[:16]} != {str(want)[:16]}')
        elif not fails:
            os.replace(target, a.dst)
    else:
        for rel, z, k in m['files']:
            p = os.path.join(dst, rel)
            if (k == 'f' and (not os.path.isfile(p) or os.path.getsize(p) != z)) or (k == 'l' and not os.path.islink(p)):
                bad.append(rel)
    log(event='unpack_done', ok=not bad and not fails, failed_chunks=fails[:10], bad=len(bad), examples=bad[:5],
        min=round((time.time() - t0) / 60, 1))
    sys.exit(1 if bad or fails else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['pack', 'unpack']); ap.add_argument('--src'); ap.add_argument('--dst'); ap.add_argument('--stage', required=True)
    ap.add_argument('--chunk-gb', type=float, default=4); ap.add_argument('--jobs', type=int, default=12); ap.add_argument('--exclude', nargs='*', default=[])
    a = ap.parse_args()
    pack(a) if a.mode == 'pack' else unpack(a)


if __name__ == '__main__':
    main()
