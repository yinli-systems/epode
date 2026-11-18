"""Keeps the chat pod's work on the shared /workspace volume while it runs (a pod stop wipes /opt).
Watch list (/opt/chat17/persist.list), one entry per line:  MODE  LOCAL_PATH        (MODE = append | file | tree)
  append  growing jsonl file: the complete lines added since the last pass go to a new part file (no rewrite of old ones)
  file    whole file, copied again when its size or mtime changed
  tree    directory, as a tar of the files changed since the last pass
Every copy goes to a NEW object name (geesefs can serve a stale copy of an overwritten object), is read back and md5-checked,
and is recorded in /workspace/chat17_persist/MANIFEST.jsonl (local path, object, bytes, md5). restore.sh rebuilds /opt/chat17
from the manifest. State (offsets, signatures) in /opt/chat17/persist.state.json.
usage: persist.py once | loop [--every 300]"""
import hashlib, json, os, sys, tarfile, time
C = '/opt/chat17'; W = '/workspace/chat17_persist'; LIST = f'{C}/persist.list'; STATE = f'{C}/persist.state.json'


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()


def put(src_bytes_path, rel, kind, local, extra=None):
    ts = time.strftime('%Y%m%dT%H%M%S', time.gmtime()) + f'_{time.time_ns() % 1000000:06d}'
    obj = f'{W}/{rel}.{ts}'
    os.makedirs(os.path.dirname(obj), exist_ok=True)
    a = md5(src_bytes_path)
    with open(src_bytes_path, 'rb') as f, open(obj + '.part', 'wb') as g:
        for b in iter(lambda: f.read(1 << 24), b''): g.write(b)
    os.replace(obj + '.part', obj)
    b = md5(obj)
    if a != b: raise RuntimeError(f'md5 mismatch {obj} {a} {b}')
    rec = dict(time=ts, kind=kind, local=local, obj=obj, bytes=os.path.getsize(obj), md5=a, **(extra or {}))
    with open(f'{W}/MANIFEST.jsonl', 'a') as m: m.write(json.dumps(rec) + '\n')
    return rec


def one_pass(st):
    if not os.path.exists(LIST): return []
    done = []
    for line in open(LIST):
        line = line.strip()
        if not line or line.startswith('#'): continue
        mode, p = line.split(None, 1)
        rel = os.path.relpath(p, C)
        try:
            if mode == 'append' and os.path.exists(p):
                ino = os.stat(p).st_ino; size = os.path.getsize(p)
                if st.get('ino:' + p) not in (None, ino) or size < st.get('off:' + p, 0):   # replaced / truncated: new epoch
                    print('PERSIST_RESET', p, flush=True); st['off:' + p] = 0
                st['ino:' + p] = ino; off = st.get('off:' + p, 0)
                if size <= off: continue
                with open(p, 'rb') as f:
                    f.seek(off); data = f.read(size - off)
                cut = data.rfind(b'\n') + 1                      # complete lines only
                if cut == 0: continue
                tmp = f'{C}/.persist_tmp'
                with open(tmp, 'wb') as g: g.write(data[:cut])
                rec = put(tmp, rel + '.part', 'append', p, dict(offset=off, length=cut, epoch=ino)); os.remove(tmp)
                st['off:' + p] = off + cut; done.append(rec)
            elif mode == 'file' and os.path.exists(p):
                sig = f'{os.path.getsize(p)}:{os.path.getmtime(p)}'
                if st.get('sig:' + p) == sig or time.time() - os.path.getmtime(p) < 30: continue   # unchanged / still being written
                rec = put(p, rel, 'file', p); st['sig:' + p] = sig; done.append(rec)
            elif mode == 'tree' and os.path.isdir(p):
                seen = st.get('tree:' + p, {}); changed = []
                for dp, _, fs in os.walk(p):
                    for fn in fs:
                        fp = os.path.join(dp, fn)
                        if fn.endswith(('.part', '.tmp')): continue
                        sig = f'{os.path.getsize(fp)}:{os.path.getmtime(fp)}'
                        if seen.get(fp) != sig and time.time() - os.path.getmtime(fp) > 30: changed.append((fp, sig))
                if not changed: continue
                tmp = f'{C}/.persist_tmp.tar'
                with tarfile.open(tmp, 'w') as t:
                    for fp, _ in changed: t.add(fp, arcname=os.path.relpath(fp, C))
                rec = put(tmp, rel + '.tree.tar', 'tree', p, dict(files=len(changed))); os.remove(tmp)
                for fp, sig in changed: seen[fp] = sig
                st['tree:' + p] = seen; done.append(rec)
        except Exception as e:
            print('PERSIST_ERROR', p, str(e)[:200], flush=True)
    return done


def main():
    os.makedirs(W, exist_ok=True)
    st = json.load(open(STATE)) if os.path.exists(STATE) else {}
    every = int(sys.argv[sys.argv.index('--every') + 1]) if '--every' in sys.argv else 300
    while True:
        recs = one_pass(st)
        json.dump(st, open(STATE + '.tmp', 'w')); os.replace(STATE + '.tmp', STATE)
        for r in recs: print('PERSISTED', r['kind'], r['local'], r['bytes'], r['md5'], flush=True)
        print('PERSIST_PASS', time.strftime('%H:%M:%S', time.gmtime()), len(recs), flush=True)
        if sys.argv[1] == 'once': break
        time.sleep(every)


if __name__ == '__main__':
    main()
