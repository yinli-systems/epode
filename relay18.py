#!/usr/bin/env python3
"""Relay for sync v6 (outer_sync18): carries one pod's exchange files to a shared store and the peer's files back.

The trainer only ever touches the LOCAL root (--root). This process mirrors
  up    hb_w<me>.json, attach_req_w<me>.json, attach_ack_w<me>.json, a<nonce>/sig_w<me>.json            (when changed)
        a<nonce>/r<round>_w<me>.p00..p31.bin once the trainer wrote r<round>_w<me>.ok, then a manifest
        r<round>_w<me>.ok in the store listing every part's size and md5 (written last)
  down  the peer's control files, and the peer's round parts once its manifest is in the store: each part is copied to
        a temp name, checked against the manifest (size + md5) and renamed; the local .ok is written last
  ckpt  when this pod's trainer answered an attach request (attach_ack_w<me>.json), the checkpoint it names is packed
        into <store>/ckpt_<nonce> with stage17.py for the joiner
  tidy  round files older than the newest two rounds, and exchange dirs of earlier attaches

Every store operation runs in its own short-lived process with a timeout, at most --par at a time and in 8 MB
chunks: on 2026-11-10 the /workspace mount hung twice under 32 concurrent 216 MB reads issued by the trainer itself.
If the store stops answering, only these helper processes hang; the relay reports it in <root>/relay_status.json,
stops touching the store and probes it once a minute. The trainers then detach and keep training alone.

usage: relay18.py --root /opt/outer18 --store /workspace/keyframe_v12_20261106/outer18 --me 0 --run /opt/.../runs7b/main
       relay18.py --copy SRC DST        (helper: chunked copy, prints "<bytes> <md5>")
"""
import argparse, glob, hashlib, json, os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

ROUND = re.compile(r'^r(\d{6})_w(\d)\.(p\d\d\.bin|ok)$')
HERE = os.path.abspath(__file__)


def log(**d):
    print(json.dumps(dict(time=time.strftime('%H:%M:%S'), **d)), flush=True)


def copy_main(src, dst):
    h = hashlib.md5(); n = 0
    with open(src, 'rb') as f, open(dst, 'wb') as g:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b); g.write(b); n += len(b)
        g.flush(); os.fsync(g.fileno())
    print(n, h.hexdigest(), flush=True)


class StoreDown(Exception):
    pass


class Relay:
    def __init__(s, a):
        s.a, s.root, s.store, s.me, s.peer = a, a.root.rstrip('/'), a.store.rstrip('/'), a.me, 1 - a.me
        s.sent = {}; s.got = {}; s.up_rounds = set(); s.down_rounds = set(); s.staged = set(); s.fail = 0; s.t_status = 0
        os.makedirs(s.root, exist_ok=True)

    # ---------------------------------------------------------------- store operations, each in a killable process
    def run(s, cmd, timeout):
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            out, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            try:
                p.communicate(timeout=5)
            except Exception:
                pass                                            # stuck in the mount: abandon it
            raise StoreDown(f'timeout {timeout}s: {" ".join(cmd[-2:])[-120:]}')
        if p.returncode:
            raise IOError(f'{cmd[-2:]}: {err.strip()[-200:]}')
        return out

    def copy(s, src, dst, timeout=None):
        n, md5 = s.run([sys.executable, HERE, '--copy', src, dst], timeout or s.a.op_timeout).split()
        return int(n), md5

    def sh(s, script, timeout=60):
        return s.run(['bash', '-c', script], timeout)

    def read_store(s, rel):
        try:
            return s.sh(f'cat {s.store}/{rel} 2>/dev/null || true', 30)
        except IOError:
            return ''

    # ---------------------------------------------------------------- small control files
    def control(s, nonce):
        for name in (f'hb_w{s.me}.json', f'attach_req_w{s.me}.json', f'attach_ack_w{s.me}.json') + ((f'a{nonce}/sig_w{s.me}.json',) if nonce else ()):
            p = f'{s.root}/{name}'
            if os.path.exists(p):
                key = (os.path.getsize(p), os.path.getmtime(p))
                if s.sent.get(name) != key:
                    s.sh(f'mkdir -p {os.path.dirname(f"{s.store}/{name}")} && cp {p} {s.store}/{name}.up{s.me} && mv {s.store}/{name}.up{s.me} {s.store}/{name}', 60)
                    s.sent[name] = key
        for name in (f'hb_w{s.peer}.json', f'attach_req_w{s.peer}.json', f'attach_ack_w{s.peer}.json') + ((f'a{nonce}/sig_w{s.peer}.json',) if nonce else ()):
            txt = s.read_store(name)
            if txt and s.got.get(name) != txt:
                try:
                    json.loads(txt)
                except ValueError:
                    continue                                    # half-written: next cycle
                os.makedirs(os.path.dirname(f'{s.root}/{name}'), exist_ok=True)
                with open(f'{s.root}/{name}.tmp', 'w') as f:
                    f.write(txt)
                os.replace(f'{s.root}/{name}.tmp', f'{s.root}/{name}'); s.got[name] = txt

    # ---------------------------------------------------------------- round files
    def push_round(s, nonce, r):
        d, sd = f'{s.root}/a{nonce}', f'{s.store}/a{nonce}'
        parts = sorted(os.path.basename(p) for p in glob.glob(f'{d}/r{r:06d}_w{s.me}.p*.bin'))
        t0 = time.time()
        with ThreadPoolExecutor(s.a.par) as pool:
            res = list(pool.map(lambda n: s.copy(f'{d}/{n}', f'{sd}/{n}'), parts))
        man = {n: [z, m] for n, (z, m) in zip(parts, res)}
        tmp = f'{s.root}/.man_{r}_{s.me}.json'
        json.dump(dict(round=r, parts=man), open(tmp, 'w'))
        s.sh(f'cp {tmp} {sd}/r{r:06d}_w{s.me}.ok', 60); os.remove(tmp)
        gb = sum(z for z, _ in res) / 1e9
        log(event='up', nonce=nonce, round=r, gb=round(gb, 2), s=round(time.time() - t0, 1), mb_s=round(gb * 1e3 / max(.1, time.time() - t0)))

    def pull_round(s, nonce, r, man):
        d, sd = f'{s.root}/a{nonce}', f'{s.store}/a{nonce}'
        os.makedirs(d, exist_ok=True); t0 = time.time()
        def one(item):
            n, (z, m) = item
            for k in range(4):
                got = s.copy(f'{sd}/{n}', f'{d}/.{n}.dl')
                if got == (z, m):
                    os.replace(f'{d}/.{n}.dl', f'{d}/{n}'); return True
                log(event='part_mismatch', part=n, got=list(got), want=[z, m], attempt=k + 1); time.sleep(3 * (k + 1))
            return False
        with ThreadPoolExecutor(s.a.par) as pool:
            ok = all(pool.map(one, man['parts'].items()))
        if ok:
            with open(f'{d}/.ok.tmp{r}', 'w') as f:
                f.write(str(sum(z for z, _ in man['parts'].values())))
            os.replace(f'{d}/.ok.tmp{r}', f'{d}/r{r:06d}_w{s.peer}.ok')
        gb = sum(z for z, _ in man['parts'].values()) / 1e9
        log(event='down', nonce=nonce, round=r, ok=ok, gb=round(gb, 2), s=round(time.time() - t0, 1), mb_s=round(gb * 1e3 / max(.1, time.time() - t0)))
        return ok

    def rounds(s, nonce):
        d, sd = f'{s.root}/a{nonce}', f'{s.store}/a{nonce}'
        if not os.path.isdir(d):
            return
        s.sh(f'mkdir -p {sd}', 60)
        mine = sorted(int(m.group(1)) for n in os.listdir(d) if (m := ROUND.match(n)) and m.group(3) == 'ok' and int(m.group(2)) == s.me)
        for r in mine:
            if (nonce, r) not in s.up_rounds:
                s.push_round(nonce, r); s.up_rounds.add((nonce, r))
        listing = s.sh(f'ls {sd} 2>/dev/null || true', 60).split()
        theirs = sorted(int(m.group(1)) for n in listing if (m := ROUND.match(n)) and m.group(3) == 'ok' and int(m.group(2)) == s.peer)
        for r in theirs:
            if (nonce, r) in s.down_rounds or os.path.exists(f'{d}/r{r:06d}_w{s.peer}.ok'):
                s.down_rounds.add((nonce, r)); continue
            try:
                man = json.loads(s.read_store(f'a{nonce}/r{r:06d}_w{s.peer}.ok'))
            except ValueError:
                continue
            if s.pull_round(nonce, r, man):
                s.down_rounds.add((nonce, r))
        # tidy: the trainer removes its own old local files; here the mirrored copies of rounds older than the newest two
        if mine and theirs:
            cut = min(mine[-1], theirs[-1]) - 2
            for n in os.listdir(d):
                m = ROUND.match(n)
                if m and int(m.group(2)) == s.peer and int(m.group(1)) < cut:
                    os.remove(f'{d}/{n}')
            old = [n for n in listing if (m := ROUND.match(n)) and int(m.group(2)) == s.me and int(m.group(1)) < cut]
            if old:
                s.sh('cd %s && rm -f %s' % (sd, ' '.join(old)), 120)

    def old_dirs(s, nonce):
        for p in glob.glob(f'{s.root}/a*'):
            if os.path.isdir(p) and os.path.basename(p) != f'a{nonce}' and time.time() - os.path.getmtime(p) > 1800:
                shutil.rmtree(p, ignore_errors=True); log(event='removed_old_exchange', dir=p)

    # ---------------------------------------------------------------- checkpoint for a joiner
    def stage_ckpt(s):
        ack = None
        try:
            ack = json.load(open(f'{s.root}/attach_ack_w{s.me}.json'))
        except Exception:
            return
        n = ack.get('nonce')
        if not n or n in s.staged or time.time() - ack.get('time', 0) > 3600:
            return
        src = f'{s.a.run}/{ack["ckpt"]}'
        if not os.path.exists(src):
            return
        t0 = time.time()
        out = s.run([sys.executable, os.path.join(os.path.dirname(HERE), 'stage17.py'), 'pack', '--src', src, '--stage', f'{s.store}/ckpt_{n}',
                     '--chunk-gb', '1.5', '--jobs', str(s.a.par)], 3600)
        s.staged.add(n); log(event='ckpt_staged', nonce=n, ckpt=ack['ckpt'], s=round(time.time() - t0), tail=out.strip().splitlines()[-1][:160] if out.strip() else '')

    # ---------------------------------------------------------------- main loop
    def status(s, ok, why=''):
        if ok and time.time() - s.t_status < 30:
            return
        s.t_status = time.time()
        with open(f'{s.root}/relay_status_w{s.me}.json.tmp', 'w') as f:
            json.dump(dict(ok=ok, time=time.time(), why=why, up=len(s.up_rounds), down=len(s.down_rounds)), f)
        os.replace(f'{s.root}/relay_status_w{s.me}.json.tmp', f'{s.root}/relay_status_w{s.me}.json')

    def nonce(s):
        try:
            return json.load(open(f'{s.root}/hb_w{s.me}.json')).get('nonce', '')
        except Exception:
            return ''

    def loop(s):
        log(event='relay18_start', root=s.root, store=s.store, me=s.me, par=s.a.par)
        s.sh(f'mkdir -p {s.store}', 120)
        while True:
            try:
                n = s.nonce()
                s.control(n)
                s.stage_ckpt()
                if n:
                    s.rounds(n); s.old_dirs(n)
                s.fail = 0; s.status(True)
                time.sleep(s.a.poll)
            except StoreDown as e:
                s.fail += 1; log(event='store_down', fails=s.fail, why=str(e)); s.status(False, str(e))
                time.sleep(60 if s.fail >= 3 else 5)            # after three in a row: stop hammering, probe once a minute
            except Exception as e:
                log(event='relay_error', err=f'{type(e).__name__}: {e}'[:300]); time.sleep(5)


def main():
    if len(sys.argv) == 4 and sys.argv[1] == '--copy':
        return copy_main(sys.argv[2], sys.argv[3])
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True); ap.add_argument('--store', required=True); ap.add_argument('--me', type=int, required=True)
    ap.add_argument('--run', default='/opt/keyframe-v12-20261106/runs7b/main'); ap.add_argument('--par', type=int, default=8)
    ap.add_argument('--poll', type=float, default=2.0); ap.add_argument('--op-timeout', type=float, default=300)
    Relay(ap.parse_args()).loop()


if __name__ == '__main__':
    main()
