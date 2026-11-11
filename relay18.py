#!/usr/bin/env python3
"""Relay for sync v6 (outer_sync18): carries one pod's exchange files to a shared store and the peer's files back.

The trainer only ever touches the LOCAL root (--root). Store layout, v2 (2026-11-10):

  st/w<me>_<k>.json    this worker's whole control state, ONE NEW OBJECT every --bucket seconds (k = time // bucket):
                       its heartbeat, attach request, attach answer, round signatures and the list of rounds whose
                       files are completely in the store. The peer reads bucket k-1 (which already exists) and
                       writes the local hb_w<peer>.json, attach_req_w<peer>.json, attach_ack_w<peer>.json from it.
  a<nonce>/r<round>_w<me>.p00..p31.bin, then the manifest r<round>_w<me>.ok (sizes + md5, written last). The peer
                       fetches a round only after the status object announced it: manifest, then each part to a
                       temp name, checked (size + md5), renamed locally; the local .ok is written last.
  ckpt_<nonce>/        checkpoint for a joiner, packed with stage17.py when this pod's trainer answered an attach

Rules, each one learned from a hang of the geesefs mount on 2026-11-10:
  never overwrite or rename an object   pod M's mount hung on every read of sig_w0.json after pod N had replaced it,
                                        and on listing its directory; N read the same object without trouble
  never list a store directory          so rounds are announced in the status object, old objects are removed by name
  never read an object before it exists (no polling for names that may appear later)
  every store operation is its own short-lived process with a timeout, at most --par at a time, 8 MB chunks
                                        (32 concurrent 216 MB reads issued by a trainer hung the mount twice)
  one object that does not answer never blocks the others: status, checkpoint staging and rounds fail separately
If the store stops answering, only helper processes hang; the relay says so in <root>/relay_status_w<me>.json and
keeps trying. The trainers then detach and keep training alone.

usage: relay18.py --root /opt/outer18 --store /workspace/keyframe_v12_20261106/outer18 --me 0 --run /opt/.../runs7b/main
       relay18.py --copy SRC DST        (helper: chunked copy, prints "<bytes> <md5>")
"""
import argparse, glob, hashlib, json, os, re, shutil, subprocess, sys, threading, time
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
        s.got = {}; s.up_rounds = set(); s.down_rounds = set(); s.staged = set(); s.tidied = set(); s.made = set()
        s.sent_bucket = s.seen_bucket = -1; s.peer_up = {}; s.fail = 0; s.t_status = 0
        os.makedirs(s.root, exist_ok=True)
        s.state = f'{s.root}/.relay_state_w{s.me}.json'           # rounds already in the store: a restarted relay must not write them again
        try:
            s.up_rounds = {(n, int(r)) for n, r in json.load(open(s.state))['up']}
        except Exception:
            pass

    def save_state(s):
        with open(s.state + '.tmp', 'w') as f:
            json.dump(dict(up=sorted(s.up_rounds)[-40:]), f)
        os.replace(s.state + '.tmp', s.state)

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

    def read_store(s, rel, timeout=30):
        try:
            return s.sh(f'cat {s.store}/{rel} 2>/dev/null || true', timeout)
        except IOError:
            return ''

    def mkdir(s, rel):
        if rel not in s.made:
            s.sh(f'mkdir -p {s.store}/{rel}', 60); s.made.add(rel)

    # ---------------------------------------------------------------- control state: one new object per bucket
    def publish(s):
        k = int(time.time() // s.a.bucket)
        if k == s.sent_bucket:
            return
        hb = get_json(f'{s.root}/hb_w{s.me}.json'); nonce = (hb or {}).get('nonce', '')
        st = dict(bucket=k, time=time.time(), hb=hb, attach_req=get_json(f'{s.root}/attach_req_w{s.me}.json'),
                  attach_ack=get_json(f'{s.root}/attach_ack_w{s.me}.json'), sig=get_json(f'{s.root}/a{nonce}/sig_w{s.me}.json') if nonce else None,
                  nonce=nonce, up=sorted(r for n, r in s.up_rounds if n == nonce)[-6:])
        tmp = f'{s.root}/.st_w{s.me}.json'
        with open(tmp, 'w') as f:
            json.dump(st, f)
        s.sent_bucket = k                                      # one attempt per bucket: a retry could overwrite an object the peer is reading
        s.mkdir('st')
        s.sh(f'cp {tmp} {s.store}/st/w{s.me}_{k}.json && rm -f {s.store}/st/w{s.me}_{k - max(30, int(900 // s.a.bucket))}.json', 30)

    def fetch(s):
        """The newest status object of the peer that already exists (bucket k-1 or older) -> the peer's local control files."""
        k = int(time.time() // s.a.bucket)
        for kk in (k - 1, k - 2, k - 3):
            if kk <= s.seen_bucket:
                return
            try:
                txt = s.read_store(f'st/w{s.peer}_{kk}.json', 12)
                st = json.loads(txt) if txt else None
            except StoreDown as e:
                log(event='store_down', what=f'status w{s.peer}_{kk}', why=str(e)); continue      # this object does not answer: try an older one
            except ValueError:
                st = None
            if not st:
                continue
            s.seen_bucket = kk
            for key, name in (('hb', f'hb_w{s.peer}.json'), ('attach_req', f'attach_req_w{s.peer}.json'), ('attach_ack', f'attach_ack_w{s.peer}.json'),
                              ('sig', f"a{st.get('nonce')}/sig_w{s.peer}.json" if st.get('nonce') else None)):
                v = st.get(key)
                if name and v is not None and s.got.get(name) != v:
                    os.makedirs(os.path.dirname(f'{s.root}/{name}'), exist_ok=True)
                    with open(f'{s.root}/{name}.tmp', 'w') as f:
                        json.dump(v, f)
                    os.replace(f'{s.root}/{name}.tmp', f'{s.root}/{name}'); s.got[name] = v
            if st.get('nonce'):
                s.peer_up[st['nonce']] = [int(r) for r in st.get('up', [])]
            return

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
        s.mkdir(f'a{nonce}')
        mine = sorted(int(m.group(1)) for n in os.listdir(d) if (m := ROUND.match(n)) and m.group(3) == 'ok' and int(m.group(2)) == s.me)
        for r in mine:
            if (nonce, r) not in s.up_rounds:
                s.push_round(nonce, r); s.up_rounds.add((nonce, r)); s.save_state()
        theirs = sorted(s.peer_up.get(nonce, []))                # announced by the peer's status object: these manifests exist
        for r in theirs:
            if (nonce, r) in s.down_rounds or os.path.exists(f'{d}/r{r:06d}_w{s.peer}.ok') or (mine and r < mine[-1] - 2):
                s.down_rounds.add((nonce, r)); continue          # already here, or a round the trainer is long past (after a relay restart)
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
            # only the rounds that just fell below the cut: older ones were removed by this relay (or the one before it)
            # on earlier passes, and every rm by name costs ~0.5 s per object on the mount, so re-removing 25 rounds after
            # a relay restart blocked publish/fetch for many minutes (2026-11-11 06:57, heartbeats went stale)
            for r in sorted(r for n, r in s.up_rounds if n == nonce and cut - 2 <= r < cut and (n, r) not in s.tidied):
                names = [f'r{r:06d}_w{s.me}.p{k:02d}.bin' for k in range(64)] + [f'r{r:06d}_w{s.me}.ok']     # by name: no listing
                s.sh('cd %s && rm -f %s' % (sd, ' '.join(names)), 120); s.tidied.add((nonce, r))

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

    def stage_ckpt_bg(s):
        """Packing 42 GB takes minutes: do it beside the loop, so status objects (the heartbeat) keep going out."""
        th = getattr(s, 'ckpt_thread', None)
        if th is not None and th.is_alive():
            return
        def work():
            try:
                s.stage_ckpt()
            except Exception as e:
                log(event='relay_error', what='ckpt', err=f'{type(e).__name__}: {e}'[:300])
        s.ckpt_thread = threading.Thread(target=work, daemon=True); s.ckpt_thread.start()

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
        log(event='relay18_start', root=s.root, store=s.store, me=s.me, par=s.a.par, bucket=s.a.bucket, known_up=len(s.up_rounds))
        while True:
            bad = ''
            n = s.nonce()
            for name, fn in (('publish', s.publish), ('fetch', s.fetch), ('ckpt', s.stage_ckpt_bg), ('rounds', lambda: n and (s.rounds(n), s.old_dirs(n)))):
                try:
                    fn()                                        # each part on its own: one object that hangs must not stop the others
                except StoreDown as e:
                    bad = f'{name}: {e}'; log(event='store_down', what=name, why=str(e))
                except Exception as e:
                    bad = f'{name}: {type(e).__name__}: {e}'[:300]; log(event='relay_error', what=name, err=bad)
            s.fail = s.fail + 1 if bad else 0
            s.status(not bad, bad)
            time.sleep(min(20, s.a.poll * (1 + 2 * s.fail)))    # back off while the store misbehaves, never longer than 20 s


def get_json(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def main():
    if len(sys.argv) == 4 and sys.argv[1] == '--copy':
        return copy_main(sys.argv[2], sys.argv[3])
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True); ap.add_argument('--store', required=True); ap.add_argument('--me', type=int, required=True)
    ap.add_argument('--run', default='/opt/keyframe-v12-20261106/runs7b/main'); ap.add_argument('--par', type=int, default=8)
    ap.add_argument('--poll', type=float, default=2.0); ap.add_argument('--op-timeout', type=float, default=300)
    ap.add_argument('--bucket', type=float, default=20, help='seconds per status object')
    Relay(ap.parse_args()).loop()


if __name__ == '__main__':
    main()
