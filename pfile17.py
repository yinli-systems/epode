#!/usr/bin/env python3
"""Pull ONE big remote file (a 42 GB checkpoint, an outer state) over --flows parallel SSH connections, then verify it.

Each flow streams one byte range (`dd` on the remote side) into its offset of a local .part file; the remote sha256 is
computed at the same time; the local file is hashed after the transfer and renamed into place only if the two match.

usage: pfile17.py --host root@IP --port P --key K --src /remote/file --dst /local/file [--flows 16]
"""
import argparse, hashlib, json, os, subprocess, sys, threading, time


def log(**d):
    print(json.dumps(dict(time=time.strftime('%H:%M:%S'), **d)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', required=True); ap.add_argument('--port', type=int, default=22); ap.add_argument('--key', required=True)
    ap.add_argument('--src', required=True); ap.add_argument('--dst', required=True); ap.add_argument('--flows', type=int, default=16)
    a = ap.parse_args()
    ssh = ['ssh', '-i', a.key, '-p', str(a.port), '-o', 'BatchMode=yes', '-o', 'Compression=no', '-o', 'IPQoS=throughput',
           '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=8', '-o', 'StrictHostKeyChecking=accept-new']
    size = int(subprocess.run(ssh + [a.host, f'stat -c %s {a.src}'], capture_output=True, text=True, check=True).stdout)
    rsha = {}
    def remote_sha():
        r = subprocess.run(ssh + [a.host, f'sha256sum {a.src}'], capture_output=True, text=True)
        rsha['v'] = r.stdout.split()[0] if r.returncode == 0 else None
    ts = threading.Thread(target=remote_sha, daemon=True); ts.start()
    part = a.dst + '.part'; os.makedirs(os.path.dirname(os.path.abspath(a.dst)), exist_ok=True)
    with open(part, 'wb') as f:
        f.truncate(size)
    step = -(-size // a.flows); err = []
    def flow(i):
        off, n = i * step, max(0, min(step, size - i * step))
        if not n:
            return
        for k in range(4):
            cmd = ssh + [a.host, f'dd if={a.src} bs=16M skip={off} count={n} iflag=skip_bytes,count_bytes status=none']
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE); got = 0
            with open(part, 'r+b') as f:
                f.seek(off)
                while True:
                    b = p.stdout.read(8 << 20)
                    if not b:
                        break
                    f.write(b); got += len(b)
            if p.wait() == 0 and got == n:
                return
            log(event='range_retry', flow=i, got=got, want=n, attempt=k + 1); time.sleep(5 * (k + 1))
        err.append(i)
    t0 = time.time()
    th = [threading.Thread(target=flow, args=(i,), daemon=True) for i in range(a.flows)]
    [t.start() for t in th]; [t.join() for t in th]
    dt = time.time() - t0
    log(event='transferred', gb=round(size / 1e9, 2), s=round(dt), mb_s=round(size / 1e6 / dt), failed_flows=err)
    if err:
        sys.exit(1)
    h = hashlib.sha256()
    with open(part, 'rb') as f:
        while b := f.read(64 << 20):
            h.update(b)
    ts.join()
    ok = rsha.get('v') == h.hexdigest()
    log(event='verified' if ok else 'SHA_MISMATCH', local=h.hexdigest()[:16], remote=(rsha.get('v') or 'none')[:16])
    if not ok:
        sys.exit(1)
    os.replace(part, a.dst)


if __name__ == '__main__':
    main()
