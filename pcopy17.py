#!/usr/bin/env python3
"""Parallel, resumable pull of a remote directory over SSH (pod N <- pod A across datacenters).

One TCP flow over ~180 ms RTT is window-limited, so the file list is split into --flows size-balanced lists, each
copied by its own rsync (its own SSH connection). rsync verifies every file with a whole-file checksum after transfer;
afterwards every file's size is compared with the source. Files already present with the source size are skipped,
so a rerun resumes. Symlinks are copied as symlinks.

usage: pcopy17.py --host root@IP --port P [--key K] --src /remote/dir --dst /local/dir [--flows 16] [--exclude PAT ...]
"""
import argparse, fnmatch, json, os, subprocess, sys, tempfile, threading, time


def log(**d):
    print(json.dumps(dict(time=time.strftime('%H:%M:%S'), **d)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', required=True); ap.add_argument('--port', type=int, default=22); ap.add_argument('--key', default='', help='identity file; empty = the SSH agent (e.g. a forwarded one)')
    ap.add_argument('--src', required=True); ap.add_argument('--dst', required=True); ap.add_argument('--flows', type=int, default=16)
    ap.add_argument('--remote-nice', action='store_true', help='run the sending rsync at nice 19 / idle IO (the source pod is training)')
    ap.add_argument('--bwlimit-mb', type=float, default=0, help='MB/s per flow (0 = unlimited). Limit it on a pod that trains: an unthrottled pull at 3 GB/s stalled that pod\'s /workspace mount (2026-11-10)')
    ap.add_argument('--exclude', nargs='*', default=[], help='fnmatch patterns on the path relative to --src (e.g. "runs*" "*/__pycache__/*")')
    a = ap.parse_args()
    ssh = ['ssh'] + (['-i', a.key] if a.key else []) + ['-p', str(a.port), '-o', 'BatchMode=yes', '-o', 'Compression=no', '-o', 'IPQoS=throughput',
           '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=8', '-o', 'StrictHostKeyChecking=accept-new']
    out = subprocess.run(ssh + [a.host, f"cd {a.src} && find . ! -type d -printf '%y %s %P\\n'"], capture_output=True, text=True, check=True).stdout
    files = []
    for line in out.splitlines():
        kind, size, rel = line.split(' ', 2)
        if any(fnmatch.fnmatch(rel, p) or fnmatch.fnmatch(rel.split('/')[0], p) for p in a.exclude):
            continue
        files.append((rel, int(size), kind))
    total = sum(z for _, z, k in files if k == 'f')
    todo = []
    for rel, z, k in files:
        p = os.path.join(a.dst, rel)
        if k == 'f' and os.path.isfile(p) and not os.path.islink(p) and os.path.getsize(p) == z:
            continue
        if k == 'l' and os.path.islink(p):
            continue
        todo.append((rel, z))
    need = sum(z for _, z in todo)
    log(event='plan', files=len(files), gb=round(total / 1e9, 1), todo_files=len(todo), todo_gb=round(need / 1e9, 1), flows=a.flows)
    os.makedirs(a.dst, exist_ok=True)
    lists = [[] for _ in range(a.flows)]; load = [0] * a.flows
    for rel, z in sorted(todo, key=lambda t: -t[1]):              # greedy: biggest file to the lightest list
        i = load.index(min(load)); lists[i].append(rel); load[i] += z
    tmp = tempfile.mkdtemp(prefix='pcopy17_')
    e = ' '.join(ssh)
    failed = []
    def run(i, names):
        if not names:
            return
        fl = f'{tmp}/list{i}'; open(fl, 'w').write('\n'.join(names) + '\n')
        for k in range(4):
            r = subprocess.run(['rsync', '-a', '-W', '--timeout=300'] + ([f'--bwlimit={int(a.bwlimit_mb * 1024)}'] if a.bwlimit_mb else []) + (['--rsync-path=nice -n 19 ionice -c3 rsync'] if a.remote_nice else []) + [f'--files-from={fl}', '-e', e, f'{a.host}:{a.src}/', f'{a.dst}/'],
                               capture_output=True, text=True)
            if r.returncode == 0:
                return
            log(event='rsync_retry', flow=i, code=r.returncode, err=r.stderr.strip()[-200:], attempt=k + 1); time.sleep(10 * (k + 1))
        failed.append(i)
    th = [threading.Thread(target=run, args=(i, l), daemon=True) for i, l in enumerate(lists)]
    t0 = time.time(); [t.start() for t in th]
    def have():
        return sum(os.path.getsize(os.path.join(a.dst, r)) for r, z, k in files if k == 'f' and os.path.isfile(os.path.join(a.dst, r)))
    base, last = have(), time.time()
    while any(t.is_alive() for t in th):
        time.sleep(60)
        h = have(); dt = time.time() - t0
        log(event='progress', gb=round(h / 1e9, 1), of_gb=round(total / 1e9, 1), mb_s=round((h - base) / 1e6 / dt), eta_min=round((total - h) / max(1, (h - base) / dt) / 60, 1))
    bad = []
    for rel, z, k in files:
        p = os.path.join(a.dst, rel)
        if (k == 'f' and (not os.path.isfile(p) or os.path.getsize(p) != z)) or (k == 'l' and not os.path.islink(p)):
            bad.append(rel)
    dt = time.time() - t0
    log(event='done', ok=not bad and not failed, missing_or_wrong=len(bad), examples=bad[:5], failed_flows=failed,
        gb=round(need / 1e9, 1), min=round(dt / 60, 1), mb_s=round(need / 1e6 / max(1, dt)))
    sys.exit(1 if bad or failed else 0)


if __name__ == '__main__':
    main()
