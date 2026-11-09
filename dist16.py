#!/usr/bin/env python3
"""Back up the v16 reels to /workspace and give each DiLoCo worker its half.

  backup   copy every finished .u16 under /opt/data16/reels/<dom>/ to /workspace/keyframe_data3b/reels16/<dom>/ (skip files
           already there with the same size), then re-check every size; prints BACKUP_OK <pod> when all match
  balance  (after both pods have backed up) for each domain in the backup: a domain with one file is kept whole on both
           pods (shared, like fc_mmlu); a domain built on both pods (dclm16, cs16_web: disjoint shards) is left as it is;
           any other domain is split by sorted file index, even -> worker 0 (pod B), odd -> worker 1 (pod A). Missing
           assigned files are copied from the backup; a local file not assigned to this pod is deleted only when the
           backup holds the same file at the same size. Prints BALANCE_OK <pod> and the per-domain token counts.
usage: dist16.py backup|balance --pod A|B
"""
import argparse, json, os, shutil, sys

LOCAL, BK = '/opt/data16/reels', '/workspace/keyframe_data3b/reels16'
BOTH_BUILT = {'dclm16', 'cs16_web'}
WORKER = {'B': 0, 'A': 1}


def u16s(d):
    return sorted(f for f in os.listdir(d) if f.endswith('.u16')) if os.path.isdir(d) else []


def backup(pod):
    bad, n = [], 0
    for dom in sorted(x for x in os.listdir(LOCAL) if not x.startswith('_') and os.path.isdir(f'{LOCAL}/{x}')):
        os.makedirs(f'{BK}/{dom}', exist_ok=True)
        for f in u16s(f'{LOCAL}/{dom}'):
            src, dst = f'{LOCAL}/{dom}/{f}', f'{BK}/{dom}/{f}'
            if not (os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src)):
                shutil.copyfile(src, dst + '.part'); os.replace(dst + '.part', dst); n += 1
        for x in os.listdir(f'{LOCAL}/{dom}'):
            if x.endswith(('.json', '.txt')):
                shutil.copyfile(f'{LOCAL}/{dom}/{x}', f'{BK}/{dom}/{pod}_{x}')
        for f in u16s(f'{LOCAL}/{dom}'):
            if os.path.getsize(f'{BK}/{dom}/{f}') != os.path.getsize(f'{LOCAL}/{dom}/{f}'):
                bad.append(f'{dom}/{f}')
    open(f'{BK}/_backup_{pod}.json', 'w').write(json.dumps(dict(copied=n, bad=bad)))
    print('COPIED', n, 'BAD', len(bad), bad[:5])
    print(('BACKUP_OK ' if not bad else 'BACKUP_PROBLEM ') + pod, flush=True)


def balance(pod):
    for p in ('A', 'B'):
        r = json.load(open(f'{BK}/_backup_{p}.json')) if os.path.exists(f'{BK}/_backup_{p}.json') else None
        if not r or r['bad']:
            sys.exit(f'backup of pod {p} not verified; not balancing')
    w, inv = WORKER[pod], {}
    for dom in sorted(x for x in os.listdir(BK) if not x.startswith('_') and os.path.isdir(f'{BK}/{x}')):
        files = u16s(f'{BK}/{dom}')
        if dom in BOTH_BUILT:
            mine = u16s(f'{LOCAL}/{dom}')
        elif len(files) == 1:
            mine = files
        else:
            mine = [f for i, f in enumerate(files) if i % 2 == w]
        os.makedirs(f'{LOCAL}/{dom}', exist_ok=True)
        for f in mine:
            dst, src = f'{LOCAL}/{dom}/{f}', f'{BK}/{dom}/{f}'
            if not (os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src)):
                shutil.copyfile(src, dst + '.part'); os.replace(dst + '.part', dst)
        keep = set(mine)
        for f in u16s(f'{LOCAL}/{dom}'):
            if f not in keep:
                b = f'{BK}/{dom}/{f}'
                if os.path.exists(b) and os.path.getsize(b) == os.path.getsize(f'{LOCAL}/{dom}/{f}'):
                    os.remove(f'{LOCAL}/{dom}/{f}')
                else:
                    print('KEPT_UNBACKED', dom, f)
        inv[dom] = dict(files=len(u16s(f'{LOCAL}/{dom}')), tokens=sum(os.path.getsize(f'{LOCAL}/{dom}/{f}') for f in u16s(f'{LOCAL}/{dom}')) // 2,
                        shared=len(files) == 1 and dom not in BOTH_BUILT)
    json.dump(inv, open(f'{LOCAL}/_balance_{pod}.json', 'w'), indent=1)
    print('INVENTORY', json.dumps(inv)); print('BALANCE_OK', pod, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['backup', 'balance']); ap.add_argument('--pod', required=True)
    a = ap.parse_args()
    backup(a.pod) if a.cmd == 'backup' else balance(a.pod)
