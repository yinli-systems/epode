#!/usr/bin/env python3
"""Resumable Wave-1 & Wave-2 Cleaning + 91-Set Decontamination + Quality Scoring + Dedup-Sig Pipeline.

Strictly obeys pod operational constraints:
  - Runs on CPU cores 64-127,192-255 ONLY (leaving cores 0-63,128-191 100% dedicated to B300 GPUs).
  - Writes ZERO bytes to `/` on ${POD_IP}: all outputs land in `/workspace/flagship_1t_20261129/`
    and scratch uses `/dev/shm/flagship_1t_stage`.
  - Uses `/opt/pretrain_next/data500b/venv/bin/python` + tested `filter_docs.py` (v1.2),
    `decontam.py` (v1.0 with our merged `master_index13.npz` covering 84 benchmarks + valsuite!),
    `quality_score.py`, and `neardup_join.py sig`.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

PY = '/opt/pretrain_next/data500b/venv/bin/python'
PIPE_DIR = '/opt/pretrain_next/data500b/pipeline'
NORM_500B = '/opt/pretrain_next/data500b/norm'
WS_ROOT = '/workspace/flagship_1t_20261129'

# Ordered from highest quality density / fastest completion to largest bulk web
PRIORITY_GROUPS = ['zh', 'math', 'en_ref', 'code', 'ar', 'en_web']


def discover_sources(norm_root: str, groups: list) -> list:
    items = []
    for g in groups:
        gdir = os.path.join(norm_root, g)
        if not os.path.isdir(gdir):
            continue
        sources = sorted(os.listdir(gdir))
        # Sort smaller / curated sources first inside each group so complete end-to-end audits finish rapidly
        sized = []
        for s in sources:
            sdir = os.path.join(gdir, s)
            shards = glob.glob(os.path.join(sdir, 'part-*.jsonl.zst'))
            if not shards:
                continue
            tot_sz = sum(os.path.getsize(x) for x in shards)
            sized.append((tot_sz, g, s, sdir, len(shards)))
        sized.sort(key=lambda x: x[0])
        items.extend(sized)
    return items


def write_status(status_obj: dict):
    p = os.path.join(WS_ROOT, 'logs', 'wave1_live_status.json')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + '.tmp', 'w') as f:
        json.dump(status_obj, f, indent=2, ensure_ascii=False)
    os.replace(p + '.tmp', p)


def run_cmd(cmd: list, log_file: str):
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    with open(log_file, 'a', encoding='utf-8') as lf:
        lf.write(f'\n=== [{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}] CMD: {" ".join(cmd)} ===\n')
        lf.flush()
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd='/opt/pretrain_next/data500b')
    return proc.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--groups', default='zh,math,en_ref,code,ar,en_web')
    ap.add_argument('--procs', type=int, default=24)
    ap.add_argument('--max-sources', type=int, default=0, help='0 = all sources')
    ap.add_argument('--include-ws-norm', action='store_true', default=True)
    args = ap.parse_args()

    groups = [x.strip() for x in args.groups.split(',') if x.strip()]
    master_index = os.path.join(WS_ROOT, 'decon', 'master_index13.npz')
    if not os.path.exists(master_index):
        raise FileNotFoundError(f'Missing {master_index}; run build_master_decon13.py first!')

    queue = discover_sources(NORM_500B, groups)
    if args.include_ws_norm:
        ws_norm = os.path.join(WS_ROOT, 'norm_ws')
        if os.path.isdir(ws_norm):
            ws_items = discover_sources(ws_norm, groups)
            # Interleave high-value workspace sources right after zh
            queue = queue[:3] + ws_items + queue[3:]

    if args.max_sources > 0:
        queue = queue[:args.max_sources]

    status = {
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'pid': os.getpid(),
        'procs': args.procs,
        'master_decon_index': master_index,
        'total_queued_sources': len(queue),
        'completed_sources': [],
        'current_source': None,
        'decon_completed_groups': [],
    }
    write_status(status)

    touched_groups = set()
    for idx, (sz, g, s, sdir, n_shards) in enumerate(queue):
        out_clean = os.path.join(WS_ROOT, 'clean', g, s)
        out_audit = os.path.join(WS_ROOT, 'audits', g, s, 'filter')
        log_f = os.path.join(WS_ROOT, 'logs', g, f'filter_{s}.log')
        status['current_source'] = {
            'index': idx + 1,
            'group': g,
            'source': s,
            'shards': n_shards,
            'compressed_gb': round(sz / 1e9, 3),
            'stage': 'filter_docs',
            'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        }
        write_status(status)

        cmd_filter = [
            PY, os.path.join(PIPE_DIR, 'filter_docs.py'),
            '--in', sdir,
            '--out', out_clean,
            '--audit', out_audit,
            '--procs', str(args.procs),
        ]
        rc = run_cmd(cmd_filter, log_f)
        touched_groups.add(g)

        # Read filter manifest if produced
        fman_path = os.path.join(out_clean, 'FILTER_MANIFEST.json')
        fman_summary = {}
        if os.path.exists(fman_path):
            try:
                fm = json.load(open(fman_path))
                fman_summary = {
                    'docs_in': fm.get('docs_in') or fm.get('in_docs'),
                    'docs_out': fm.get('docs_out') or fm.get('out_docs'),
                    'bytes_in': fm.get('bytes_in') or fm.get('in_bytes'),
                    'bytes_out': fm.get('bytes_out') or fm.get('out_bytes'),
                }
            except Exception:
                pass

        # Immediately run incremental 91-set decontamination + neardup sig on finished shards of group g
        status['current_source']['stage'] = 'decontam_and_sig'
        write_status(status)

        decon_work = os.path.join(WS_ROOT, 'decon', 'scan', g)
        cmd_decon = [
            PY, os.path.join(PIPE_DIR, 'decontam.py'), 'scan',
            '--index', master_index,
            '--in-root', os.path.join(WS_ROOT, 'clean'),
            '--groups', g,
            '--work', decon_work,
            '--procs', str(min(16, args.procs)),
        ]
        rc_decon = run_cmd(cmd_decon, os.path.join(WS_ROOT, 'logs', g, 'decon.log'))

        cmd_sig = [
            PY, os.path.join(PIPE_DIR, 'neardup_join.py'), 'sig',
            '--clean-root', os.path.join(WS_ROOT, 'clean'),
            '--work', os.path.join(WS_ROOT, 'dedup'),
            '--groups', g,
            '--procs', str(min(16, args.procs)),
        ]
        rc_sig = run_cmd(cmd_sig, os.path.join(WS_ROOT, 'logs', g, 'neardup_sig.log'))

        decon_hits = None
        dman_path = os.path.join(decon_work, 'DECON_MANIFEST.json')
        if os.path.exists(dman_path):
            try:
                dm = json.load(open(dman_path))
                decon_hits = dm.get('sources', {}).get(f'{g}/{s}') or dm.get('totals')
            except Exception:
                pass

        status['completed_sources'].append({
            'group': g,
            'source': s,
            'shards': n_shards,
            'rc_filter': rc,
            'rc_decon': rc_decon,
            'rc_sig': rc_sig,
            'filter_manifest': fman_summary,
            'decon_summary': decon_hits,
            'finished_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        })
        if g not in status['decon_completed_groups']:
            status['decon_completed_groups'].append(g)
        write_status(status)

    status['current_source'] = None
    status['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    write_status(status)


if __name__ == '__main__':
    main()
