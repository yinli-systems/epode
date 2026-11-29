#!/usr/bin/env python3
"""deepopt: run(s) vs reference run, same cfg/data/seed/batch (CPU only, reads log.jsonl + power csv).

Numerics gate (rule): steps 1..30: identical data_sha256 and tokens, |loss_full diff| <= 1e-3, gnorm_full rel diff <= 2%,
no skipped step. Also reported (not gated): the same statistics over all common steps.
Speed: trainer tok_s windows (10-step windows); stable = the 9 windows logged at steps 40..120 (as the 170,001 baseline), median / min / max.
Power / SM clock: median of the nvidia-smi samples (both GPUs) inside the stable window's wall time.
usage: compare_deep.py REF_RUN_DIR RUN_DIR [RUN_DIR ...]   (run dir = deepopt/runs/NAME or epic15a19 runs/NAME)
"""
import datetime, json, os, statistics, sys


def ld(run):
    aud, tr, ev = {}, {}, []
    for l in open(os.path.join(run, 'log.jsonl')):
        if not l.startswith('{'):
            continue
        try:
            e = json.loads(l)
        except Exception:
            continue
        if e.get('event') == 'step_audit':
            aud[e['step']] = e
        elif 'loss' in e and 'step' in e and e.get('event') is None:
            tr[e['step']] = e
        else:
            ev.append(e)
    return aud, tr, ev


def power(run, t0, t1):
    name = os.path.basename(run.rstrip('/'))
    for d in (os.path.join(os.path.dirname(os.path.dirname(run.rstrip('/'))), 'logs'),):
        p = os.path.join(d, name + '.power.csv')
        if os.path.exists(p):
            pw, clk = [], []
            for l in open(p):
                f = [x.strip() for x in l.split(',')]
                try:
                    ts = datetime.datetime.strptime(f[0], '%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=datetime.timezone.utc).timestamp()
                except Exception:
                    continue
                if t0 <= ts <= t1:
                    pw.append(float(f[2].split()[0])); clk.append(next(float(x.split()[0]) for x in f[3:] if x.endswith('MHz')))
            if pw:
                return dict(samples=len(pw), power_w_median=statistics.median(pw), sm_mhz_median=statistics.median(clk))
    return None


def stats(rows):
    return dict(steps=len(rows), all_same_data=all(r['same'] for r in rows) if rows else None,
                max_loss_abs=max((r['dl'] for r in rows), default=None), max_gnorm_rel=max((r['dg'] for r in rows), default=None))


def main():
    ref = sys.argv[1]; ra, rt, _ = ld(ref); out = {}
    for run in sys.argv[2:]:
        a, t, ev = ld(run)
        common = sorted(set(a) & set(ra))
        rows = [dict(step=s, same=a[s]['data_sha256'] == ra[s]['data_sha256'] and a[s]['tokens'] == ra[s]['tokens'],
                     dl=abs(a[s]['loss_full'] - ra[s]['loss_full']),
                     dg=abs(a[s]['gnorm_full'] - ra[s]['gnorm_full']) / max(ra[s]['gnorm_full'], 1e-12)) for s in common]
        g30 = stats([r for r in rows if r['step'] <= 30]); gall = stats(rows)
        skipped = sum(1 for s in a.values() if s.get('skipped'))
        win = {s: t[s]['tok_s'] for s in sorted(t)}
        stable = [v for s, v in win.items() if 40 <= s <= 120]
        o = dict(gate_1_30=g30, all_common_steps=gall, skipped_steps=skipped,
                 tok_s_windows=win,
                 stable_40_120=dict(n=len(stable), median=statistics.median(stable) if stable else None,
                                    min=min(stable) if stable else None, max=max(stable) if stable else None,
                                    mean=round(statistics.mean(stable)) if stable else None),
                 peak_gib=max((v.get('peak_gib', 0) for v in t.values()), default=None),
                 alloc_retries=max((v.get('alloc_retries', 0) for v in t.values()), default=None),
                 last_loss=t[max(t)]['loss'] if t else None)
        done = [e for e in ev if e.get('event') == 'done']
        if done:
            o['wall_tok_s'] = round(done[-1]['wall_tok_s'])
        if 40 in t and 120 in t:
            o['power_stable'] = power(run, t[40]['time'], t[120]['time'])
        o['numerics_passed'] = bool(g30['steps'] >= 30 and g30['all_same_data'] and g30['max_loss_abs'] <= 1e-3
                                    and g30['max_gnorm_rel'] <= 0.02 and skipped == 0)
        out[run] = o
    print(json.dumps(dict(reference=ref, runs=out), indent=1))


if __name__ == '__main__':
    main()
