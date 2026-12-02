"""autoopt inference engine v0: Epode MoE models on one Blackwell GPU (slice).

  spec (model + GPU + workloads/objective)
    -> reference: fp32 torch path (truth), shipped config (what users get today) + profile -> bottleneck categories
    -> candidates from REGISTRY, each one toggle on top of the current best (coordinate descent, 2 passes)
    -> gate: numerics vs fp32 (no worse than shipped bf16 beyond tolerance); lossy items report-only; crashes rejected
    -> accept only if objective (geo-mean speedup over workloads) improves > MIN_GAIN
    -> final A/B/B/A re-measure shipped vs best -> best_env.json + REPORT.md
Every trial is its own process under flock on the GPU lock.
"""
import argparse, json, math, os, subprocess, sys, time, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--spec', default=os.path.join(HERE, 'spec_default.json'))
ap.add_argument('--out', required=True)
ap.add_argument('--gpu', default='3')
ap.add_argument('--lock', default='/opt/autoopt/.gpu_lock')
ap.add_argument('--py', default=sys.executable)
ap.add_argument('--passes', type=int, default=2)
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
spec = json.load(open(A.spec))
MIN_GAIN = spec.get('min_gain', 0.01)
LOG = os.path.join(A.out, 'engine.log')

# registry: name -> (optimizer box, config delta, numerics class). 'exact' = same math, 'lossy' = report-only.
REGISTRY = [
    ('moe_grouped_off', 'kernel', {'env': {'EPODE_MOE_GROUPED': '0'}}, 'exact'),
    ('gqa_fold_off', 'kernel', {'env': {'EPODE_GQA_FOLD': '0'}}, 'exact'),
    ('dense_max_0', 'kernel', {'env': {'EPODE_MOE_DENSE_MAX': '0'}}, 'exact'),
    ('dense_max_64', 'kernel', {'env': {'EPODE_MOE_DENSE_MAX': '64'}}, 'exact'),
    ('dense_max_1024', 'kernel', {'env': {'EPODE_MOE_DENSE_MAX': '1024'}}, 'exact'),
    ('bmm_off', 'memory', {'env': {'EPODE_MOE_BMM_MAX': '0'}}, 'exact'),
    ('cuda_graph_decode', 'kernel', {'force': {'FAST_GEN': True}}, 'exact'),
    ('triton_prefill', 'kernel', {'force': {'FUSED_PREFILL': True}}, 'exact'),
    ('triton_moe_decode', 'kernel', {'force': {'MOE_FUSED': True}}, 'exact'),
    ('triton_decode_step', 'kernel', {'force': {'FUSED_STEP': True, 'FAST_GEN': True}}, 'exact'),
    ('fp8_weights', 'precision', {'env': {'EPODE_FP8': '1'}, 'force': {'FP8': True}}, 'lossy'),
]


def log(m):
    s = f'[{datetime.datetime.utcnow():%H:%M:%S}] {m}'
    print(s, flush=True)
    open(LOG, 'a').write(s + '\n')


def merge(a, b):
    return {k: {**a.get(k, {}), **b.get(k, {})} if isinstance(a.get(k, b.get(k)), dict) else b.get(k, a.get(k))
            for k in set(a) | set(b)}


n_trial = [0]


def trial(tag, cfg, profile=False):
    n_trial[0] += 1
    out = os.path.join(A.out, f'trial_{n_trial[0]:02d}_{tag}.json')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=A.gpu, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    cmd = ['flock', A.lock, A.py, os.path.join(HERE, 'trial.py'), '--model', A.model, '--cfg', json.dumps(cfg),
           '--spec', A.spec, '--out', out, '--workdir', A.out] + (['--profile'] if profile else [])
    t = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    open(out.replace('.json', '.log'), 'w').write(p.stdout + p.stderr)
    try:
        r = json.load(open(out))
    except Exception:
        r = dict(cfg=cfg, ok=False, error=f'rc={p.returncode} ' + (p.stderr or '')[-400:])
    r['secs'] = round(time.time() - t, 1)
    return r


def score(r, base):
    ks = [k for k in base['perf'] if k in r.get('perf', {})]
    w = spec.get('weights', {})
    tot = sum(w.get(k, 1) for k in ks)
    return math.exp(sum(w.get(k, 1) * math.log(r['perf'][k] / base['perf'][k]) for k in ks) / tot)


def gate(r, shipped):
    if not r.get('ok'):
        return False, r.get('error', 'failed')
    n, s = r.get('num'), shipped['num']
    if n is None:
        return False, 'no numerics'
    tol = spec['gate']
    if n['mean_abs'] > max(tol['mean_ratio'] * s['mean_abs'], s['mean_abs'] + tol['mean_floor']):
        return False, f"mean_abs {n['mean_abs']:.2e} vs shipped {s['mean_abs']:.2e}"
    if n['max_abs'] > max(tol['max_ratio'] * s['max_abs'], s['max_abs'] + tol['max_floor']):
        return False, f"max_abs {n['max_abs']:.2e} vs shipped {s['max_abs']:.2e}"
    if n['kl'] > max(tol['kl_ratio'] * s['kl'], s['kl'] + tol['kl_floor']):
        return False, f"kl {n['kl']:.2e} vs shipped {s['kl']:.2e}"
    if n['top1'] < s['top1'] - tol['top1_drop']:
        return False, f"top1 {n['top1']:.4f} vs shipped {s['top1']:.4f}"
    return True, 'pass'


log(f'model {A.model} gpu {A.gpu} spec {A.spec}')
rep = dict(model=A.model, spec=spec, trials=[])
ref = trial('ref_fp32', {'dtype': 'fp32', 'ref': True, 'env': {'EPODE_MOE_GROUPED': '0'}})
assert ref.get('ok'), ref
shipped = trial('shipped', {'save_tokens': True}, profile=True)
rep['compat'] = []
# hardware/software compatibility: if the shipped defaults crash here (e.g. torch._grouped_mm needs sm_90 in torch 2.8),
# the baseline becomes shipped + the first fallback that runs; the fallback is part of every later config
COMPAT = [{'env': {'EPODE_MOE_GROUPED': '0'}}]
base_cfg = {}
for fb in COMPAT:
    if shipped.get('ok'):
        break
    rep['compat'].append(dict(cfg=fb, error=shipped.get('error')))
    log(f"shipped failed: {shipped.get('error')} -> compat fallback {fb}")
    base_cfg = merge(base_cfg, fb)
    shipped = trial('shipped_compat', merge(base_cfg, {'save_tokens': True}), profile=True)
assert shipped.get('ok'), shipped
log(f"shipped perf {json.dumps({k: round(v) for k, v in shipped['perf'].items()})} num {shipped['num']} peak {shipped['peak_gib']:.1f} GiB")
log(f"profile {json.dumps(shipped.get('profile'))}")
rep.update(shipped=shipped, ref=ref)

def pair(tag, a, b):
    n_trial[0] += 1
    out = os.path.join(A.out, f'pair_{n_trial[0]:02d}_{tag}.json')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=A.gpu, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    cmd = ['flock', A.lock, A.py, os.path.join(HERE, 'pair.py'), '--model', A.model, '--cfgs', json.dumps([a, b]),
           '--spec', A.spec, '--out', out, '--workdir', A.out]
    t = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=2400)
    open(out.replace('.json', '.log'), 'w').write(p.stdout + p.stderr)
    try:
        r = json.load(open(out))
    except Exception:
        r = dict(ok=False, error=f'rc={p.returncode} ' + (p.stderr or '')[-400:])
    r['secs'] = round(time.time() - t, 1)
    if r.get('ok'):
        w = spec.get('weights', {})
        ks = list(r['ratio'])
        tot = sum(w.get(k, 1) for k in ks)
        geo = lambda f: math.exp(sum(w.get(k, 1) * math.log(f(k)) for k in ks) / tot)
        r['gain'] = geo(lambda k: r['ratio_med'][k])
        nr = len(r['ratio'][ks[0]])
        r['round_gain'] = [geo(lambda k: r['ratio'][k][j]) for j in range(nr)]
        r['num'] = r['per_cfg'][1]['num']
        r['greedy'] = dict(match=r['per_cfg'][1]['greedy_match'])
    return r


# candidates: paired in-process A/B against the current best; accept if the median gain > MIN_GAIN and most rounds agree
best_cfg, best_s = dict(base_cfg), 1.0
for ps in range(A.passes):
    improved = False
    for name, box, delta, cls in REGISTRY:
        if cls == 'lossy' and ps > 0:
            continue
        cand = merge(best_cfg, delta)
        if cand == best_cfg:
            continue
        r = pair(name, best_cfg, cand)
        ok, why = gate(r, shipped)
        g = r.get('gain')
        agree = sum(x > 1 for x in r.get('round_gain', [])) / max(len(r.get('round_gain', [])), 1)
        acc = ok and cls == 'exact' and g is not None and g > 1 + MIN_GAIN and agree >= spec.get('agree', 0.8)
        rep['trials'].append(dict(name=name, box=box, cls=cls, base=dict(best_cfg), cfg=cand, gate=why, gain=g,
                                  round_gain=r.get('round_gain'), ratio_med=r.get('ratio_med'), accepted=acc,
                                  perf=r.get('perf'), num=r.get('num'), greedy=r.get('greedy'), peak_gib=r.get('peak_gib'),
                                  secs=r['secs']))
        log(f"{name:20s} [{box}/{cls}] gate={why} gain={g and round(g, 3)} agree={agree:.2f} "
            f"{json.dumps({k: round(v, 2) for k, v in (r.get('ratio_med') or {}).items()})} {'ACCEPT' if acc else ''}")
        if acc:
            best_cfg, best_s, improved = cand, best_s * g, True
        json.dump(rep, open(os.path.join(A.out, 'engine_report.json'), 'w'), indent=1)
    if not improved:
        break

# final: paired baseline vs best with more rounds
spec['pair_rounds'] = spec.get('final_rounds', 9)
json.dump(spec, open(os.path.join(A.out, 'spec_final.json'), 'w'))
A.spec, spec_keep = os.path.join(A.out, 'spec_final.json'), A.spec
r = pair('final', base_cfg, best_cfg)
final = dict(base=r['perf'][0], best=r['perf'][1], speedup=r['ratio_med'], geo=r['gain'], round_gain=r['round_gain'],
             num=r.get('num'), chained_estimate=best_s) if r.get('ok') else dict(error=r.get('error'))
rep.update(base_cfg=base_cfg, best_cfg=best_cfg, final=final)
json.dump(rep, open(os.path.join(A.out, 'engine_report.json'), 'w'), indent=1)
json.dump(best_cfg, open(os.path.join(A.out, 'best_env.json'), 'w'), indent=1)
log(f"FINAL best_cfg {best_cfg} {json.dumps(final)[:600]}")
log('ENGINE_DONE')
