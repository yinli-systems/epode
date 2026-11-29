"""CPU-only validation of the generic owner stack for one config (no CUDA kernel, no GPU).

Invoked by run_owner_generic.sh with CPU_CAPTURE=1 in place of torchrun, so it sees the exact env and CLI
the real launch would get:  cpu_capture_launch.py --standalone --nproc_per_node=2 <trainer> <trainer args>
Steps:
  1. trainer argparse prefix (AST) on the actual CLI -> shim OIC.validate_launch + negative controls
  2. import the trainer module (= its real top-level import chain + OIC source/module checks)
  3. main()'s env-conditional imports/installs that run before model build (CPU-safe ones)
  4. build Model12 for --cfg on the meta device; check expert tensor shapes
  5. OwnerCacheShadow(world=2) on meta with a contract runtime; registry entries/cache bytes
  6. generic install_cached_moe / _cached_moe_forward / CachedExperts.forward shape gates (+ negatives),
     original v4 backend as control (rejects new shapes, accepts base)
  7. quack_owner_runtime view: new-shape GEMMs fall back, base shapes select the measured tilemap;
     exact_transpose_runtime fused-transpose fallback for new shapes
Writes JSON report to $EPIC_GENERIC_CPU_REPORT.
"""
from pathlib import Path
import argparse, ast, importlib.util, json, os, sys, types, traceback

ROOT = Path(__file__).resolve().parent
rows = []


def check(name, ok, **info):
    rows.append(dict(test=name, passed=bool(ok), **info))
    if not ok:
        raise RuntimeError('FAILED ' + name + ' ' + json.dumps(info, default=str))


def expect_raise(name, fn, needle):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        check(name, needle in str(e), reason=str(e)[:200])
        return
    check(name, False, reason='no exception')


class Sentinel(Exception):
    pass


class SentinelM:
    TILE = property(lambda self: (_ for _ in ()).throw(Sentinel('past_shape_gate')))
    def __getattr__(self, name):
        raise Sentinel('past_shape_gate:' + name)


class ContractRuntime:
    """CPU contract runtime (no numerics). contract_only flipped only to reach the shape gates."""
    contract_only = True
    M = SentinelM()
    def load(self):
        pass
    def quantize_into(self, master, bundle):
        raise RuntimeError('contract_runtime_no_quantizer')
    def accumulate(self, *a):
        raise RuntimeError('contract_runtime_no_accumulator')


def main():
    assert not sys.flags.optimize
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CUDA_VISIBLE_DEVICES must be empty')
    args = sys.argv[1:]
    trainer = ROOT / 'train_owner_generic.py'
    pos = args.index(str(trainer))
    check('torchrun_prefix', args[:pos] == ['--standalone', '--nproc_per_node=2'])
    os.environ.update(WORLD_SIZE='2', RANK='0', LOCAL_RANK='0')
    # 1. actual argparse prefix of main()
    tree = ast.parse(trainer.read_text())
    func = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'main')
    prefix = []
    for node in func.body:
        prefix.append(node)
        if (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'a' for t in node.targets)
                and isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == 'ap.parse_args'):
            break
    ns = dict(argparse=argparse, os=os, sys=sys)
    sys.argv = args[pos:]
    exec(compile(ast.fix_missing_locations(ast.Module(body=prefix, type_ignores=[])), str(trainer), 'exec'), ns)
    a = ns['a']
    import owner_integration_contract as OIC
    check('shim_OIC_origin', Path(OIC.__file__).resolve() == ROOT / 'owner_integration_contract.py' and OIC.GENERIC)
    OIC.validate_launch(a)
    check('validate_launch_actual_env', True, cfg=a.cfg, micro=a.micro, accum=a.accum, stop=a.stop_step,
          no_save=a.no_save, resume=a.resume, lr=a.lr, emb_lr=a.emb_lr, rb_lr=a.router_bias_lr,
          warmup=a.warmup, seed=a.seed, share_gpu=a.share_gpu)
    env = dict(os.environ)
    for label, mut, needle in (
            ('gmm_map_set', dict(KF_FP8_GMM_TUNING_MAP='/x.json'), 'old_shape_tuning_map_must_be_disabled'),
            ('pack_map_set', dict(KF_FP8_PACK_TUNING_MAP='/x.json'), 'old_shape_tuning_map_must_be_disabled'),
            ('qk_tiles_set', dict(KF_QK_TILES='1'), 'unsupported_environment:KF_QK_TILES'),
            ('ce_chunk_changed', dict(KF_CE_CHUNK='16384'), 'environment_mismatch:KF_CE_CHUNK'),
            ('fa_clc_missing', dict(FA_CLC=''), 'environment_mismatch:FA_CLC'),
            ('te_spec_present', dict(KF_TE_SPEC=''), 'TE_spec_must_be_absent'),
            ('world1', dict(WORLD_SIZE='1'), 'requires_two_ranks')):
        bad = dict(env); bad.update(mut)
        expect_raise('validate_launch_negative_' + label, lambda: OIC.validate_launch(a, environ=bad), needle)
    env_view = {k: env.get(k) for k in sorted(OIC.manifest()['required_environment'])
                + ['KF_MICRO_SCHEDULE', 'KF_FP8_BWD_RECOMPUTE', 'KF_ROUTE_TUNE', 'KF_SWIGLU_TUNE', 'KF_GUARD',
                   'KF_PERF17', 'KF_QK_FUSED', 'KF_FUSED_SWIGLU', 'TORCHINDUCTOR_CACHE_DIR',
                   'EPIC_QUACK_TILEMAP_OWNER_COUNTER_DIR']}
    # 2. real trainer import chain
    import torch
    spec = importlib.util.spec_from_file_location('train_owner_generic', trainer)
    T = importlib.util.module_from_spec(spec); sys.modules['train_owner_generic'] = T
    spec.loader.exec_module(T)
    check('trainer_import_chain', True)
    OCB = T.OCB; ETR = T.ETR; QOR = T.QOR; K = T.K; KF = T.KF
    OCB_orig = sys.modules['owner_cache_backend']
    check('generic_backend_origin', Path(OCB.__file__).resolve() == ROOT / 'owner_cache_backend_generic.py')
    check('original_backend_still_bound_for_runtime',
          Path(OCB_orig.__file__).resolve() == Path('/opt/pretrain_next/epic_owner_cache_20261129/versions/v4/owner_cache_backend.py')
          and issubclass(QOR.QuackOwnerRuntime, OCB_orig.ProductionRuntime))
    check('CUDA_uninitialized_after_imports', not torch.cuda.is_initialized())
    sched = T.parse_micro_schedule(os.environ.get('KF_MICRO_SCHEDULE'), a.micro, a.accum)
    eff = sched if sched is not None else (a.micro,) * a.accum
    check('micro_schedule', sum(eff) == a.micro * a.accum and len(eff) % 2 == 0, effective=list(eff)[:4], n=len(eff))
    # 3. env-conditional imports of main() before the model exists (CPU-safe subset)
    installs = {}
    def opt(name, fn):
        try:
            installs[name] = repr(fn())[:200]
        except Exception as e:  # noqa: BLE001
            installs[name] = 'ERROR ' + type(e).__name__ + ': ' + str(e)[:200]
    if os.environ.get('KF_SPLIT_CE'):
        opt('split_ce+video_model_ce_triton', lambda: (__import__('split_ce'), __import__('video_model_ce_triton')))
    if os.environ.get('KF_FUSED_SWIGLU'):
        opt('moe14.install', lambda: __import__('moe14').install())
    if os.environ.get('KF_PERF17'):
        opt('perf17.install', lambda: __import__('perf17').install())
    if os.environ.get('KF_FP8_MOE'):
        opt('moe_fp8.install', lambda: __import__('moe_fp8').install())
    check('no_shape_maps_installed', not os.environ.get('KF_FP8_GMM_TUNING_MAP') and not os.environ.get('KF_FP8_PACK_TUNING_MAP'))
    if os.environ.get('KF_ROUTE_TUNE') or os.environ.get('KF_SWIGLU_TUNE'):
        opt('kernel_tuning.install', lambda: __import__('kernel_tuning').install())
    if os.environ.get('KF_QK_FUSED'):
        opt('qk_norm_rope.install', lambda: __import__('qk_norm_rope').install(
            eps=1.1920928955078125e-7, packed=bool(os.environ.get('KF_PACK_QKV')),
            round_norm=os.environ.get('KF_QK_ROUND_NORM', '1') == '1', round_grad=os.environ.get('KF_QK_ROUND_GRAD', '1') == '1'))
    import moe_dg_wgrad, moe_fp8
    opt('moe_dg_wgrad.patch_shadow_hook', lambda: moe_dg_wgrad.patch_shadow_hook(K))
    if os.environ.get('KF_OPT17'):
        opt('kf17_opt', lambda: __import__('kf17_opt').NorMuon17)
    opt('te_hook_eval(import only)', lambda: __import__('te_hook_eval'))
    OIC.assert_modules({'moe_dg_wgrad': moe_dg_wgrad, 'moe_fp8': moe_fp8})
    OIC.assert_legacy_unused(moe_dg_wgrad, moe_fp8)
    check('conditional_imports', not any(v.startswith('ERROR') for v in installs.values()), installs=installs)
    check('CUDA_uninitialized_after_installs', not torch.cuda.is_initialized())
    # 4. model on meta
    c = K.Cfg()
    raw = json.load(open(a.cfg))
    for k, v in raw.items():
        if k != 'rope_theta_global':
            setattr(c, k, v)
    K.ROPE['theta_global'] = float(raw.get('rope_theta_global', 0) or 0)
    with torch.device('meta'):
        model = KF.Model12(c)
        model.emb = KF.ScaledEmbedding(model.emb, c.d ** .5)
    E, k, D, F = c.n_exp, c.top_k, c.d, c.exp_ff
    moes = [b.ffn for b in model.blocks if b.is_moe]
    shapes_ok = all(tuple(m.w13.shape) == (E, 2 * F, D) and tuple(m.w2.shape) == (E, D, F) for m in moes)
    nparam = sum(p.numel() for p in model.parameters())
    nexp = sum(m.w13.numel() + m.w2.numel() for m in moes)
    check('meta_model_expert_shapes', shapes_ok and len(moes) == c.n_layer - c.n_dense,
          moe_layers=len(moes), params_total=nparam, params_expert=nexp,
          params_active_approx=nparam - nexp + nexp * k // E, w13=list(moes[0].w13.shape), w2=list(moes[0].w2.shape))
    # 5. shadow (world 2) on meta with contract runtime; same parameter partition as main()
    def build(module):
        muon, router, flat = [], [], []
        for n, p in model.named_parameters():
            if n.startswith(('emb', 'head')):
                continue
            (router if n.endswith('router') else muon if p.dim() >= 2 and not getattr(p, 'adamw', False) else flat).append(p)
        for mod in moes:
            for attr in ('_owner_cache_registry',):
                if hasattr(mod, attr): delattr(mod, attr)
            mod.__dict__.pop('forward', None)
        rt = ContractRuntime()
        sh = module.OwnerCacheShadow(model, muon, 0, 2, hook_factory=K.Shadow._hook, runtime=rt)
        return sh, rt
    sh, rt = build(OCB)
    ents = sh.cache.entries
    check('registry_entries', len(ents) == 2 * len(moes) and {e.shape for e in ents} == {(E, 2 * F, D), (E, D, F)},
          payload_fp8_bytes=sh.cache.payload_elements, scale_bytes=4 * sh.cache.scale_elements,
          owned_by_rank0=sum(e.owner == 0 for e in ents), owned_by_rank1=sum(e.owner == 1 for e in ents))
    OIC.assert_fresh_cache(sh)
    check('fresh_cache', True)
    expect_raise('install_rejects_contract_runtime', lambda: OCB.install_cached_moe(model, sh),
                 'contract_runtime_cannot_install_production')
    rt.contract_only = False
    info = OCB.install_cached_moe(model, sh)
    check('generic_install_cached_moe', info['layers'] == len(moes) and info['expert_weights'] == 2 * len(moes), info=info)
    # 6a. _cached_moe_forward gate on meta input: must pass the shape gate and stop at the sentinel M
    x = torch.empty((1, 128, D), device='meta', dtype=torch.float32)
    mod = moes[0]
    def run_fwd():
        return mod.forward(x)
    try:
        run_fwd(); reached = 'returned'
    except Sentinel:
        reached = 'sentinel'
    except Exception as e:  # noqa: BLE001
        reached = 'other:' + type(e).__name__ + ':' + str(e)[:160]
    check('generic_moe_forward_passes_shape_gate', reached == 'sentinel' or (reached.startswith('other:')
          and 'unsupported_moe_configuration' not in reached and 'unsupported_non_aligned' not in reached), reached=reached)
    saved_k = mod.c.top_k
    try:
        mod.c.top_k = E + 1
        expect_raise('generic_moe_forward_negative_topk', run_fwd, 'unsupported_moe_configuration')
    finally:
        mod.c.top_k = saved_k
    # 6b. CachedExperts.forward gate with a stub registry
    class Ent:
        def __init__(self, shape): self.shape = shape
    def stub_registry(s13, s2):
        r = types.SimpleNamespace(runtime=rt, shadow=types.SimpleNamespace(active=True), failed=False)
        table = {id(mod.w13): (Ent(s13), (None,) * 4), id(mod.w2): (Ent(s2), (None,) * 4)}
        r.get = lambda p: table[id(p)]
        return r
    xb = torch.empty((128, D), device='meta', dtype=torch.bfloat16)
    wp = torch.empty((128 * k + 128 * E, 1), device='meta', dtype=torch.bfloat16)
    def ce(reg, kk, xx=xb):
        return OCB.CachedExperts.forward(types.SimpleNamespace(), xx, wp, mod.w13, mod.w2, None, None, None, None, kk, reg, False)
    try:
        ce(stub_registry((E, 2 * F, D), (E, D, F)), k); reached = 'returned'
    except Sentinel:
        reached = 'sentinel'
    check('generic_cached_experts_passes_shape_gate', reached == 'sentinel', reached=reached)
    expect_raise('cached_experts_negative_w2', lambda: ce(stub_registry((E, 2 * F, D), (E, D, F + 16)), k), 'unsupported_expert_shape')
    expect_raise('cached_experts_negative_k', lambda: ce(stub_registry((E, 2 * F, D), (E, D, F)), E + 1), 'unsupported_expert_shape')
    expect_raise('cached_experts_negative_x', lambda: ce(stub_registry((E, 2 * F, D), (E, D, F)), k,
                 torch.empty((128, D + 16), device='meta', dtype=torch.bfloat16)), 'unsupported_expert_shape')
    # 6c. original v4 backend as control
    base_shape = (E, k, D, F) == (44, 3, 3072, 1408)
    sh0, rt0 = build(OCB_orig); rt0.contract_only = False
    if base_shape:
        info0 = OCB_orig.install_cached_moe(model, sh0)
        check('control_original_backend_accepts_base', info0['layers'] == len(moes))
    else:
        expect_raise('control_original_backend_rejects_new_shape', lambda: OCB_orig.install_cached_moe(model, sh0),
                     'unsupported_expert_shape')
    # 7. QuACK owner view and fused transpose dispatch
    N = a.micro * c.seq
    caps = sorted({m * c.seq * k + 128 * E for m in set(eff)})
    roles = [(2 * F, D), (D, F), (F, D), (D, 2 * F)]   # (n, k) of fwd w13, fwd w2, dgrad via w2^T, dgrad via w13^T
    marker = object(); calls = []
    class FakeOrig:
        def gmm_fwd(self, *args):
            calls.append(1); return marker
    view = QOR._GemmModuleView(FakeOrig())
    selected, fallback = [], []
    before = dict(QOR.COUNTS['shapes'])
    for m in caps:
        for n, kk in roles:
            aq = torch.empty((m, kk), device='meta', dtype=torch.float8_e4m3fn)
            bq = torch.empty((E, n, kk), device='meta', dtype=torch.float8_e4m3fn)
            if QOR.is_verified_shape(aq, bq):
                selected.append(f'{m},{n},{kk},{E}')
            else:
                assert view.gmm_fwd(aq, None, bq, None, None) is marker
                fallback.append(f'{m},{n},{kk},{E}')
    if base_shape:
        known = [s for s in selected if s in QOR.SELECTED_MAP]
        check('quack_base_shapes_select_measured_tilemap', len(selected) == 4 * len(caps) and known == selected,
              selected={s: QOR.SELECTED_MAP[s] for s in selected})
    else:
        check('quack_new_shapes_all_fallback_to_original_gmm', not selected and len(fallback) == 4 * len(caps)
              and len(calls) == len(fallback), fallback=fallback,
              fallback_target='moe_fp8.gmm_fwd (fp8_grouped Triton), as in owner_cache v4 before QuACK')
    check('quack_no_selected_counter_change', QOR.COUNTS['shapes'] == before)
    fused = {str(s): ETR.uses_fused_shape(s) for s in ((E, 2 * F, D), (E, D, F))}
    check('exact_transpose_dispatch', all(fused.values()) == base_shape and (base_shape or not any(fused.values())),
          fused_transpose=fused, note='False = original quant_rows(w.transpose) path (exact original operator)')
    check('CUDA_uninitialized_at_end', not torch.cuda.is_initialized())
    return dict(env=env_view)


if __name__ == '__main__':
    out = os.environ.get('EPIC_GENERIC_CPU_REPORT')
    extra, err = {}, None
    try:
        extra = main()
    except Exception:  # noqa: BLE001
        err = traceback.format_exc()
    rep = dict(schema='epic15a19_owner_generic_cpu.v1', passed=err is None, error=err, GPU_executed=False,
               tests=rows, **(extra or {}))
    txt = json.dumps(rep, indent=1, default=str)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(txt + '\n')
    print(json.dumps(dict(passed=err is None, n_tests=len(rows), failed=[r['test'] for r in rows if not r['passed']],
                          error=(err or '')[-1500:])))
    sys.exit(0 if err is None else 1)
