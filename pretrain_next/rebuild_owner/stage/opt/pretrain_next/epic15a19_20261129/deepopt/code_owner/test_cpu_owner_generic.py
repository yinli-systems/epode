"""Narrow actual-import, observed geometry and unchanged owner-contract CPU checks."""
from pathlib import Path
import ast
import copy
import hashlib
import json
import os
import sys


def main(out):
    if sys.flags.optimize or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU_hidden_CUDA_and_assertions_required')
    import torch
    import torch._dynamo
    import transformer_engine.pytorch
    import cloudpickle
    import quack_owner_runtime as R
    import owner_cache_backend_generic as OCB   # epic15a19 generic
    import owner_integration_contract as OIC
    C = R.C
    checks = []
    def check(name, ok):
        if not ok:
            raise RuntimeError(name)
        checks.append(dict(test=name, passed=True))
    check('actual_imports_CUDA_uninitialized', not torch.cuda.is_initialized())
    check('fixed_cloudpickle_vendor', Path(cloudpickle.__file__).resolve().is_relative_to(
          C.STUDY.parent.parent.parent / 'epic_quack_rowscale_20261129/prepared/v1/vendor/python'))
    check('actual_map_proof_recomputed', C.verify() == R.PROOF)
    OIC.assert_modules({'quack_owner_runtime': R, 'tilemap_owner_contract': C,
                        'tilemap_adapter': R.T, 'tilemap_contract': R.T.C, 'quack_rowscale': R.Q})
    check('actual_new_and_frozen_module_origins', True)
    base, candidate = R.ETR.ExactTransposeRuntime(), R.QuackOwnerRuntime()
    base.load(); candidate.load()
    original, view = base.M, candidate.M
    check('owner_original_module_not_globally_replaced', view.original is original and base.M is original)
    check('BF16_wgrad_same_function', candidate.dg is base.dg and candidate.accumulate.__func__ is base.accumulate.__func__)
    check('two_direction_cache_quantization_same_function', candidate.quantize_into.__func__ is base.quantize_into.__func__)
    check('fused_backward_same_module', candidate.fused is base.fused)
    candidate.load()
    check('idempotent_owner_proxy', candidate.M is view)
    for name in ('quant_rows', 'gather_quant', 'gather_bf16', 'swiglu_quant', 'combine_rows'):
        check('unchanged_' + name, getattr(view, name) is getattr(original, name))

    # Exercise the *real frozen* GeometryOnly.gemm argument transform on meta tensors.
    # The only fake is its final original.gemm sink: no device code is called.
    kwargs = dict(tile_M=128, tile_N=256, cluster_M=1, cluster_N=1,
        persistent=True, is_dynamic_persistent=False, split_k=1, rounding_mode=R.Q.RN,
        b_kn=False, SFA=None, SFB=None, C=None, A_idx=None, swap_ab=False,
        add_to_output=False, transform_a=None, transform_sf=None, epi_args=object(), cu_seqlens_m=object())
    marker, calls = object(), []
    class FakeSink:
        def gemm(self, *args, **kw):
            calls.append((args, kw))
            return marker
    old_q, old_original, old_row, old_epi = R.Q.gmm_fwd, original.gmm_fwd, R.Q.row_column_scale, R._ORIGINAL_EPI
    sink = FakeSink()
    try:
        R._ORIGINAL_EPI = sink
        R.Q.row_column_scale = sink
        def invoke_epilogue(*args):
            return R.Q.row_column_scale.gemm(*args, **kwargs)
        R.Q.gmm_fwd = invoke_epilogue
        fallback_marker = object()
        original.gmm_fwd = lambda *args: fallback_marker
        test_view = R._GemmModuleView(original)
        for key, config in C.EXPECTED_MAP.items():
            m, n, k, e = map(int, key.split(','))
            aq = torch.empty((m, k), device='meta', dtype=torch.float8_e4m3fn)
            bq = torch.empty((e, n, k), device='meta', dtype=torch.float8_e4m3fn)
            args = (aq, object(), bq, object(), object())
            check('selected_real_shape_' + key, test_view.gmm_fwd(*args) is marker)
            passed_args, changed = calls[-1]
            geometry = R.T.C.CONFIGS[config]
            expected = dict(kwargs, tile_M=geometry[0], tile_N=geometry[1],
                            cluster_M=geometry[2], cluster_N=geometry[3], is_dynamic_persistent=geometry[4])
            check('actual_only_five_geometry_fields_' + key,
                  all(a is b for a, b in zip(passed_args, args)) and changed == expected
                  and R.Q.row_column_scale is sink and not test_view.busy)
        for m, e, n, k in ((6400, 44, 2816, 3072), (103936, 56, 2816, 3072), (153088, 44, 256, 256)):
            aq = torch.empty((m, k), device='meta', dtype=torch.float8_e4m3fn)
            bq = torch.empty((e, n, k), device='meta', dtype=torch.float8_e4m3fn)
            check(f'unknown_shape_fallback_{m}_{e}_{n}_{k}',
                  test_view.gmm_fwd(aq, None, bq, None, None) is fallback_marker)
        check('eight_actual_epilogue_calls', len(calls) == 8 and R.COUNTS['selected'] == 8
              and R.COUNTS['fallback'] == 3 and R.COUNTS['actual_geometry'] == {
                  key: dict(config=config, calls=1) for key, config in C.EXPECTED_MAP.items()})
        R.Q.gmm_fwd = lambda *args: marker
        aq = torch.empty((103936, 3072), device='meta', dtype=torch.float8_e4m3fn)
        bq = torch.empty((44, 2816, 3072), device='meta', dtype=torch.float8_e4m3fn)
        try:
            test_view.gmm_fwd(aq, None, bq, None, None)
        except RuntimeError as e:
            check('entry_without_actual_geometry_rejected', str(e) == 'selected_geometry_was_not_actually_called_once')
        else:
            raise RuntimeError('entry_counter_must_not_fake_geometry_use')
        def failing(*args):
            raise RuntimeError('CPU_fake_kernel_failure')
        R.Q.gmm_fwd = failing
        try:
            test_view.gmm_fwd(aq, None, bq, None, None)
        except RuntimeError as e:
            check('failure_restores_original_epilogue', str(e) == 'CPU_fake_kernel_failure'
                  and R.Q.row_column_scale is sink and not test_view.busy)
        else:
            raise RuntimeError('failure_not_propagated')
        test_view.busy = True
        try:
            test_view.gmm_fwd(aq, None, bq, None, None)
        except RuntimeError as e:
            check('nested_call_rejected_before_kernel', str(e) == 'nested_concurrent_or_foreign_epilogue')
        else:
            raise RuntimeError('nested_call_accepted')
        test_view.busy = False
    finally:
        R.Q.gmm_fwd, original.gmm_fwd, R.Q.row_column_scale, R._ORIGINAL_EPI = old_q, old_original, old_row, old_epi
    check('all_CPU_stubs_restored', R.Q.gmm_fwd is old_q and original.gmm_fwd is old_original
          and R.Q.row_column_scale is old_row and R._ORIGINAL_EPI is old_epi)

    record = dict(event='quack_tilemap_owner_gmm_summary', rank=0, base_tile='1cta_128x256',
        selected_map=C.EXPECTED_MAP, selected_map_sha256=C.sha(C.MAP_PATH), selected=42240, fallback=0,
        shapes=C.EXPECTED_COUNTS, actual_geometry={k:dict(config=C.EXPECTED_MAP[k], calls=n)
          for k,n in C.EXPECTED_COUNTS.items()}, cache_lifecycle_changed=False, BF16_wgrad_changed=False,
        frozen_adapter=str(C.STUDY/'tilemap_adapter.py'), frozen_adapter_sha256=C.FIXED_STUDY['tilemap_adapter.py'])
    check('full40_counter_positive', C.validate_runtime_record(record, 0)['passed'] is True)
    first = next(iter(C.EXPECTED_MAP))
    for name in ('fallback', 'missed_shape', 'wrong_geometry', 'wrong_calls'):
        bad = copy.deepcopy(record)
        if name == 'fallback': bad['fallback'] = 1
        elif name == 'missed_shape': del bad['shapes'][first]
        elif name == 'wrong_geometry': bad['actual_geometry'][first]['config'] = 'B'
        else: bad['actual_geometry'][first]['calls'] -= 1
        try:
            C.validate_runtime_record(bad, 0)
        except RuntimeError:
            check('full40_counter_negative_' + name, True)
        else:
            raise RuntimeError('invalid_counter_accepted:' + name)
    tree = ast.parse(Path(OCB.__file__).read_text())
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'CachedExperts')
    for name in ('forward', 'backward'):
        fn = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == name)
        calls = [x for x in ast.walk(fn) if isinstance(x, ast.Call) and ast.unparse(x.func) == 'M.gmm_fwd']
        assigned = [ast.unparse(x.value) for x in ast.walk(fn) if isinstance(x, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'M' for t in x.targets)]
        check('actual_owner_uses_runtime_two_GMMs_' + name,
              len(calls) == 2 and len(assigned) == 1 and assigned[0].endswith('.runtime.M'))
    # epic15a19 generic: shim OIC + generic trainer; trainer differs from the original by the one OCB import line only
    GT = Path(OIC.__file__).resolve().parent / 'train_owner_generic.py'
    check('shim_OIC_in_use', getattr(OIC, 'GENERIC', False) is True)
    manifest = OIC.verify_static_sources(str(GT), verify_data=True)
    check('original_trainer_still_byte_identical', C.sha(C.ROOT / 'train_quack_owner_v1.py') == C.sha(C.BASE / 'train_quack_owner_v1.py'))
    import difflib
    d = [l for l in difflib.unified_diff((C.ROOT / 'train_quack_owner_v1.py').read_text().splitlines(), GT.read_text().splitlines(), n=0, lineterm='')
         if l[:1] in '+-' and not l.startswith(('+++', '---'))]
    check('generic_trainer_only_backend_import_changed', len(d) == 2 and d[0] == '-import owner_cache_backend as OCB'
          and d[1].startswith('+import owner_cache_backend_generic as OCB'))
    check('actual_map_frozen_reverified', manifest['tilemap_owner_proof'] == C.verify())
    check('CUDA_uninitialized_at_end', not torch.cuda.is_initialized())
    result = dict(schema='quack_tilemap_owner_CPU_generic.v1', passed=True, GPU_executed=False, CUDA_initialized=False,
        test_count=len(checks), tests=checks, runtime_sha256=C.sha(R.__file__),
        contract_sha256=C.sha(C.__file__), test_sha256=C.sha(__file__),
        manifest_sha256=C.sha(C.ROOT / 'source_manifest_v1.json'), selected_map_sha256=C.sha(C.MAP_PATH),
        actual_new_imports={name:dict(path=str(Path(mod.__file__).resolve()), sha256=C.sha(mod.__file__))
            for name,mod in [('quack_owner_runtime',R),('tilemap_owner_contract',C),('tilemap_adapter',R.T),('quack_rowscale',R.Q)]},
        limits='Actual imports and CPU/meta dispatch only. No CUDA kernel, new full40 or throughput evidence.')
    with Path(out).open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(dict(passed=True, test_count=len(checks), CUDA_initialized=False, GPU_executed=False)))


if __name__ == '__main__':
    main(sys.argv[1])
