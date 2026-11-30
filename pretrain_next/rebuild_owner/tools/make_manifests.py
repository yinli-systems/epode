#!/usr/bin/env python3
"""rebuild_owner: generate the hash contracts the owner stack reads, from the files ACTUALLY deployed (CPU only).
  1. <v4>/source_contract.json and <deepopt/code_owner>/source_contract.json  (owner_cache_backend[_generic].ProductionRuntime)
  2. <W>/source_manifest_v1.json  (owner_integration_contract shim: source_hashes, module_origins, env, math args)
Module origins are taken from a real import under the production PYTHONPATH (run this with that PYTHONPATH and
CUDA_VISIBLE_DEVICES=""); nothing is copied from the lost originals. Old proofs/gates are NOT recreated.
usage: make_manifests.py [--check]   (--check: only verify existing files against disk, exit 1 on mismatch)"""
import hashlib, importlib, json, os, sys
from pathlib import Path

P = Path('/opt/pretrain_next')
V4 = P / 'epic_owner_cache_20261129/versions/v4'
CO = P / 'epic15a19_20261129/deepopt/code_owner'
W = P / 'epic_quack_tilemap_owner_20261129/prepared/v1'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def origin(name):
    m = importlib.import_module(name)
    p = Path(m.__file__).resolve()
    return dict(path=str(p), sha256=sha(p))


RUNTIME_MODULES = ['moe_fp8', 'deep_gemm', 'fused_bwd_recompute_proto']
TRAINER_MODULES = ['exact_transpose_runtime', 'quack_owner_runtime', 'owner_cache_backend', 'epic_memory_diag',
                   'keyframe_train_take5_v4', 'kf12_model', 'fast_reels', 'kf13_opt', 'outer_sync', 'omni_lr_schedule',
                   'keyframe_extreme_backend', 'pair_shard', 'moe_dg_wgrad', 'te_hook_eval', 'tilemap_adapter',
                   'tilemap_contract', 'tilemap_owner_contract', 'quack_rowscale']
OPTIONAL = ['eval_kf12', 'health']
# math-relevant environment common to run_candidate_body.sh, run_owner_generic.sh and launch_extreme_v3_prod.sh
REQUIRED_ENV = {'FA_CLC': '1', 'KF_TE_SKIP_LAST': '0', 'EPIC_QUACK_TILE': '1cta_128x256', 'KF_TE': '1',
                'KF_DG_WGRAD': '1', 'KF_TE_FUSE_WGRAD': '1', 'EPIC_FUSED_SWIGLU': '1', 'EPIC_CONTIG_TANGENTS': '1',
                'KF_CE_CHUNK': '32768', 'KF_FP8_GMM_TUNING_MAP': '', 'KF_FP8_PACK_TUNING_MAP': ''}
FORBIDDEN_ENV = ['KF_QK_TILES', 'KF_FP8_BWD_RECOMPUTE24_REPORT', 'KF_MTP', 'KF_ARCH', 'KF_TRUE_BF16_RESID',
                 'KF_OPT_TILE_MAP', 'KF_PAIR_SHARE']
MATH_ARGS = dict(lr=4e-4, emb_lr=3e-4, router_bias_lr=3e-3, warmup=100, seed=20261106)


def build():
    sources = {}
    for d in (V4, W, P / 'epic_quack_tilemap_20261129/prepared/v1', P / 'epic_quack_rowscale_20261129/prepared/v1',
              P / 'epic_transpose_clc_combo_20261129/prepared/v1', P / 'epic_kernel_20261129', P / 'epic_validation_20261129',
              P / 'epic_transpose_quant_20261129', CO):
        for f in sorted(d.glob('*.py')):
            sources[str(f)] = sha(f)
    rt = {n: origin(n) for n in RUNTIME_MODULES}
    sc = dict(schema='owner_cache_source_contract.rebuilt.v1', rebuilt='2026-11-30',
              sources={}, module_origins=rt)
    sc['sources'] = {rt[n]['path']: dict(sha256=rt[n]['sha256']) for n in rt}
    if '--runtime-only' in sys.argv:
        return sc, None
    mods = {n: origin(n) for n in TRAINER_MODULES + RUNTIME_MODULES}
    for n in OPTIONAL:
        try:
            mods[n] = origin(n)
        except Exception as e:
            print(json.dumps(dict(event='optional_module_unavailable', name=n, error=repr(e)[:200])))
    man = dict(schema='owner_cache_transpose_clc_combo.v1', rebuilt='2026-11-30',
               note='regenerated from deployed files; no historical proofs included',
               trainer=str(CO / 'train_owner_generic.py'), source_hashes=sources, module_origins=mods,
               required_environment=REQUIRED_ENV, forbidden_environment=FORBIDDEN_ENV, math_arguments=MATH_ARGS)
    return sc, man


def main():
    sc, man = build()
    targets = {V4 / 'source_contract.json': sc, CO / 'source_contract.json': sc}
    if man is not None:
        targets[W / 'source_manifest_v1.json'] = man
    if '--check' in sys.argv:
        bad = [str(p) for p, d in targets.items() if not p.is_file() or
               {k: v for k, v in json.loads(p.read_text()).items()} != json.loads(json.dumps(d))]
        print(json.dumps(dict(event='manifest_check', mismatched=bad)))
        sys.exit(1 if bad else 0)
    for p, d in targets.items():
        p.write_text(json.dumps(d, indent=1, sort_keys=True))
    print(json.dumps(dict(event='manifests_written', files=[str(p) for p in targets], n_sources=len(man['source_hashes']) if man else 0,
                          n_modules=len(man['module_origins']) if man else 0)))


if __name__ == '__main__':
    main()
