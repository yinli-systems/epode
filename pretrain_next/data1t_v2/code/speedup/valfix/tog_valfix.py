#!/usr/bin/env python3
"""Text-only 500M MoE for v13: knowledge-first data, NorMuon with cautious decay, two DiLoCo workers, even expert load.

Uses the proven pieces: FA4 attention, fused CE, Muon on trunk matrices, bf16 shadow weights, router-bias balancing.
Stages: run `--stop-step` for the stable phase, then `--resume` with a higher-quality --mix for the decay phase.
Refuses to start beside another CUDA client unless --share-gpu is given; never overwrites a run without --resume.

pretrain_next/code/train_text13_pair.py = b300-deepopt release final24_v3 train_text13_experiment.py plus
  * PAIR mode (torchrun --nproc_per_node=W): exact data parallelism over the GPUs of one pod with the fp32 masters and
    NorMuon state of the block matrices sharded by owner (pair_shard.py). Micro i of the single-GPU stream goes to GPU
    i % W; gradients are summed once per step; owners update and broadcast bf16 working copies. Saves ~47 GB per GPU
    on the 15.6B flagship, which is what makes micro 8 fit. Checkpoints are per-rank shards (merge_pair_ckpt.py).
  * cfg key rope_theta_global (as train_text13_next.py): RoPE base of the global layers, fixed from step 0.
  * KF_TE=1 (te-venv only): selected dense projections run as Transformer Engine MXFP8 / NVFP4 linears (te_hook.py).
  * KF_DG_WGRAD=1 (te-venv + DeepGEMM): expert weight gradients accumulated in fp32 in place (moe_dg_wgrad.py).
World size 1 runs the original code paths unchanged. See ../patches/train_text13_pair.diff.

pretrain_next/code/train_text13_fast.py = train_text13_pair.py plus throughput switches that do not change the maths
(see ../patches/train_text13_fast.diff and ../bench/RESULTS_zh.md round 10+):
  * KF_PIN_DATA=1: one pinned, contiguous, non-blocking upload per micro-batch (x / y sliced on the GPU) and a pinned
    cu_seqlens upload; the original path copied non-contiguous / pageable host tensors, which makes every micro-batch a
    full host-device synchronisation and lets the GPU queue run empty.
  * KF_CPU_AFFINITY=1: pin each rank's process (main + autograd threads) to the cores of its GPU's NUMA node
    (new pod: GPU0 -> 0-31,128-159, GPU1 -> 32-63,160-191; override with KF_CPU_SETS="0-31,128-159;32-63,160-191").
    The trainer's main thread is the launch bottleneck (100% of one core), so it should not migrate or share cores.
  * KF_TE_FUSE_WGRAD=1 (with KF_TE=1): TE wgrad GEMMs accumulate in fp32 straight into the master gradient (te_hook.py).
  * KF_PAIR_ASYNC_SAVE=1: pair checkpoints are snapshotted to pinned host RAM (one D2H copy per shard) and written to disk by
    a background thread (at most one in flight; joined before the next save and at exit). The shard files and their
    contents are the same as the synchronous path; only the barrier after the write is dropped (resume already requires
    every rank's file to exist, and .tmp + os.replace keeps each file atomic).
  * KF_GC_FREEZE=1: gc.freeze() + gc.disable() after setup, gc.collect() every 100 steps (no Python GC pauses mid-step).
"""
import argparse, math, glob, json, os, subprocess, sys, time, hashlib, re, gc
import owner_integration_contract as OIC
OIC.verify_static_sources(__file__)
import owner_cache_backend_generic as OCB   # epic15a19 generic: shape requires follow the model config (see .diff)
import exact_transpose_runtime as ETR
import quack_owner_runtime as QOR
OIC.assert_modules({'exact_transpose_runtime': ETR, 'quack_owner_runtime': QOR})
import numpy as np, torch
if os.environ.get('EPIC_CONTIG_TANGENTS') == '1':
    from torch._functorch import config as epic_aot_config
    epic_aot_config.guess_tangent_strides_as_outputs = False
    print(json.dumps(dict(event='aot_tangent_layout',guess_tangent_strides_as_outputs=False)),flush=True)
import epic_memory_diag
import keyframe_train_take5_v4 as K
import kf12_model as KF
from fast_reels import SkipMixedReels as MixedReels
from kf13_opt import NorMuon
from outer_sync import OuterSync
from omni_lr_schedule import lr_factor
import keyframe_extreme_backend as backend
import torch.distributed as dist
import pair_shard as PS
OIC.assert_modules({n: sys.modules[n] for n in ['owner_integration_contract', 'owner_cache_backend', 'epic_memory_diag', 'keyframe_train_take5_v4', 'kf12_model', 'fast_reels', 'kf13_opt', 'outer_sync', 'omni_lr_schedule', 'keyframe_extreme_backend', 'pair_shard']})


def parse_micro_schedule(raw, micro, accum):
    """CPU-only opt-in batching; nominal arguments still define global rows."""
    if type(micro) is not int or type(accum) is not int or micro <= 0 or accum <= 0:
        raise ValueError('micro and accum must be positive integers')
    if raw is None or not raw.strip():
        return None
    if len(raw) > 16384:
        raise ValueError('KF_MICRO_SCHEDULE is too long')
    parts = [part.strip() for part in raw.split(',')]
    global_rows = micro * accum
    if len(parts) > global_rows or any(not re.fullmatch(r'[1-9][0-9]*', part) for part in parts):
        raise ValueError('KF_MICRO_SCHEDULE requires comma-separated positive decimal integers')
    schedule = tuple(int(part) for part in parts)
    if sum(schedule) != global_rows:
        raise ValueError(f'KF_MICRO_SCHEDULE must sum to nominal micro*accum={global_rows}')
    return schedule


def micro_schedule_metadata(schedule, micro, accum, seq):
    if type(seq) is not int or seq <= 0:
        raise ValueError('Model seq must be a positive integer')
    actual = tuple(schedule) if schedule is not None else (micro,) * accum
    return dict(effective_micro_schedule=list(actual), effective_accum=len(actual),
                max_micro=max(actual), global_rows=sum(actual), seq=seq)


def masks_pinned(rows, c):
    """backend.masks_from_cpu with the cu_seqlens copy from pinned memory (non-blocking): identical tensors."""
    rows = np.asarray(rows); b, t = rows.shape; boundaries = []
    for i in range(b):
        e = np.flatnonzero(rows[i] == K.EOT)
        e = e[np.concatenate(([True], e[1:] != e[:-1] + 1))] if len(e) else e
        starts = np.unique(np.concatenate(([0], e)))
        boundaries.extend((i * t + starts).tolist())
    boundaries.append(b * t)
    offsets = np.asarray(boundaries, dtype=np.int32)
    max_seq = int(np.diff(offsets).max())
    cu = torch.from_numpy(offsets).pin_memory().cuda(non_blocking=True)
    return backend.VarlenMask(cu, max_seq, c.window), backend.VarlenMask(cu, max_seq, 0)


def clients():
    q = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True, timeout=20, check=True)
    return {int(x) for x in q.stdout.split()} - {os.getpid()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--reels', required=True); ap.add_argument('--mix', required=True)
    ap.add_argument('--cfg', required=True); ap.add_argument('--steps', type=int, required=True); ap.add_argument('--stop-step', type=int, default=0)
    ap.add_argument('--micro', type=int, default=32); ap.add_argument('--accum', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--emb-lr', type=float, default=3e-4); ap.add_argument('--router-bias-lr', type=float, default=1e-3)
    ap.add_argument('--warmup', type=int, default=300); ap.add_argument('--decay-steps', type=int, default=0)
    ap.add_argument('--flat-lr', type=float, default=0., help='AdamW LR of the vector/scalar parameters (norm gains, QK-norm gains, lambdas); 0 = --lr')
    ap.add_argument('--flat-wd', type=float, default=0., help='AdamW weight decay of the vector/scalar parameters')
    ap.add_argument('--anneal-start', type=int, default=0, help='with --anneal-to: step from which the stable LR falls linearly')
    ap.add_argument('--anneal-to', type=float, default=0., help='>0: the matrix (Muon) LR and the router LR fall linearly to this value (router: a tenth of it) at the decay start; '
                    'the embedding LR and --flat-lr are AdamW rates already in the usual range and stay constant until the decay')
    ap.add_argument('--save-every', type=int, default=1000); ap.add_argument('--seed', type=int, default=20261106)
    ap.add_argument('--outer-every', type=int, default=0); ap.add_argument('--outer-dir', default=''); ap.add_argument('--worker-id', type=int, default=0); ap.add_argument('--num-workers', type=int, default=1)
    ap.add_argument('--outer-overlap', type=int, default=0, help='>0: overlapped int8 DiLoCo (outer_sync17), the outer update lands this many steps after its round starts')
    ap.add_argument('--resume', action='store_true'); ap.add_argument('--share-gpu', action='store_true'); ap.add_argument('--no-save', action='store_true')
    ap.add_argument('--init', default='', help='start from these weights (and MoE balancing biases) with fresh optimizers, data order and step 0')
    ap.add_argument('--fp8', default='', help='dense, moe or dense,moe: forward and input-gradient GEMMs in FP8; weight gradients stay BF16')
    a = ap.parse_args()
    OIC.validate_launch(a)
    OIC.verify_static_sources(verify_data=True)
    owner_unit_proof = OIC.verify_gpu_gate()
    print(json.dumps(dict(event='owner_cache_unit_admission', **owner_unit_proof)), flush=True)
    if os.environ.get('KF_CPU_AFFINITY') == '1':
        sets = os.environ.get('KF_CPU_SETS', '0-31,128-159;32-63,160-191').split(';')
        local = int(os.environ.get('LOCAL_RANK', '0'))
        cpus = set()
        for part in sets[local % len(sets)].split(','):
            lo, _, hi = part.partition('-'); cpus.update(range(int(lo), int(hi or lo) + 1))
        cpus &= os.sched_getaffinity(0)
        if not cpus: raise RuntimeError('Empty CPU affinity intersection')
        os.sched_setaffinity(0, cpus)
        torch.set_num_threads(min(torch.get_num_threads(), 8, len(cpus)))
        print(json.dumps(dict(event='cpu_affinity', rank=local, cpus=sorted(cpus))), flush=True)
    RANK, WORLD = PS.init()
    PAIR = WORLD > 1
    if PAIR and os.environ.get('KF_SAVE_FINAL_CANDIDATE') == '1':
        raise RuntimeError('PAIR requires rank-sharded checkpoints; unsafe full candidate save disabled')
    if PAIR and (a.outer_every or os.environ.get('KF_ASYNC_CHECKPOINT') == '1' or os.environ.get('KF_MTP') or os.environ.get('KF_ARCH')):
        raise SystemExit('pair mode: no DiLoCo outer sync, async checkpoint, MTP or KF_ARCH (not validated)')
    use_async_checkpoint = os.environ.get('KF_ASYNC_CHECKPOINT') == '1'
    if use_async_checkpoint and a.outer_every != 0:
        raise NotImplementedError('KF_ASYNC_CHECKPOINT does not support outer/DiLoCo synchronization or sidecars')
    if os.environ.get('KF_QK_TILES') == '1' and (os.environ.get('KF_QK_FUSED') != '1'
            or os.environ.get('KF_QK_ROUND_NORM', '1') != '0' or os.environ.get('KF_QK_ROUND_GRAD', '1') != '0'):
        raise ValueError('KF_QK_TILES requires KF_QK_FUSED=1 and both KF_QK_ROUND_NORM/KF_QK_ROUND_GRAD=0')
    # Validate before any GPU query, model construction or CUDA allocation.
    micro_schedule = parse_micro_schedule(os.environ.get('KF_MICRO_SCHEDULE'), a.micro, a.accum)
    effective_micros = micro_schedule if micro_schedule is not None else (a.micro,) * a.accum
    global_rows = sum(effective_micros)
    # PAIR: which GPU runs micro i. Default i % WORLD. KF_PAIR_SHARE=17,15 gives GPU r that many micro-batches per step,
    # interleaved (largest deficit first), so a GPU that clocks lower under the power cap gets less work. The global
    # set of micro-batches, their order in the data stream and their loss weights are unchanged: only which GPU
    # computes each one, i.e. the summation order of the gradient.
    share = [int(x) for x in os.environ.get('KF_PAIR_SHARE', '').split(',') if x] if PAIR else []
    if share:
        if len(share) != WORLD or sum(share) != len(effective_micros) or min(share) < 1:
            raise SystemExit(f'KF_PAIR_SHARE={share} must have {WORLD} positive entries summing to {len(effective_micros)}')
        owner_of, got, n = [], [0] * WORLD, len(effective_micros)
        for i in range(n):
            r = max(range(WORLD), key=lambda r: (share[r] * (i + 1) / n - got[r], -r)); owner_of.append(r); got[r] += 1
    else:
        if PAIR and len(effective_micros) % WORLD:
            raise SystemExit(f'pair mode: {len(effective_micros)} micro-batches per step do not split over {WORLD} GPUs')
        owner_of = [i % WORLD for i in range(len(effective_micros))]
    for part in filter(None, a.fp8.split(',')):
        if part not in K.FP8:
            raise SystemExit(f'unknown --fp8 part {part}')
        K.FP8[part] = True
    ck = sorted(glob.glob(f'{a.out}/step_*.pt'))
    if PAIR:
        ck = sorted(set(p.split('.rank')[0] for p in glob.glob(f'{a.out}/step_*.rank*.pt') if not p.endswith('.tmp')))
        ck = [p for p in ck if all(os.path.exists(f'{p}.rank{r}.pt') for r in range(WORLD))]
    o17_state = lambda st: f"{os.environ.get('KF_OUTER_STATE', '') or a.outer_dir}/state17_w{a.worker_id}_s{st:08d}/meta.json"
    if ck and a.outer_every and a.outer_overlap and not os.environ.get('KF_SYNC18'):      # v6 keeps no outer state: every checkpoint is usable
        # a checkpoint taken where an outer round started (marked by a .outer17 sidecar) is usable only once that round's
        # starting state reached disk; the last checkpoint of a phase (round landed by close()) needs none
        good = [p for p in ck if not os.path.exists(p + '.outer17') or os.path.exists(o17_state(int(p.rsplit('_', 1)[1].split('.')[0])))]
        if good and good[-1] != ck[-1]:
            print(json.dumps(dict(event='outer17_resume_older', newest=ck[-1], using=good[-1])), flush=True)
        ck = good or ck
    if ck and not a.resume:
        raise SystemExit('Output has checkpoints; pass --resume or choose a new directory')
    if not a.share_gpu and not PAIR and clients():
        print(json.dumps(dict(event='gpu_busy'))); raise SystemExit(75)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch._dynamo.config.recompile_limit = 64
    backend.configure_performance(True); backend.enable_fa4()
    K.PERF['ce_chunk'] = int(os.environ.get('KF_CE_CHUNK', '4096'))
    if os.environ.get('KF_PACK_QKV'):
        import attn_packed
        attn_packed.install()
    if os.environ.get('KF_SPLIT_CE'):
        from functools import partial
        import split_ce
        import video_model_ce_triton
        video_model_ce_triton.softcap_loss_grad_inplace = partial(
            split_ce.softcap_loss_grad_inplace,
            tile=int(os.environ.get('KF_CE_TILE', '2048')), num_warps=4)
    KF.compile_muon()
    c = K.Cfg()
    cfg_raw = json.load(open(a.cfg))
    for k, v in cfg_raw.items():
        if k != 'rope_theta_global':
            setattr(c, k, v)
    K.ROPE['theta_global'] = float(cfg_raw.get('rope_theta_global', 0) or 0)   # global-layer RoPE base from step 0
    fa4_warmup_report, fa4_last_counts = None, None
    if os.environ.get('KF_FA4_KEY_WARMUP') == '1':
        import fa4_key_warmup as fa4_warm
        fa4_warmup_report = fa4_warm.warmup(c, micros=sorted(set(effective_micros)))
        # Before any model exists, return the synthetic warmup's unused slabs.
        # Compiled FA4 functions stay cached; no training tensor is released.
        reclaim_start = time.perf_counter()
        reclaim_reserved = torch.cuda.memory_reserved()
        torch.cuda.empty_cache()
        fa4_warmup_report['allocator_reclaim_seconds'] = time.perf_counter() - reclaim_start
        fa4_warmup_report['allocator_reserved_before_reclaim'] = reclaim_reserved
        fa4_warmup_report['allocator_reserved_after_reclaim'] = torch.cuda.memory_reserved()
        fa4_last_counts = fa4_warm.cache_counts()
        if fa4_last_counts != fa4_warmup_report['cache_counts']:
            raise RuntimeError('FA4 compilation cache changed during startup allocator reclaim')
        print(json.dumps(dict(event='fa4_key_warmup_ready', **fa4_warmup_report)), flush=True)
    if os.environ.get('KF_MTP'):                # multi-token prediction, depth 1, loss weight KF_MTP (mtp17.py)
        from mtp17 import MTPModel
        model = MTPModel(c, lam=float(os.environ['KF_MTP']))
    elif os.environ.get('KF_ARCH'):             # architecture candidates under A/B (arch17.py): gdn, mhc, gdn+mhc
        import arch17
        model = arch17.build(c, os.environ['KF_ARCH'])
    else:
        model = KF.Model12(c)
    fast_resume = bool(ck and os.environ.get('KF_FAST_RESUME') == '1')
    if fast_resume and (type(model) is not KF.Model12 or any(not p.requires_grad for p in model.parameters())):
        raise RuntimeError('KF_FAST_RESUME is validated only for the standard fully trainable Model12')
    if not fast_resume:
        model.init_weights(a.seed)
    model = model.cuda()
    with torch.no_grad():                       # LayerNorm scaling: depth l starts at 1/sqrt(l)
        for i, b in enumerate(model.blocks, 1):
            b.n1.weight.fill_(i ** -.5); b.n2.weight.fill_(i ** -.5)
    model.emb = KF.ScaledEmbedding(model.emb, c.d ** .5)
    assert model.head.weight is model.emb.base.weight
    import torch._inductor.config as icfg
    if os.environ.get('KF_NO_PERSIST'):
        icfg.triton.persistent_reductions = False
    if os.environ.get('KF_PDL'):                # programmatic dependent launch: next kernel's prologue overlaps the previous tail
        icfg.triton.enable_pdl = True
    if os.environ.get('KF_BF16_RESID'):         # bf16 residual stream (Megatron default); fp32 stays in norms, softmax and optimizer
        emb_fwd = model.emb.forward
        model.emb.forward = lambda ids: emb_fwd(ids).bfloat16()
    if os.environ.get('KF_FUSED_SWIGLU'):       # one Triton kernel per direction for every SwiGLU (moe14.py, swiglu14.py)
        import moe14
        moe14.install()
    if os.environ.get('KF_PERF17'):           # vectorized fp32 += bf16 in Shadow's grad hook (perf17.py)
        import perf17
        perf17.install()
    if os.environ.get('KF_FP8_MOE'):          # row-wise FP8 expert forward/dgrad, bf16 wgrad (kern/moe_fp8.py)
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kern'))
        import moe_fp8
        moe_fp8.install()
    if os.environ.get('KF_FP8_GMM_TUNING_MAP'):
        import fp8_gmm_tuning
        print(json.dumps(fp8_gmm_tuning.install()), flush=True)
    if os.environ.get('KF_FP8_PACK_TUNING_MAP'):
        import fp8_pack_tuning
        print(json.dumps(fp8_pack_tuning.install()), flush=True)
    if os.environ.get('KF_ROUTE_TUNE') or os.environ.get('KF_SWIGLU_TUNE'):
        import kernel_tuning
        kernel_tuning.install()
    if os.environ.get('KF_QK_FUSED'):
        import qk_norm_rope
        qk_norm_rope.install(eps=1.1920928955078125e-7, packed=bool(os.environ.get('KF_PACK_QKV')),
                             round_norm=os.environ.get('KF_QK_ROUND_NORM', '1') == '1',
                             round_grad=os.environ.get('KF_QK_ROUND_GRAD', '1') == '1')
    if os.environ.get('KF_QK_TILES') == '1':
        import qk_tile_select
        print(json.dumps(qk_tile_select.install()), flush=True)
    if os.environ.get('KF_TRUE_BF16_RESID') == '1':
        import residual_bf16
        residual_bf16.install()
    if os.environ.get('KF_OPT_TILE_MAP'):
        import opt_tiles
        opt_tiles.install()
    # Owner backend calls the frozen generalized F1408 fusion directly.
    # Legacy FP8Experts/_MASTER backward installers are intentionally not invoked.
    moes = [b.ffn for b in model.blocks if b.is_moe]
    muon, router, flat = [], [], []
    for n, p in model.named_parameters():
        if n.startswith(('emb', 'head')):
            continue
        (router if n.endswith('router') else muon if p.dim() >= 2 and not getattr(p, 'adamw', False) else flat).append(p)
    OPT17 = os.environ.get('KF_OPT17', '')      # 1: fused NorMuon update (kf17_opt, same math); 2: also Newton-Schulz with the
    if os.environ.get('KF_DG_WGRAD') == '1' or os.environ.get('KF_TE_FUSE_WGRAD') == '1':   # the Shadow hook must tolerate None grads (moe_dg_wgrad.py)
        import moe_dg_wgrad
        moe_dg_wgrad.patch_shadow_hook(K)
    if os.environ.get('EPIC15A19_C_TILEMAP'):   # epic15a19: measured C tile map (code_owner/quack_c_runtime.py)
        import quack_c_runtime as QCR
        _rt = QCR.QuackCRuntime()
    else:
        _rt = QOR.QuackOwnerRuntime()
    shadow = OCB.OwnerCacheShadow(model, muon, RANK, WORLD, hook_factory=K.Shadow._hook, runtime=_rt)
    muon_all = muon
    if PAIR:
        muon = [p for p in muon if shadow.owns(p)]
    if OPT17:                                   # scalings folded into the GEMMs (half the NS time, closer to the fp32 iteration)
        from kf17_opt import NorMuon17, newton_schulz17
        if OPT17 == '2' and os.environ.get('DEEPOPT_NS') == '1':   # deepopt: contiguous normalisation (code_owner/deepopt_ns.py)
            import deepopt_ns
            newton_schulz17 = deepopt_ns.newton_schulz_dp
        om = NorMuon17(muon, lr=a.lr, orthogonalize=newton_schulz17 if OPT17 == '2' else K.newton_schulz)
        if os.environ.get('DEEPOPT_NS2') == '1':          # deepopt: same per-parameter NorMuon work on two CUDA streams
            import deepopt_ns2
            print(json.dumps(deepopt_ns2.install(om)), flush=True)
    else:
        om = NorMuon(muon, lr=a.lr, orthogonalize=K.newton_schulz)
    oa = torch.optim.AdamW([dict(params=[model.emb.base.weight], lr=a.emb_lr, weight_decay=0.), dict(params=router, lr=a.lr * .1, weight_decay=0.),
                            dict(params=flat, lr=a.flat_lr or a.lr, weight_decay=a.flat_wd)], betas=(.9, .95), eps=1e-10, fused=True)
    groups = om.param_groups + oa.param_groups
    base = [g['lr'] for g in groups]
    annealed = [True, False, True, not a.flat_lr]          # muon, embedding, router, flat
    def anneal(step):
        """Linear fall of the stable-phase LR from --anneal-start to the decay start, to --anneal-to / --lr; then held.
        Applied to the groups in `annealed` (Muon matrices, router; the flat group only while it shares --lr)."""
        if not a.anneal_to:
            return 1.
        end = a.steps - a.decay_steps
        frac = min(1., max(0., (step - a.anneal_start) / max(1, end - a.anneal_start)))
        return 1. - (1. - a.anneal_to / a.lr) * frac
    OIC.assert_modules({'moe_dg_wgrad': moe_dg_wgrad, 'moe_fp8': moe_fp8})
    OIC.assert_legacy_unused(moe_dg_wgrad, moe_fp8)
    print(json.dumps(OCB.install_cached_moe(model, shadow)), flush=True)
    OIC.assert_fresh_cache(shadow)
    TE = os.environ.get('KF_TE') == '1'                        # per-layer Transformer Engine linears (te_hook.py, te-venv only)
    if TE:
        import te_hook_eval as te_hook
        OIC.assert_modules({'te_hook_eval': te_hook})
        te_hook.install(model, shadow, emit=lambda d: print(json.dumps(d), flush=True))
    if os.environ.get('DEEPOPT_QK'):                  # deepopt: launch config of the frozen QK norm+RoPE kernels (code_owner/deepopt_qk.py)
        import deepopt_qk
        print(json.dumps(deepopt_qk.install()), flush=True)
    if os.environ.get('DEEPOPT_HEAD') == '1':        # deepopt: fused final norm + head + CE, head dW straight into the master grad
        import deepopt_head
        print(json.dumps(deepopt_head.install(model, K, global_rows * c.seq)), flush=True)
    if os.environ.get('DEEPOPT_FORK') == '1':        # deepopt: fused RMSNorm fork at the BF16/FP32 boundary (code_owner/deepopt_fork.py)
        import deepopt_fork
        print(json.dumps(deepopt_fork.install(model, K, backend, OCB)), flush=True)
    mode = os.environ.get('KF_COMPILE_MODE') or None
    for b in model.blocks:
        b.compile(dynamic=False, mode=mode)
    if hasattr(model, 'mtp_block'):
        model.mtp_block.compile(dynamic=False, mode=mode)
    reels = MixedReels(a.reels, a.mix, c.seq, a.seed + 100003 * a.worker_id)   # PAIR: same stream on every GPU
    step = 0
    guard_restore = None
    if a.init and not ck:
        sd = torch.load(a.init, map_location='cpu', weights_only=False, mmap=True)
        missing, unexpected = model.load_state_dict(sd['model'], strict=False)
        if missing or unexpected:
            raise SystemExit(f'--init does not match the model: missing {missing[:4]} unexpected {unexpected[:4]}')
        print(json.dumps(dict(event='init', path=a.init, step_of_source=sd.get('step'))), flush=True)
        del sd
    if ck and PAIR:
        own = torch.load(f'{ck[-1]}.rank{RANK}.pt', map_location='cpu', weights_only=False, mmap=True)
        r0 = own if RANK == 0 else torch.load(f'{ck[-1]}.rank0.pt', map_location='cpu', weights_only=False, mmap=True)
        OIC.assert_fresh_cache(shadow)
        owner_meta = OIC.checkpoint_metadata(model, shadow, vars(c), dict(theta=c.rope_theta, theta_global=K.ROPE['theta_global'] or c.rope_theta))
        OIC.validate_checkpoint_pair(own, r0, RANK, owner_meta)
        msd = dict(r0['model']); msd.update(own['model'])
        missing, unexpected = model.load_state_dict(msd, strict=False)
        foreign = {n for n, p in model.named_parameters() if not shadow.owns(p)}
        if unexpected or set(missing) - foreign:
            raise SystemExit(f'pair resume: shard mismatch missing {sorted(set(missing) - foreign)[:4]} unexpected {unexpected[:4]}')
        om.load_state_dict(own['om']); oa.load_state_dict(r0['oa']); reels.load_state(r0['reels']); step = r0['step']
        guard_restore = r0.get('guard_state')
        del own, r0, msd
        groups = om.param_groups + oa.param_groups
        oa.param_groups[2]['weight_decay'] = a.flat_wd
    elif ck:
        sd = torch.load(ck[-1], map_location='cpu', weights_only=False, mmap=True)
        model.load_state_dict(sd['model']); om.load_state_dict(sd['om']); oa.load_state_dict(sd['oa']); reels.load_state(sd['reels']); step = sd['step']
        if os.environ.get('KF_REELS_RESEED'):   # rejoining from the other worker's checkpoint: keep its positions (skips that
            reels.rng = np.random.default_rng([reels.seed, step])   # much of this shard), but draw domains on this worker's own stream
            print(json.dumps(dict(event='reels_reseeded', seed=reels.seed, step=step)), flush=True)
        groups = om.param_groups + oa.param_groups
        oa.param_groups[2]['weight_decay'] = a.flat_wd   # the loaded optimizer state carries the old weight decay
    if PAIR:
        OIC.assert_fresh_cache(shadow)
        freed = shadow.release_foreign_masters()
        print(json.dumps(dict(event='pair_shard', rank=RANK, world=WORLD, owned_elems=shadow.load, freed_gib=round(freed / 2**30, 1))), flush=True)
    print(json.dumps(dict(event='opt_groups', base_lr=base, annealed=annealed, weight_decay=[g.get('weight_decay') for g in groups], anneal_to=a.anneal_to, anneal_start=a.anneal_start)), flush=True)
    os.makedirs(a.out, exist_ok=True)
    log = open(f'{a.out}/log.jsonl', 'a') if RANK == 0 else None
    def emit(d):
        if RANK:
            return
        d = dict(time=round(time.time(), 1), **d); log.write(json.dumps(d) + '\n'); log.flush(); print(json.dumps(d), flush=True)
    def observe_fa4(phase):
        nonlocal fa4_last_counts
        if fa4_last_counts is not None:
            counts = fa4_warm.cache_counts()
            if counts != fa4_last_counts:
                emit(dict(event='fa4_cache_growth', step=step, phase=phase,
                          before=fa4_last_counts, after=counts))
                fa4_last_counts = counts
    if fa4_warmup_report is not None:
        emit(dict(event='fa4_key_warmup', **fa4_warmup_report))
    emit(dict(event='start', step=step, args=vars(a), params=sum(p.numel() for p in model.parameters()),
              report=KF.parameter_report(c, 0, 0), pool=reels.tokens,
              **micro_schedule_metadata(micro_schedule, a.micro, a.accum, c.seq)))
    o17 = bool(a.outer_every and a.outer_overlap)
    sync18 = o17 and bool(os.environ.get('KF_SYNC18'))        # outer_sync18: local exchange dir + relay, detach / attach without a restart
    if sync18:
        from outer_sync18 import OuterSync18
        outer = OuterSync18(list(model.parameters()), [m.bias for m in moes], a.outer_dir, a.worker_id, a.num_workers, a.outer_every,
                            overlap=a.outer_overlap, emit=emit, nonce=os.environ.get('KF_ATTACH_NONCE', ''), theta_sha=os.environ.get('KF_ATTACH_SHA', ''),
                            grace=float(os.environ.get('KF_SYNC18_GRACE', '1800')), stale=float(os.environ.get('KF_SYNC18_STALE', '300')),
                            join=float(os.environ.get('KF_SYNC18_JOIN', '1800')),
                            lr=float(os.environ.get('KF_OUTER_LR', '0.7')), mom=float(os.environ.get('KF_OUTER_MOM', '0.9')))   # outer Nesterov step: steady-state gain lr / (1 - mom); both workers must use the same values
        emit(dict(event='outer_cfg', every=a.outer_every, overlap=a.outer_overlap, lr=outer.lr, mom=outer.mom, gain=round(outer.lr / (1 - outer.mom), 2)))
    elif o17:
        from outer_sync17 import OuterSync17
        outer = OuterSync17(list(model.parameters()), [m.bias for m in moes], a.outer_dir, a.worker_id, a.num_workers, a.outer_every,
                            overlap=a.outer_overlap, step=step, emit=emit, save_every=0 if a.no_save else a.save_every)
    else:
        outer = OuterSync(list(model.parameters()), [m.bias for m in moes], a.outer_dir, a.worker_id, a.num_workers, a.outer_every, step=step, emit=emit) if a.outer_every else None
    last = a.stop_step or a.steps
    t0, seen = time.time(), 0
    prof = None
    P0 = int(os.environ.get('KF_PROFILE_AT', '0') or 0)          # profile steps P0..P0+3 and print the top kernels
    # deepopt: DEEPOPT_PROFILE="start:steps:gpu|cpu,..." = several profiler windows (gpu = CUDA activity only, the GPU timeline
    # is not perturbed by CPU-op recording; cpu = CUDA + CPU ops). record_function phase annotations (dp_*) are emitted only
    # while a window is open. Profiling never changes the maths.
    import contextlib as _ctl
    DP_WINDOWS = []
    for _w in filter(None, os.environ.get('DEEPOPT_PROFILE', '').split(',')):
        _s, _n, _m = _w.split(':'); DP_WINDOWS.append((int(_s), int(_n), _m))
    dp_end = [None]
    def RF(name):
        return torch.profiler.record_function(name) if prof is not None else _ctl.nullcontext()
    _sync_orig = shadow.sync_working_copies
    def _sync_annot(*aa, **kk):
        with RF('dp_shadow_sync'):
            return _sync_orig(*aa, **kk)
    shadow.sync_working_copies = _sync_annot
    TIMING = int(os.environ.get('KF_TIMING_AT', '0') or 0)       # from this step on, synchronize and log data/fwd/bwd/optimizer seconds
    GUARD = float(os.environ.get('KF_GUARD', '0') or 0); ema_g, skipped = None, 0
    if guard_restore is not None:
        ema_g, skipped = guard_restore['ema_g'], guard_restore['skipped']
        emit(dict(event='guard_resumed', ema_g=ema_g, skipped=skipped))
    VAL = int(os.environ.get('KF_VAL_EVERY', '0') or 0)          # every VAL steps: held-out bits per byte per domain, forward only
    STRICT_VAL = os.environ.get('KF_STRICT_VAL') == '1'
    if STRICT_VAL and not VAL: raise RuntimeError('Strict validation requires KF_VAL_EVERY > 0')
    if VAL:                                                       # (eval_kf12's decision metric, on this worker's live weights)
        import eval_kf12 as E
        OIC.assert_modules({'eval_kf12': E})
        vtok = KF.load_tokenizer(os.environ.get('KF_VAL_TOK', 'tok17/bpe65536_r1.json')); vsegs = {}
        for f in sorted(glob.glob(os.environ.get('KF_VAL_DIR', 'tok/heldout') + '/*.jsonl')):
            texts = [json.loads(l)[:6000] for _, l in zip(range(int(os.environ.get('KF_VAL_DOCS', '150'))), open(f))]
            vsegs[os.path.basename(f)[:-6]] = ([(i, [K.EOT] + vtok.encode(t, add_special_tokens=False).ids[:E.SEQ - 2], 1) for i, t in enumerate(texts)],
                                               sum(len(t.encode()) for t in texts))
        if not vsegs or E.SEQ != c.seq:
            if STRICT_VAL: raise RuntimeError('Missing held-out files or sequence length mismatch')
            emit(dict(event='val_off', reason='no held-out files or sequence length mismatch')); VAL = 0
    checkpoint_writer = None
    if use_async_checkpoint:
        from async_checkpoint import AsyncCheckpointWriter
        checkpoint_writer = AsyncCheckpointWriter(outer_every=a.outer_every)
    def report_completed_checkpoint():
        result = checkpoint_writer.poll_result()
        if result is not None:
            emit(dict(event='checkpoint_complete', **result))
    PAIR_ASYNC = PAIR and os.environ.get('KF_PAIR_ASYNC_SAVE') == '1'
    pair_saver = [None]
    def _to_host(o):
        """Deep copy of a checkpoint payload with every tensor cloned to (pinned) host memory: training may go on at once."""
        if torch.is_tensor(o):
            t = o.detach()
            if t.is_cuda:
                h = torch.empty(t.shape, dtype=t.dtype, pin_memory=True) if t.is_contiguous() else None
                if h is None:
                    return t.cpu()
                h.copy_(t); return h
            return t.clone()
        if isinstance(o, dict):
            return {k: _to_host(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return type(o)(_to_host(v) for v in o)
        return o
    SKIP_FOREIGN = PAIR and os.environ.get('KF_SKIP_FOREIGN_MICROS') == '1'
    LOG_EVERY = max(1, int(os.environ.get('KF_LOG_EVERY', '10')))
    PIN = os.environ.get('KF_PIN_DATA') == '1'
    GCF = os.environ.get('KF_GC_FREEZE') == '1'
    if GCF:
        gc.collect(); gc.freeze(); gc.disable()
    emit(dict(event='fast_switches', pin_data=PIN, gc_freeze=GCF))
    HEALTH_EVERY = int(os.environ.get("EPIC_HEALTH_EVERY", "0"))
    health = None
    if HEALTH_EVERY:
        from health import Health
        OIC.assert_modules({'health': sys.modules['health']})
        health = Health(model, shadow, c, RANK, a.out, HEALTH_EVERY)
    live_start, initial_step = time.time(), step
    try:
        while step < (a.stop_step or a.steps):
            if GCF and step % 100 == 0 and step:
                gc.collect()
            if checkpoint_writer is not None:
                report_completed_checkpoint()
            if P0 and step == P0:
                acts = [torch.profiler.ProfilerActivity.CUDA] + ([torch.profiler.ProfilerActivity.CPU] if os.environ.get('KF_PROFILE_CPU', '1') == '1' else [])
                prof = torch.profiler.profile(activities=acts)              # KF_PROFILE_CPU=0: GPU kernels only (lighter)
                prof.__enter__()
            if prof is not None and step == P0 + int(os.environ.get('KF_PROFILE_STEPS', '4')):
                torch.cuda.synchronize(); prof.__exit__(None, None, None)
                ka = prof.key_averages()
                print(ka.table(sort_by='self_cuda_time_total', row_limit=70), flush=True)
                print(ka.table(sort_by='cuda_time_total', row_limit=40), flush=True)
                prof.export_chrome_trace(f'{a.out}/profile_trace.rank{RANK}.json'); prof = None   # PAIR: one file per rank
            if prof is not None and dp_end[0] is not None and step == dp_end[0][0]:
                torch.cuda.synchronize(); prof.__exit__(None, None, None)
                prof.export_chrome_trace(f'{a.out}/dp_trace_{dp_end[0][1]}.rank{RANK}.json'); prof = None; dp_end[0] = None
                emit(dict(event='deepopt_profile_written', step=step))
                t0, seen = time.time(), 0                     # the profiled steps are excluded from the tok_s windows
            for _s, _n, _m in DP_WINDOWS:
                if step == _s and prof is None:
                    acts = [torch.profiler.ProfilerActivity.CUDA] + ([torch.profiler.ProfilerActivity.CPU] if _m == 'cpu' else [])
                    torch.cuda.synchronize()
                    prof = torch.profiler.profile(activities=acts); prof.__enter__(); dp_end[0] = (_s + _n, f'{_m}{_s}')
            f = lr_factor(step, a.steps, a.warmup, 'wsd', 0, a.decay_steps); fa = anneal(step)
            for g, b, an in zip(groups, base, annealed):
                g['lr'] = b * f * (fa if an else 1.)
            if os.environ.get('KF_LR_DEBUG') and step % 10 == 0:
                print(json.dumps(dict(event='lr_debug', step=step, lr=[round(g['lr'], 8) for g in groups])), flush=True)
            data_digest = hashlib.sha256() if os.environ.get('KF_STEP_AUDIT') else None
            total = torch.zeros((), device='cuda')
            tm = TIMING and step >= TIMING
            if tm:
                torch.cuda.synchronize(); tp = dict(data=0., fwd=0., bwd=0.); t1 = time.perf_counter()
            local_micro = 0
            with shadow.on(train=True):
                for mi, micro_rows in enumerate(effective_micros):
                    if tm:
                        torch.cuda.synchronize(); ta = time.perf_counter()
                    if SKIP_FOREIGN and data_digest is None and owner_of[mi] != RANK:
                        reels.skip(micro_rows)
                        continue
                    rr = reels.next(micro_rows)
                    if data_digest is not None:
                        data_digest.update(rr.numpy().tobytes())
                    if PAIR and owner_of[mi] != RANK:              # PAIR: micro i belongs to GPU owner_of[i]
                        continue
                    if health is not None: health.set_probe(rr)
                    if TE:                                          # TE: quantise weights on the first local micro only
                        first_local = local_micro == 0
                        if first_local != (owner_of.index(RANK) == mi):
                            raise RuntimeError('TE first-local-micro protocol mismatch')
                        te_hook.FIRST_MICRO[0] = first_local
                    with RF('dp_data'):
                      if PIN:                                         # one pinned contiguous upload, no host sync
                        g_rr = (rr if rr.is_pinned() else rr.pin_memory()).cuda(non_blocking=True)
                        x, y = g_rr[:, :-1].contiguous(), g_rr[:, 1:].contiguous()
                        mk = masks_pinned(rr[:, :-1].numpy(), c)
                      else:
                        x, y = rr[:, :-1].cuda(non_blocking=True), rr[:, 1:].cuda(non_blocking=True)
                        mk = backend.masks_from_cpu(rr[:, :-1].numpy(), c)
                    if tm:
                        torch.cuda.synchronize(); tb = time.perf_counter(); tp['data'] += tb - ta
                    with shadow.micro(local_micro):
                        with RF(f'dp_fwd_m{micro_rows}'), torch.autocast('cuda', dtype=torch.bfloat16):
                            loss, aux = model(x, y, mk)
                        if tm:
                            torch.cuda.synchronize(); tc = time.perf_counter(); tp['fwd'] += tc - tb
                        if micro_schedule is None and not PAIR:
                            # Preserve the original arithmetic and rounding when unset.
                            (loss / a.accum + aux / a.accum).backward()
                            total += loss.detach() / a.accum
                        else:
                            # Both losses are microbatch means. The auxiliary f*P
                            # statistic itself remains micro-local, as in the baseline.
                            weight = micro_rows / global_rows
                            with RF(f'dp_bwd_m{micro_rows}'):
                                (loss * weight + aux * weight).backward()
                            total += loss.detach() * weight
                        if tm:
                            torch.cuda.synchronize(); tp['bwd'] += time.perf_counter() - tc
                    local_micro += 1
                if local_micro != owner_of.count(RANK):
                    raise RuntimeError('Local microbatches do not match the admitted fixed schedule')
            OIC.validate_step_data(step + 1, data_digest.hexdigest(), global_rows * c.seq)
            if tm:
                torch.cuda.synchronize(); tp['shadow_total'] = time.perf_counter() - t1; td = time.perf_counter()
            if PAIR:                                # sum gradients over the GPUs (owners), then the same norm / coefficient
                with RF('dp_reduce'):
                    shadow.reduce_grads(); dist.all_reduce(total, op=dist.ReduceOp.SUM)
                with RF('dp_gnorm'):
                    gn = shadow.grad_norm()
                    gnf = float(gn); clipc = min(1.0, 1.0 / (gnf + 1e-6)) if math.isfinite(gnf) else 1.0
                if not OPT17 and clipc < 1.0:
                    torch._foreach_mul_([p.grad for p in model.parameters() if p.grad is not None and shadow.owns(p)], clipc)
            elif OPT17:                               # same norm and coefficient as clip_grad_norm_, without its x1.0 pass over
                grads = [p.grad for p in model.parameters() if p.grad is not None]          # every gradient when nothing is clipped
                gn = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
                gnf = float(gn); clipc = min(1.0, 1.0 / (gnf + 1e-6)) if math.isfinite(gnf) else 1.0
            else:
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                gnf = float(gn)
            lossf = float(total)
            health_due = health is not None and health.due(step + 1, step + 1 == last)
            if health_due: health.before_update()
            # spike guard (KF_GUARD=k, off when unset): a non-finite loss/grad, or a gradient norm above k x its EMA (and
            # above 0.5), skips this update: the clipped step would still be k x larger than usual and the data batch is
            # consumed either way. Five skipped steps in a row stop the run instead of letting it drift.
            skip = not (math.isfinite(lossf) and math.isfinite(gnf))
            if GUARD and ema_g is not None and step >= 100 and gnf > max(GUARD * ema_g, 0.5):
                skip = True
            if skip and os.environ.get("EPIC_STRICT") == "1":
                emit(dict(event="strict_abort", step=step, loss=lossf, gnorm=gnf))
                raise RuntimeError("Candidate rejected: nonfinite or spike update")
            if skip:
                om.zero_grad(set_to_none=True); oa.zero_grad(set_to_none=True); backend.clear_head_cache(); skipped += 1
                shadow.step_skipped()
                emit(dict(event='step_skipped', step=step, loss=round(lossf, 4), gnorm=round(gnf, 3), gnorm_ema=round(ema_g or 0., 3), consecutive=skipped))
                if skipped >= 5:
                    raise SystemExit('5 skipped steps in a row: training diverged')
            else:
                skipped = 0
                with RF('dp_opt_muon'):
                  if OPT17:
                    if clipc < 1.0:                 # NorMuon17 scales its own gradients; the AdamW groups are scaled here
                        torch._foreach_mul_([p.grad for g in oa.param_groups for p in g['params'] if p.grad is not None], clipc)
                    om.step(clip=clipc)
                  else:
                    om.step()
                with RF('dp_opt_adamw'):
                    oa.step(); backend.clear_head_cache()
                    om.zero_grad(set_to_none=True); oa.zero_grad(set_to_none=True)
                ema_g = gnf if ema_g is None else 0.98 * ema_g + 0.02 * gnf
                if PAIR:
                    shadow.stepped()
            if tm:
                torch.cuda.synchronize(); tp['opt'] = time.perf_counter() - td
                emit(dict(event='timing', step=step, **{k: round(v, 4) for k, v in tp.items()}))
            with torch.no_grad(), RF('dp_bias'):
                loads = torch.stack([m.load for m in moes])
                if PAIR:                                # every GPU applies the same balancing update from the global load
                    dist.all_reduce(loads, op=dist.ReduceOp.SUM)
                    for m, l in zip(moes, loads):
                        m.load.copy_(l)
                for m in moes:
                    m.bias.add_(a.router_bias_lr * torch.sign(m.load.mean() - m.load)); m.bias.sub_(m.bias.mean()); m.load.zero_()
            step += 1; seen += global_rows * c.seq              # PAIR: tokens of the whole pod (tok_s / WORLD = per GPU)
            observe_fa4('train_update')
            if os.environ.get('KF_STEP_AUDIT'):
                emit(dict(event='step_audit', step=step, loss_full=lossf, gnorm_full=gnf, skipped=skip,
                          tokens=global_rows*c.seq, data_sha256=data_digest.hexdigest()))
            attach = outer.poll(step) if sync18 and not a.no_save else ''     # the peer (re)started and asks for a fresh outer loop
            if attach:
                outer.prepare_attach(step)                           # then: checkpoint below, new loop from exactly these weights
            elif o17:
                (outer.close if step == last else outer.step)(step)
            elif outer and step % a.outer_every == 0:
                outer.sync(step)
            if step % LOG_EVERY == 0 or step == 1 or step == last:
                epic_memory_diag.record(a.out, step, RANK)
                torch.cuda.synchronize(); dt = time.time() - t0
                cvs = loads.std(1) / loads.mean(1); cv = cvs.max().item()
                frac = loads / loads.mean(1, keepdim=True)              # expert load relative to its layer's mean, this optimizer step
                bal = dict(router_cv=round(cv, 3), cv_mean=round(cvs.mean().item(), 3), cv_layers=[round(x, 3) for x in cvs.tolist()],
                           load_min=round(frac.min().item(), 3), load_max=round(frac.max().item(), 3), dead=int((frac < 0.1).sum().item()))
                if getattr(model, 'last_mtp', None) is not None:
                    bal['mtp'] = round(model.last_mtp.item(), 4); bal['main'] = round(total.item() - model.lam * model.last_mtp.item(), 4)
                emit(dict(step=step, loss=round(lossf, 4), gnorm=round(gnf, 3), gnorm_ema=round(ema_g or 0., 3), lr=round(groups[0]['lr'], 7), tok_s=round(seen / dt), **bal,
                          peak_gib=round(torch.cuda.max_memory_reserved() / 2**30, 1), alloc_retries=torch.cuda.memory_stats().get('num_alloc_retries', 0),
                          epochs=reels.epochs()))
                t0, seen = time.time(), 0
            if health_due:
                th = time.time()
                emit(health.after_update(step, groups[0]["lr"]))
            if VAL and (step % VAL == 0 or (STRICT_VAL and step == last)):
                try:                                                  # any failure turns the check off; it must never stop training
                    tv = time.time()
                    # valfix 2026-12-01: eval_kf12.logprobs is @torch.inference_mode(), but the fused attention (deepopt_attn.FusedPostProjAttn,
                    # extreme_v2 / extreme_ops in v3) runs FA4 under torch.enable_grad() on detached leaves; inside inference mode those leaves are
                    # inference tensors -> "Inference tensors cannot be saved for backward". Run the undecorated function under no_grad instead:
                    # same forward, no autograd graph kept, no inference tensors (so no cache can leak them into training), and every MoE
                    # load.add_ is guarded by torch.is_grad_enabled() -> the router-bias balancing is untouched. KF_VAL_INFERENCE_MODE=1 = old path.
                    _lp = E.logprobs if os.environ.get('KF_VAL_INFERENCE_MODE') == '1' else getattr(E.logprobs, '__wrapped__', E.logprobs)
                    with shadow.on(), torch.no_grad():
                        bpb = {d: round(float(-_lp(model, c, sg).sum() / math.log(2) / nb), 4) for d, (sg, nb) in vsegs.items()}
                    torch.cuda.synchronize()
                    emit(dict(event='val', step=step, bpb=bpb, mean=round(sum(bpb.values()) / len(bpb), 4), seconds=round(time.time() - tv, 1)))
                    observe_fa4('validation')
                    t0 += time.time() - tv                            # keep tok_s a training-only rate
                except Exception as e:
                    emit(dict(event='val_error', step=step, error=f'{type(e).__name__}: {e}'[:300]))
                    if STRICT_VAL: raise
                    VAL = 0
            if PAIR and not a.no_save and (step % a.save_every == 0 or step == (a.stop_step or a.steps)):
                base_p = f'{a.out}/step_{step:07d}.pt'
                shard = dict(model=shadow.owned_state(model), om=om.state_dict(), step=step, rank=RANK, world=WORLD, guard_state=dict(ema_g=ema_g, skipped=skipped),
                             owner={n: shadow.owner.get(id(p), WORLD) for n, p in model.named_parameters()},
                             cfg=vars(c) if hasattr(c, '__dict__') else None, rope=dict(theta=c.rope_theta, theta_global=K.ROPE['theta_global'] or c.rope_theta))
                if RANK == 0:
                    shard.update(oa=oa.state_dict(), reels=reels.state())
                if PAIR_ASYNC:                      # snapshot to host RAM now, write to disk in a background thread
                    tsv = time.time()
                    if pair_saver[0] is not None:
                        pair_saver[0].join()          # at most one write in flight
                    torch.cuda.synchronize()
                    host = _to_host(shard); del shard
                    def _write(h=host, path=f'{base_p}.rank{RANK}.pt', st=step):
                        t_w = time.time(); torch.save(h, path + '.tmp'); os.replace(path + '.tmp', path)
                        print(json.dumps(dict(event='checkpoint_shard_written', rank=RANK, step=st, seconds=round(time.time() - t_w, 1))), flush=True)
                    import threading
                    pair_saver[0] = threading.Thread(target=_write, daemon=False); pair_saver[0].start()
                    emit(dict(event='checkpoint_shards_staged', step=step, path=base_p, world=WORLD, stall_seconds=round(time.time() - tsv, 2)))
                else:
                    tsv = time.time()
                    torch.save(shard, f'{base_p}.rank{RANK}.pt.tmp'); os.replace(f'{base_p}.rank{RANK}.pt.tmp', f'{base_p}.rank{RANK}.pt')
                    del shard
                    dist.barrier()
                    emit(dict(event='checkpoint_shards', step=step, path=base_p, world=WORLD, stall_seconds=round(time.time() - tsv, 2)))
            elif not a.no_save and (step % a.save_every == 0 or step == (a.stop_step or a.steps) or attach):
                if checkpoint_writer is None:
                    torch.save(dict(model=model.state_dict(), om=om.state_dict(), oa=oa.state_dict(), reels=reels.state(), step=step, cfg=vars(c) if hasattr(c, '__dict__') else None), f'{a.out}/step_{step:07d}.pt.tmp')
                    os.replace(f'{a.out}/step_{step:07d}.pt.tmp', f'{a.out}/step_{step:07d}.pt')
                else:
                    payload = dict(model=model.state_dict(), om=om.state_dict(), oa=oa.state_dict(), reels=reels.state(), step=step, cfg=vars(c) if hasattr(c, '__dict__') else None)
                    staged = checkpoint_writer.submit(payload, f'{a.out}/step_{step:07d}.pt', shadow_active=False)
                    del payload
                    emit(dict(event='checkpoint_staged', step=step, **staged))
                if attach:
                    outer.reattach(step, attach, f'step_{step:07d}.pt')
                if o17 and not sync18 and outer.pending is not None and outer.pending['step'] == step:
                    open(f'{a.out}/step_{step:07d}.pt.outer17', 'w').write('round started; resume needs its outer state\n')
        if os.environ.get('KF_SAVE_FINAL_CANDIDATE') == '1':
            # Deliberately outside all throughput windows; this snapshot is not
            # promoted to production unless the paired quality gate passes.
            candidate_path = f'{a.out}/candidate_step_{step:07d}.pt'
            if os.path.exists(candidate_path) or os.path.exists(candidate_path + '.tmp'):
                raise RuntimeError('Refusing to overwrite an existing candidate snapshot')
            if checkpoint_writer is None:
                torch.save(dict(model=model.state_dict(), om=om.state_dict(), oa=oa.state_dict(),
                                reels=reels.state(), step=step, cfg=vars(c)), candidate_path + '.tmp')
                os.replace(candidate_path + '.tmp', candidate_path)
            else:
                payload = dict(model=model.state_dict(), om=om.state_dict(), oa=oa.state_dict(),
                               reels=reels.state(), step=step, cfg=vars(c))
                staged = checkpoint_writer.submit(payload, candidate_path, exclusive=True, verify=True, shadow_active=False)
                del payload
                emit(dict(event='checkpoint_staged', step=step, **staged))
                checkpoint_writer.wait()
                report_completed_checkpoint()
            emit(dict(event='candidate_snapshot', step=step, path=candidate_path))
    finally:
        if checkpoint_writer is not None:
            checkpoint_writer.close()
    if checkpoint_writer is not None:
        report_completed_checkpoint()
    if PAIR and pair_saver[0] is not None:
        pair_saver[0].join()                        # the last shard is on disk before the run reports done
    emit(dict(event='done', step=step, wall_seconds=time.time()-live_start, wall_tokens=(step-initial_step)*global_rows*c.seq, wall_tok_s=(step-initial_step)*global_rows*c.seq/max(time.time()-live_start,1e-9)))
    if PAIR:
        dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__':
    main()


