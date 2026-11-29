#!/usr/bin/env python3
"""[arch copy: pretrain_next/arch/code/train_text13_arch.py, diff in arch/patches/train_text13_arch.diff]
  A1 KF_MON_EVERY=N: stability monitors every N steps (event "mon"): weight RMS per parameter class and layer, embedding row
     norms (incl. special / reserved rows), norm-gain abs-max, router row norms and bias range per MoE layer, value-residual lambda,
     and on a held-out batch: residual-stream RMS per block, max |pre-softcap logit|, mean logsumexp (z), max attention logit per layer.
  A2 norm control (all off by default; each one is a decoupled decay applied after the optimizer step):
     KF_EMB_WD (tied embedding, AdamW decoupled), KF_ROUTER_WD (router, AdamW decoupled), KF_GAIN_WD (RMSNorm gains decay toward
     their init value, not toward 0), KF_LAM_CLAMP=1 (value-residual lambda clamped to [0, 1]), KF_MUON_WD (NorMuon wd, default 0.1).
  A4 KF_DECAY_FLOOR=f, KF_DECAY_SHAPE=linear|sqrt: WSD decay to f x peak (default 0.1) with a linear or 1-sqrt shape.
  A3 KF_BIAS_LR_FIRST=x: router-bias step multiplier for the first MoE layer (the layer whose load CV rose 0.15 -> 0.34 in the 7B).
Text-only 500M MoE for v13: knowledge-first data, NorMuon with cautious decay, two DiLoCo workers, even expert load.

Uses the proven pieces: FA4 attention, fused CE, Muon on trunk matrices, bf16 shadow weights, router-bias balancing.
Stages: run `--stop-step` for the stable phase, then `--resume` with a higher-quality --mix for the decay phase.
Refuses to start beside another CUDA client unless --share-gpu is given; never overwrites a run without --resume.

pretrain_next changes (everything else is train_text13.py unchanged; see ../patches/train_text13_next.diff):
  1. cfg key `rope_theta_global`: RoPE base of the global layers, fixed from step 0 (K.ROPE), so long context needs no
     RoPE change after pretraining (the x24q ABF/YaRN tests cost MMLU ~3 / GSM8K ~9). Local layers keep `rope_theta`.
  2. log `special_norm`: L2 norm of the chat rows (EOT 0, user 4, assistant 5, system 6, END 9) next to the median of
     never-used reserved rows, so an untrained END row (the x24q fault: END norm 2.62 = reserved norm) is visible in the log.
  3. held-out BPB runs at the training sequence length instead of switching itself off when seq != 4096.
  4. every checkpoint gets a `.meta.json` sidecar (stage, step, cfg, mix, code md5) and a line in <out>/ckpt_index.jsonl;
     checks/ckpt_registry.py adds the sha256 and the registry entry.
  6. KF_CKPT_LAYERS=N: activation recompute of the first N blocks (already in K.Model.forward, unused by train_text13);
     the 23B study (reports/moe23b) found full-depth 14B+ does not fit at micro 16 without selective recompute.
  5. preflight (KF_REQUIRE_CHAT, default on when the mix has a chat domain): the chat domains must contain the role and
     END ids, plain-text domains must not (a literal "<|eot|>" in web text encodes to id 0 and cuts the document).
"""
import argparse, math, glob, hashlib, json, os, subprocess, sys, time
import numpy as np, torch
import keyframe_train_take5_v4 as K
import kf12_model as KF
from kf12_reels_next import MixedReels

CHAT_IDS = (0, 4, 5, 6, 9)                     # eot, user, assistant, system, end (chat_format.py, kind saga7b)
CHAT_PREFIXES = ('chat', 'ifsyn', 'kqa_chat')  # domains rendered with the chat template (recipe/recipe_next.json)


def preflight_chat(reels, mix, emit, sample_bytes=64 << 20):
    """Chat domains must carry 4/5/6/9; plain-text domains must not carry 4/5/6/9 at all (they never should)."""
    names = [x.split('=')[0] for x in mix.split(',') if x]
    chat = [n for n in names if n.startswith(CHAT_PREFIXES)]
    if not chat:
        return
    bad = []
    for n in names:
        files = sorted(glob.glob(f'{reels}/{n}/*.u16'))[:4]
        cnt = np.zeros(16, dtype=np.int64)
        for f in files:
            a = np.memmap(f, dtype=np.uint16, mode='r')[: sample_bytes // 2]
            cnt += np.bincount(a[a < 16], minlength=16)[:16]
        if n in chat and min(cnt[4], cnt[5], cnt[9]) == 0:
            bad.append(f'{n}: chat domain without user/assistant/END ids {cnt[[4, 5, 6, 9]].tolist()}')
        if n not in chat and cnt[[4, 5, 6, 9]].sum() > 0:
            bad.append(f'{n}: plain-text domain contains chat control ids {cnt[[4, 5, 6, 9]].tolist()}')
    emit(dict(event='preflight_chat', chat_domains=chat, problems=bad))
    if bad:
        raise SystemExit('preflight_chat failed: ' + '; '.join(bad[:6]))
from kf13_opt import NorMuon
from outer_sync import OuterSync
from omni_lr_schedule import lr_factor
import keyframe_extreme_backend as backend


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
    for part in filter(None, a.fp8.split(',')):
        if part not in K.FP8:
            raise SystemExit(f'unknown --fp8 part {part}')
        K.FP8[part] = True
    ck = sorted(glob.glob(f'{a.out}/step_*.pt'))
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
    if not a.share_gpu and clients():
        print(json.dumps(dict(event='gpu_busy'))); raise SystemExit(75)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch._dynamo.config.recompile_limit = 64
    backend.configure_performance(True); backend.enable_fa4()
    KF.compile_muon()
    c = K.Cfg()
    cfg_raw = json.load(open(a.cfg))
    for k, v in cfg_raw.items():
        if k != 'rope_theta_global':
            setattr(c, k, v)
    # (1) global-layer RoPE base, set before the model builds its non-persistent rope buffers; local layers keep rope_theta
    K.ROPE['theta_global'] = float(cfg_raw.get('rope_theta_global', 0) or 0)
    if os.environ.get('KF_MTP'):                # multi-token prediction, depth 1, loss weight KF_MTP (mtp17.py)
        from mtp17 import MTPModel
        model = MTPModel(c, lam=float(os.environ['KF_MTP']))
    elif os.environ.get('KF_ARCH'):             # architecture candidates under A/B (arch17.py): gdn, mhc, gdn+mhc
        import arch17
        model = arch17.build(c, os.environ['KF_ARCH'])
    else:
        model = KF.Model12(c)
    model.init_weights(a.seed); model = model.cuda()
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
    mode = os.environ.get('KF_COMPILE_MODE') or None
    for b in model.blocks:
        b.compile(dynamic=False, mode=mode)
    if hasattr(model, 'mtp_block'):
        model.mtp_block.compile(dynamic=False, mode=mode)
    moes = [b.ffn for b in model.blocks if b.is_moe]
    muon, router, flat = [], [], []
    for n, p in model.named_parameters():
        if n.startswith(('emb', 'head')):
            continue
        (router if n.endswith('router') else muon if p.dim() >= 2 and not getattr(p, 'adamw', False) else flat).append(p)
    OPT17 = os.environ.get('KF_OPT17', '')      # 1: fused NorMuon update (kf17_opt, same math); 2: also Newton-Schulz with the
    if OPT17:                                   # scalings folded into the GEMMs (half the NS time, closer to the fp32 iteration)
        from kf17_opt import NorMuon17, newton_schulz17
        om = NorMuon17(muon, lr=a.lr, orthogonalize=newton_schulz17 if OPT17 == '2' else K.newton_schulz)
    else:
        om = NorMuon(muon, lr=a.lr, orthogonalize=K.newton_schulz)
    oa = torch.optim.AdamW([dict(params=[model.emb.base.weight], lr=a.emb_lr, weight_decay=0.), dict(params=router, lr=a.lr * .1, weight_decay=0.),
                            dict(params=flat, lr=a.flat_lr or a.lr, weight_decay=a.flat_wd)], betas=(.9, .95), eps=1e-10, fused=True)
    MUON_WD = os.environ.get('KF_MUON_WD')
    if MUON_WD is not None:
        for g in om.param_groups:
            g['wd'] = float(MUON_WD)
    EMB_WD, ROUTER_WD = float(os.environ.get('KF_EMB_WD', '0') or 0), float(os.environ.get('KF_ROUTER_WD', '0') or 0)
    oa.param_groups[0]['weight_decay'] = EMB_WD; oa.param_groups[1]['weight_decay'] = ROUTER_WD      # (A2) AdamW decoupled: p -= lr*wd*p
    GAIN_WD = float(os.environ.get('KF_GAIN_WD', '0') or 0)
    gains = [(n, p) for n, p in model.named_parameters() if p.dim() == 1 and n.endswith('.weight') and not n.startswith(('emb', 'head'))]
    gain0 = {n: p.detach().clone() for n, p in gains}           # decay target = init value (1, 1/sqrt(l) for n1/n2, 0.1 final norm)
    LAM_CLAMP = os.environ.get('KF_LAM_CLAMP', '') == '1'
    lams = [p for n, p in model.named_parameters() if n.endswith('attn.lam')]
    BIAS_FIRST = float(os.environ.get('KF_BIAS_LR_FIRST', '1') or 1)
    MON = int(os.environ.get('KF_MON_EVERY', '0') or 0)
    DECAY_FLOOR = float(os.environ['KF_DECAY_FLOOR']) if os.environ.get('KF_DECAY_FLOOR') else None   # (A4) default 0.1 (lr_factor)
    DECAY_SHAPE = os.environ.get('KF_DECAY_SHAPE', 'linear')                                         # linear | sqrt (1 - sqrt(progress))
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
    shadow = K.Shadow(model)
    reels = MixedReels(a.reels, a.mix, c.seq, a.seed + 100003 * a.worker_id)
    step = 0
    if a.init and not ck:
        sd = torch.load(a.init, map_location='cpu', weights_only=False, mmap=True)
        missing, unexpected = model.load_state_dict(sd['model'], strict=False)
        if missing or unexpected:
            raise SystemExit(f'--init does not match the model: missing {missing[:4]} unexpected {unexpected[:4]}')
        print(json.dumps(dict(event='init', path=a.init, step_of_source=sd.get('step'))), flush=True)
        del sd
    if ck:
        sd = torch.load(ck[-1], map_location='cpu', weights_only=False, mmap=True)
        model.load_state_dict(sd['model']); om.load_state_dict(sd['om']); oa.load_state_dict(sd['oa']); reels.load_state(sd['reels']); step = sd['step']
        if os.environ.get('KF_REELS_RESEED'):   # rejoining from the other worker's checkpoint: keep its positions (skips that
            reels.rng = np.random.default_rng([reels.seed, step])   # much of this shard), but draw domains on this worker's own stream
            print(json.dumps(dict(event='reels_reseeded', seed=reels.seed, step=step)), flush=True)
        groups = om.param_groups + oa.param_groups
        oa.param_groups[2]['weight_decay'] = a.flat_wd   # the loaded optimizer state carries the old weight decay
        oa.param_groups[0]['weight_decay'] = EMB_WD; oa.param_groups[1]['weight_decay'] = ROUTER_WD
        if MUON_WD is not None:
            for g in om.param_groups:
                g['wd'] = float(MUON_WD)
    print(json.dumps(dict(event='opt_groups', base_lr=base, annealed=annealed, weight_decay=[g.get('weight_decay') for g in groups], anneal_to=a.anneal_to, anneal_start=a.anneal_start)), flush=True)
    os.makedirs(a.out, exist_ok=True)
    log = open(f'{a.out}/log.jsonl', 'a')
    def emit(d):
        d = dict(time=round(time.time(), 1), **d); log.write(json.dumps(d) + '\n'); log.flush(); print(json.dumps(d), flush=True)
    emit(dict(event='start', step=step, args=vars(a), params=sum(p.numel() for p in model.parameters()), report=KF.parameter_report(c, 0, 0), pool=reels.tokens,
              seq=c.seq, rope_theta=c.rope_theta, rope_theta_global=K.ROPE['theta_global'] or c.rope_theta, stage=os.environ.get('KF_STAGE', '')))
    if os.environ.get('KF_REQUIRE_CHAT', '1') != '0':                        # (5)
        preflight_chat(a.reels, a.mix, emit)
    TRACK = [int(x) for x in os.environ.get('KF_TRACK_IDS', ','.join(map(str, CHAT_IDS))).split(',') if x]
    RESERVED = torch.arange(10, 32)            # <|reserved_1..22|> (tok17): never used by any template or corpus -> init-norm reference
    def special_norms():                       # (2)
        with torch.no_grad():
            w = model.emb.base.weight
            n = w[TRACK].float().norm(dim=1).tolist(); r = w[RESERVED.to(w.device)].float().norm(dim=1).median().item()
        return dict(zip(map(str, TRACK), [round(x, 3) for x in n]), reserved_median=round(r, 3))
    def monitors(step):                        # (A1) everything here is forward-only on live (shadow) weights
        out = dict(event='mon', step=step)
        with torch.no_grad():
            cls = {}
            for n, p in model.named_parameters():
                if p.dim() < 2 or n.startswith(('emb', 'head')):
                    continue
                key = n.split('.', 2)[-1]                                  # e.g. attn.wqg.weight, ffn.w13, ffn.router
                cls.setdefault(key, []).append(float(p.float().pow(2).mean().sqrt()))
            out['w_rms'] = {k: [round(min(v), 5), round(sum(v) / len(v), 5), round(max(v), 5)] for k, v in cls.items()}   # min / mean / max over layers
            out['wo_rms_layers'] = [round(float(b.attn.wo.weight.float().pow(2).mean().sqrt()), 4) for b in model.blocks]
            E_ = model.emb.base.weight.float(); rn = E_.norm(dim=1)
            out['emb'] = dict(p50=round(float(rn.median()), 3), p99=round(float(torch.quantile(rn[::7], .99)), 3), max=round(float(rn.max()), 3),
                              reserved=round(float(rn[10:32].median()), 3), eot=round(float(rn[0]), 3))
            gm = {}
            for n, p in gains:
                key = n.split('.', 2)[-1] if n.startswith('blocks') else n
                gm[key] = max(gm.get(key, 0.), float(p.abs().max()))
            out['gain_absmax'] = {k: round(v, 3) for k, v in gm.items()}
            out['router_norm'] = [round(float(m.router.float().norm(dim=1).mean()), 3) for m in moes]
            out['bias_range'] = [round(float(m.bias.max() - m.bias.min()), 4) for m in moes]
            if lams:
                out['lam'] = [round(float(p), 3) for p in lams]
            if vsegs_mon is not None:
                import torch.nn.functional as F_
                acts, amax = [], []
                with shadow.on(), torch.autocast('cuda', dtype=torch.bfloat16):
                    x0 = vsegs_mon.cuda(); mk = backend.masks_from_cpu(vsegs_mon.numpy(), c)
                    xx = model.emb(x0); v1 = None
                    for b in model.blocks:                        # eager b.forward: no compiled-graph hooks, no recompiles
                        xin = b.n1(xx)[:, :512]
                        B_, T_ = xin.shape[:2]; nh, nkv, hd = c.n_head, c.n_kv, c.head_dim
                        q = F_.linear(xin, b.attn.wqg.weight)[..., :nh * hd].reshape(B_, T_, nh, hd)
                        k = F_.linear(xin, b.attn.wkv.weight)[..., :nkv * hd].reshape(B_, T_, nkv, hd)
                        q, k = b.attn.qn(q).float(), b.attn.kn(k).float().repeat_interleave(nh // nkv, dim=2)
                        amax.append(round(float((torch.einsum('bqhd,bkhd->bhqk', q, k) / math.sqrt(hd)).abs().max()), 2))
                        xx, v1, _ = b.forward(xx, *model._rope(b), mk[1] if b.is_global else mk[0], v1)
                        acts.append(round(float(xx.float().pow(2).mean().sqrt()), 3))
                    hh = model.norm(xx).reshape(-1, c.d)[:8192].float()
                lg = hh @ model.head.weight.float().T
                out['logit_absmax'] = round(float(lg.abs().max()), 2)
                out['logit_lse_mean'] = round(float(torch.logsumexp(lg, -1).mean()), 3)
                out['act_rms'] = acts; out['attn_logit_absmax'] = amax
        return out
    code_md5 = {os.path.basename(f): hashlib.md5(open(f, 'rb').read()).hexdigest()
                for f in (__file__, KF.__file__, K.__file__, sys.modules[MixedReels.__module__].__file__)}
    mix_sha = hashlib.sha256(a.mix.encode()).hexdigest()[:16]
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
    TIMING = int(os.environ.get('KF_TIMING_AT', '0') or 0)       # from this step on, synchronize and log data/fwd/bwd/optimizer seconds
    GUARD = float(os.environ.get('KF_GUARD', '0') or 0); ema_g, skipped = None, 0
    CKL = int(os.environ.get('KF_CKPT_LAYERS', '0') or 0)       # (6) recompute the first N blocks (K.Model.forward ckpt_layers)
    VAL = int(os.environ.get('KF_VAL_EVERY', '0') or 0)          # every VAL steps: held-out bits per byte per domain, forward only
    if VAL:                                                       # (eval_kf12's decision metric, on this worker's live weights)
        import eval_kf12 as E
        vtok = KF.load_tokenizer(os.environ.get('KF_VAL_TOK', 'tok17/bpe65536_r1.json')); vsegs = {}
        for f in sorted(glob.glob(os.environ.get('KF_VAL_DIR', 'tok/heldout') + '/*.jsonl')):
            texts = [json.loads(l)[:6000] for _, l in zip(range(int(os.environ.get('KF_VAL_DOCS', '150'))), open(f))]
            vsegs[os.path.basename(f)[:-6]] = ([(i, [K.EOT] + vtok.encode(t, add_special_tokens=False).ids[:E.SEQ - 2], 1) for i, t in enumerate(texts)],
                                               sum(len(t.encode()) for t in texts))
        E.SEQ = c.seq                          # (3) pack rows at the training length (was: switch val off); the segments above
                                               # are still cut at 4094 tokens, so BPB stays comparable with the 4k runs
        if not vsegs:
            emit(dict(event='val_off', reason='no held-out files')); VAL = 0
    vsegs_mon = None
    if MON:                                                       # (A1) one fixed held-out batch: 4 rows x seq from the val files
        try:
            vt_ = KF.load_tokenizer(os.environ.get('KF_VAL_TOK', 'tok17/bpe65536_r1.json')); ids_ = []
            for f in sorted(glob.glob(os.environ.get('KF_VAL_DIR', 'tok/heldout') + '/*.jsonl')):
                for _, l in zip(range(40), open(f)):
                    ids_ += [K.EOT] + vt_.encode(json.loads(l)[:6000], add_special_tokens=False).ids
            n_ = 4 * c.seq
            vsegs_mon = torch.tensor(np.asarray(ids_[:n_], dtype=np.int64)).view(4, c.seq)
        except Exception as e:
            print(json.dumps(dict(event='mon_batch_error', error=str(e)[:200])), flush=True)
    while step < (a.stop_step or a.steps):
        if P0 and step == P0:
            prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
            prof.__enter__()
        if prof is not None and step == P0 + 4:
            torch.cuda.synchronize(); prof.__exit__(None, None, None)
            ka = prof.key_averages()
            print(ka.table(sort_by='self_cuda_time_total', row_limit=70), flush=True)
            print(ka.table(sort_by='cuda_time_total', row_limit=40), flush=True)
            prof.export_chrome_trace(f'{a.out}/profile_trace.json'); prof = None
        f = lr_factor(step, a.steps, a.warmup, 'wsd', 0, a.decay_steps); fa = anneal(step)
        if DECAY_FLOOR is not None or DECAY_SHAPE != 'linear':      # (A4) decay to another floor and/or 1-sqrt shape (same start step)
            fl = 0.1 if DECAY_FLOOR is None else DECAY_FLOOR
            warm = min(1., (step + 1) / max(1, a.warmup))
            u = min(1., max(0., (a.steps - step) / a.decay_steps)) if a.decay_steps else 1.       # 1 at decay start -> 0 at the end
            shape = u if DECAY_SHAPE == 'linear' else 1. - math.sqrt(1. - u)
            f = warm * (fl + (1. - fl) * shape)
        for g, b, an in zip(groups, base, annealed):
            g['lr'] = b * f * (fa if an else 1.)
        if os.environ.get('KF_LR_DEBUG') and step % 10 == 0:
            print(json.dumps(dict(event='lr_debug', step=step, lr=[round(g['lr'], 8) for g in groups])), flush=True)
        total = torch.zeros((), device='cuda')
        tm = TIMING and step >= TIMING
        if tm:
            torch.cuda.synchronize(); tp = dict(data=0., fwd=0., bwd=0.); t1 = time.perf_counter()
        with shadow.on(train=True):
            for _ in range(a.accum):
                if tm:
                    torch.cuda.synchronize(); ta = time.perf_counter()
                rr = reels.next(a.micro)
                x, y = rr[:, :-1].cuda(non_blocking=True), rr[:, 1:].cuda(non_blocking=True)
                mk = backend.masks_from_cpu(rr[:, :-1].numpy(), c)
                if tm:
                    torch.cuda.synchronize(); tb = time.perf_counter(); tp['data'] += tb - ta
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss, aux = model(x, y, mk, ckpt_layers=CKL) if CKL else model(x, y, mk)   # (6)
                if tm:
                    torch.cuda.synchronize(); tc = time.perf_counter(); tp['fwd'] += tc - tb
                (loss / a.accum + aux / a.accum).backward()
                total += loss.detach() / a.accum
                if tm:
                    torch.cuda.synchronize(); tp['bwd'] += time.perf_counter() - tc
        if tm:
            torch.cuda.synchronize(); tp['shadow_total'] = time.perf_counter() - t1; td = time.perf_counter()
        if OPT17:                               # same norm and coefficient as clip_grad_norm_, without its x1.0 pass over
            grads = [p.grad for p in model.parameters() if p.grad is not None]          # every gradient when nothing is clipped
            gn = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
            gnf = float(gn); clipc = min(1.0, 1.0 / (gnf + 1e-6)) if math.isfinite(gnf) else 1.0
        else:
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            gnf = float(gn)
        lossf = float(total)
        # spike guard (KF_GUARD=k, off when unset): a non-finite loss/grad, or a gradient norm above k x its EMA (and
        # above 0.5), skips this update: the clipped step would still be k x larger than usual and the data batch is
        # consumed either way. Five skipped steps in a row stop the run instead of letting it drift.
        skip = not (math.isfinite(lossf) and math.isfinite(gnf))
        if GUARD and ema_g is not None and step >= 100 and gnf > max(GUARD * ema_g, 0.5):
            skip = True
        if skip:
            om.zero_grad(set_to_none=True); oa.zero_grad(set_to_none=True); backend.clear_head_cache(); skipped += 1
            emit(dict(event='step_skipped', step=step, loss=round(lossf, 4), gnorm=round(gnf, 3), gnorm_ema=round(ema_g or 0., 3), consecutive=skipped))
            if skipped >= 5:
                raise SystemExit('5 skipped steps in a row: training diverged')
        else:
            skipped = 0
            if OPT17:
                if clipc < 1.0:                 # NorMuon17 scales its own gradients; the AdamW groups are scaled here
                    torch._foreach_mul_([p.grad for g in oa.param_groups for p in g['params'] if p.grad is not None], clipc)
                om.step(clip=clipc)
            else:
                om.step()
            oa.step(); backend.clear_head_cache()
            if GAIN_WD or LAM_CLAMP:
                with torch.no_grad():
                    lr_flat = oa.param_groups[2]['lr']
                    if GAIN_WD:
                        for n, p in gains:
                            p.sub_(p - gain0[n], alpha=lr_flat * GAIN_WD)
                    if LAM_CLAMP:
                        for p in lams:
                            p.clamp_(0., 1.)
            om.zero_grad(set_to_none=True); oa.zero_grad(set_to_none=True)
            ema_g = gnf if ema_g is None else 0.98 * ema_g + 0.02 * gnf
        if tm:
            torch.cuda.synchronize(); tp['opt'] = time.perf_counter() - td
            emit(dict(event='timing', step=step, **{k: round(v, 4) for k, v in tp.items()}))
        with torch.no_grad():
            loads = torch.stack([m.load for m in moes]) if moes else None     # all-dense configs (proxy ablation) have no router
            for mi, m in enumerate(moes):
                m.bias.add_(a.router_bias_lr * (BIAS_FIRST if mi == 0 else 1.) * torch.sign(m.load.mean() - m.load)); m.bias.sub_(m.bias.mean()); m.load.zero_()
        step += 1; seen += a.accum * a.micro * c.seq
        attach = outer.poll(step) if sync18 and not a.no_save else ''     # the peer (re)started and asks for a fresh outer loop
        if attach:
            outer.prepare_attach(step)                           # then: checkpoint below, new loop from exactly these weights
        elif o17:
            (outer.close if step == last else outer.step)(step)
        elif outer and step % a.outer_every == 0:
            outer.sync(step)
        if step % 10 == 0 or step == 1:
            torch.cuda.synchronize(); dt = time.time() - t0
            bal = {}
            if loads is not None:
                cvs = loads.std(1) / loads.mean(1); cv = cvs.max().item()
                frac = loads / loads.mean(1, keepdim=True)              # expert load relative to its layer's mean, this optimizer step
                bal = dict(router_cv=round(cv, 3), cv_mean=round(cvs.mean().item(), 3), cv_layers=[round(x, 3) for x in cvs.tolist()],
                           load_min=round(frac.min().item(), 3), load_max=round(frac.max().item(), 3), dead=int((frac < 0.1).sum().item()))
            if getattr(model, 'last_mtp', None) is not None:
                bal['mtp'] = round(model.last_mtp.item(), 4); bal['main'] = round(total.item() - model.lam * model.last_mtp.item(), 4)
            emit(dict(step=step, loss=round(lossf, 4), gnorm=round(gnf, 3), gnorm_ema=round(ema_g or 0., 3), lr=round(groups[0]['lr'], 7), tok_s=round(seen / dt), **bal,
                      peak_gib=round(torch.cuda.max_memory_reserved() / 2**30, 1), alloc_retries=torch.cuda.memory_stats().get('num_alloc_retries', 0),
                      epochs=reels.epochs(), **({'special_norm': special_norms()} if step % 100 == 0 or step == 1 else {})))
            t0, seen = time.time(), 0
        if MON and (step % MON == 0 or step == 1):
            try:
                tmon = time.time(); emit(monitors(step)); t0 += time.time() - tmon
            except Exception as e:
                emit(dict(event='mon_error', step=step, error=f'{type(e).__name__}: {e}'[:300])); MON = 0
        if VAL and step % VAL == 0:
            try:                                                  # any failure turns the check off; it must never stop training
                tv = time.time()
                with shadow.on():
                    bpb = {d: round(float(-E.logprobs(model, c, sg).sum() / math.log(2) / nb), 4) for d, (sg, nb) in vsegs.items()}
                torch.cuda.synchronize()
                emit(dict(event='val', step=step, bpb=bpb, mean=round(sum(bpb.values()) / len(bpb), 4), seconds=round(time.time() - tv, 1)))
                t0 += time.time() - tv                            # keep tok_s a training-only rate
            except Exception as e:
                emit(dict(event='val_error', step=step, error=f'{type(e).__name__}: {e}'[:300])); VAL = 0
        if not a.no_save and (step % a.save_every == 0 or step == (a.stop_step or a.steps) or attach):
            torch.save(dict(model=model.state_dict(), om=om.state_dict(), oa=oa.state_dict(), reels=reels.state(), step=step, cfg=vars(c) if hasattr(c, '__dict__') else None,
                            rope=dict(theta=c.rope_theta, theta_global=K.ROPE['theta_global'] or c.rope_theta)), f'{a.out}/step_{step:07d}.pt.tmp')
            os.replace(f'{a.out}/step_{step:07d}.pt.tmp', f'{a.out}/step_{step:07d}.pt')
            meta = dict(path=os.path.abspath(f'{a.out}/step_{step:07d}.pt'), step=step, stage=os.environ.get('KF_STAGE', ''), kind='train_state',
                        cfg=cfg_raw, seq=c.seq, rope_theta_global=K.ROPE['theta_global'] or c.rope_theta, mix_sha=mix_sha, mix=a.mix,
                        init=a.init, code_md5=code_md5, special_norm=special_norms(), time=round(time.time(), 1))   # (4)
            json.dump(meta, open(f'{a.out}/step_{step:07d}.pt.meta.json', 'w'), indent=1)
            with open(f'{a.out}/ckpt_index.jsonl', 'a') as idx:
                idx.write(json.dumps({k: meta[k] for k in ('path', 'step', 'stage', 'seq', 'rope_theta_global', 'mix_sha', 'time')}) + '\n')
            if attach:
                outer.reattach(step, attach, f'step_{step:07d}.pt')
            if o17 and not sync18 and outer.pending is not None and outer.pending['step'] == step:
                open(f'{a.out}/step_{step:07d}.pt.outer17', 'w').write('round started; resume needs its outer state\n')
    emit(dict(event='done', step=step))


if __name__ == '__main__':
    main()

