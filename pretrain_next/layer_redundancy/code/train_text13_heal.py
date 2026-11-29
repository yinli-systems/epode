#!/usr/bin/env python3
"""[layer_redundancy copy of saga_expand20b/train_text13_expand.py (itself a copy of train_text13.py); diff vs the original
train_text13.py in train_text13_heal.diff]
Healing of a layer-compressed x24q by knowledge distillation:
--student PATH: compressed model exported by export_student.py ({"model": sd with blocks renumbered, "types": per-block
    {orig, is_global, is_moe}, "cfg"}); each block keeps its original local/global attention type.
--teacher PATH: x24q (bf16 frozen copy of the training Model12, same masks / kernels); loss = KD_ALPHA * KL(teacher || student)
    + (1 - KD_ALPHA) * CE, chunked + recomputed like the trainer's CE (logits never fully materialized for the student).
--train-only REGEX[,REGEX]: only parameters whose names match are trained (others frozen, no optimizer state).
--expand SPEC.json: x24q expanded with moe_expand_train.install (inherited weights frozen bf16, only new tensors trained),
--ckpt-layers N: activation recompute of the first N blocks, --save-final PATH: trainable delta (expand) or bf16 model (control),
KF_VAL_EVERY also measures step 0, logs per-layer residual RMS at each val, twin cosines / copy routing every KF_TWIN_EVERY steps.

Text-only 500M MoE for v13: knowledge-first data, NorMuon with cautious decay, two DiLoCo workers, even expert load.

Uses the proven pieces: FA4 attention, fused CE, Muon on trunk matrices, bf16 shadow weights, router-bias balancing.
Stages: run `--stop-step` for the stable phase, then `--resume` with a higher-quality --mix for the decay phase.
Refuses to start beside another CUDA client unless --share-gpu is given; never overwrites a run without --resume.
"""
import argparse, math, glob, json, os, subprocess, sys, time
import numpy as np, torch
import torch.nn.functional as F
import keyframe_train_take5_v4 as K
import kf12_model as KF
from kf12_reels import MixedReels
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
    ap.add_argument('--expand', default='', help='expansion spec JSON (expand_x24q.SPEC_D layout); weights come from x24q')
    ap.add_argument('--ckpt-layers', type=int, default=0); ap.add_argument('--save-final', default='')
    ap.add_argument('--student', default='', help='compressed x24q from export_student.py (weights + per-block layer types)')
    ap.add_argument('--teacher', default='', help='distill from this checkpoint (x24q): loss = KD_ALPHA * KL + (1 - KD_ALPHA) * CE')
    ap.add_argument('--kd-alpha', type=float, default=1.0)
    ap.add_argument('--train-only', default='', help='comma-separated regexes of parameter names to train (default: all)')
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
    for k, v in json.load(open(a.cfg)).items():
        setattr(c, k, v)
    import copy as _copy
    c_teacher = _copy.copy(c)
    stu = None
    if a.student:                               # compressed model: fewer blocks, each with its original attention / FFN type
        stu = torch.load(a.student, map_location='cpu', weights_only=False)
        c.n_layer = len(stu['types']); c.n_dense = sum(not t['is_moe'] for t in stu['types'])
        assert all(not t['is_moe'] for t in stu['types'][:c.n_dense]) and all(t['is_moe'] for t in stu['types'][c.n_dense:])
    if os.environ.get('KF_MTP'):                # multi-token prediction, depth 1, loss weight KF_MTP (mtp17.py)
        from mtp17 import MTPModel
        model = MTPModel(c, lam=float(os.environ['KF_MTP']))
    elif os.environ.get('KF_ARCH'):             # architecture candidates under A/B (arch17.py): gdn, mhc, gdn+mhc
        import arch17
        model = arch17.build(c, os.environ['KF_ARCH'])
    else:
        model = KF.Model12(c)
    news = []
    if a.expand:                                # x24q -> expanded: load, swap MoE layers, freeze inherited tensors (CPU), then GPU
        import expand_x24q as X, moe_expand_train as MX
        spec = json.load(open(a.expand)); spec = spec.get('spec', spec)
        model.emb = KF.ScaledEmbedding(model.emb, c.d ** .5)
        sd0 = torch.load(X.X24Q, map_location='cpu', weights_only=False)['model']
        news = MX.install(model, sd0, spec); del sd0
        model = model.cuda()
    elif stu is not None:
        model.emb = KF.ScaledEmbedding(model.emb, c.d ** .5)
        missing, unexpected = model.load_state_dict({k: v.float() for k, v in stu['model'].items()}, strict=False)
        missing = [m_ for m_ in missing if not m_.endswith('.load')]
        if missing or unexpected:
            raise SystemExit(f'--student does not match the model: missing {missing[:4]} unexpected {unexpected[:4]}')
        for b, t in zip(model.blocks, stu['types']):
            b.is_global = bool(t['is_global']); assert b.is_moe == bool(t['is_moe'])
        print(json.dumps(dict(event='student', path=a.student, types=stu['types'], spec=stu.get('spec'))), flush=True)
        model = model.cuda()
    else:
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
    teacher = None
    if a.teacher:                               # frozen x24q in the training model class: same masks and kernels as the student
        teacher = KF.Model12(c_teacher)
        teacher.emb = KF.ScaledEmbedding(teacher.emb, c_teacher.d ** .5)
        sdt = torch.load(a.teacher, map_location='cpu', weights_only=False, mmap=True)['model']
        missing, unexpected = teacher.load_state_dict(sdt, strict=False); del sdt
        missing = [m_ for m_ in missing if not m_.endswith('.load')]
        if missing or unexpected:
            raise SystemExit(f'--teacher does not match: missing {missing[:4]} unexpected {unexpected[:4]}')
        for n, p in teacher.named_parameters():
            p.requires_grad_(False)
            p.data = p.data.bfloat16() if (p.dim() >= 2 and not n.endswith('router')) else p.data.float()
        teacher = teacher.cuda().eval()
        if os.environ.get('KF_BF16_RESID'):
            t_emb_fwd = teacher.emb.forward
            teacher.emb.forward = lambda ids: t_emb_fwd(ids).bfloat16()
        for b in teacher.blocks:
            b.compile(dynamic=False, mode=mode)
        print(json.dumps(dict(event='teacher', path=a.teacher, params=sum(p.numel() for p in teacher.parameters()))), flush=True)
    if a.student and a.emb_lr == 0:
        model.emb.base.weight.requires_grad_(False)
    if a.train_only:                            # freeze everything that does not match
        import re
        pats = [re.compile(x) for x in a.train_only.split(',')]
        nfro = 0
        for n, p in model.named_parameters():
            if not any(q.search(n) for q in pats):
                p.requires_grad_(False); nfro += p.numel()
        print(json.dumps(dict(event='train_only', patterns=a.train_only, frozen=nfro)), flush=True)

    def kd_chunk(xs, ws, lpt, t, cap, alpha):
        ls = F.linear(xs, ws).float(); ls = cap * torch.tanh(ls / cap)
        lps = torch.log_softmax(ls, -1)
        kl = (lpt.exp() * (lpt - lps)).sum()
        ce = F.cross_entropy(ls, t, reduction='sum')
        return alpha * kl + (1 - alpha) * ce, kl.detach(), ce.detach()

    def kd_loss(x, y, mk):
        """Model.forward with the CE replaced by KD: student blocks (recompute for the first --ckpt-layers), final norm, then per
        4096-row chunk KL(teacher || student) on softcapped logits (teacher log-probs computed without grad)."""
        from torch.utils.checkpoint import checkpoint
        with torch.no_grad():
            ht = teacher.hidden(x, mk).reshape(-1, c.d)
        h = model.emb(x); v1, aux = None, 0.0
        for i, b in enumerate(model.blocks):
            m_ = mk[1] if b.is_global else mk[0]
            if i < a.ckpt_layers:
                h, v1, a_ = checkpoint(b, h, *model._rope(b), m_, v1, use_reentrant=False)
            else:
                h, v1, a_ = b(h, *model._rope(b), m_, v1)
            aux = aux + a_
        h = model.norm(h).reshape(-1, c.d); t = y.reshape(-1); n = h.size(0)
        loss = 0.; klt = 0.; cet = 0.
        for i in range(0, n, 4096):
            with torch.no_grad():
                lt = F.linear(ht[i:i + 4096], teacher.head.weight).float(); lt = c.softcap * torch.tanh(lt / c.softcap)
                lpt = torch.log_softmax(lt, -1); del lt
            l_, kl_, ce_ = checkpoint(kd_chunk, h[i:i + 4096], model.head.weight, lpt, t[i:i + 4096], c.softcap, a.kd_alpha, use_reentrant=False)
            loss = loss + l_; klt = klt + kl_; cet = cet + ce_
        kd_stats['kl'] += float(klt) / n / a.accum; kd_stats['ce'] += float(cet) / n / a.accum
        return loss / n, aux
    kd_stats = dict(kl=0., ce=0.)
    moes = [b.ffn for b in model.blocks if b.is_moe]
    muon, router, flat = [], [], []
    for n, p in model.named_parameters():
        if n.startswith(('emb', 'head')) or not p.requires_grad:
            continue
        (router if n.endswith('router') else muon if p.dim() >= 2 and not getattr(p, 'adamw', False) else flat).append(p)
    OPT17 = os.environ.get('KF_OPT17', '')      # 1: fused NorMuon update (kf17_opt, same math); 2: also Newton-Schulz with the
    if OPT17:                                   # scalings folded into the GEMMs (half the NS time, closer to the fp32 iteration)
        from kf17_opt import NorMuon17, newton_schulz17
        om = NorMuon17(muon, lr=a.lr, orthogonalize=newton_schulz17 if OPT17 == '2' else K.newton_schulz)
    else:
        om = NorMuon(muon, lr=a.lr, orthogonalize=K.newton_schulz)
    oa = torch.optim.AdamW([dict(params=[model.emb.base.weight] if model.emb.base.weight.requires_grad else [], lr=a.emb_lr, weight_decay=0.), dict(params=router, lr=a.lr * .1, weight_decay=0.),
                            dict(params=flat, lr=a.flat_lr or a.lr, weight_decay=a.flat_wd)], betas=(.9, .95), eps=1e-10, fused=True)
    print(json.dumps(dict(event='trainable', muon=sum(p.numel() for p in muon), router=sum(p.numel() for p in router), flat=sum(p.numel() for p in flat),
                          emb=model.emb.base.weight.numel() if model.emb.base.weight.requires_grad else 0,
                          frozen=sum(p.numel() for p in model.parameters() if not p.requires_grad) + sum(b.numel() for n, b in model.named_buffers() if n.endswith(('_f', 'shared_old.w13', 'shared_old.w2'))))), flush=True)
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
    if a.init and not ck and not a.expand:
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
    print(json.dumps(dict(event='opt_groups', base_lr=base, annealed=annealed, weight_decay=[g.get('weight_decay') for g in groups], anneal_to=a.anneal_to, anneal_start=a.anneal_start)), flush=True)
    os.makedirs(a.out, exist_ok=True)
    log = open(f'{a.out}/log.jsonl', 'a')
    def emit(d):
        d = dict(time=round(time.time(), 1), **d); log.write(json.dumps(d) + '\n'); log.flush(); print(json.dumps(d), flush=True)
    emit(dict(event='start', step=step, args=vars(a), params=sum(p.numel() for p in model.parameters()), report=KF.parameter_report(c, 0, 0), pool=reels.tokens))
    TWIN = int(os.environ.get('KF_TWIN_EVERY', '50') or 0) if news else 0
    def twin_emit(step, loads=None):
        try:
            rows = MX.twin_stats(news)
            keys = ('cos12_w13', 'cos10_w13', 'cos12_w2', 'cos10_w2', 'router_cos12', 'router_cos10')
            emit(dict(event='twin', step=step, mean={k: round(sum(r[k] for r in rows) / len(rows), 6) for k in keys},
                      min_cos12_w13=min(r['cos12_w13'] for r in rows), layers=rows))
        except Exception as e:
            emit(dict(event='twin_error', step=step, error=f'{type(e).__name__}: {e}'[:300]))
    if TWIN:
        twin_emit(0)
    rms_acc = {}
    def rms_hook(i):
        def h(mod, inp, out):
            x = out[0] if isinstance(out, tuple) else out
            s_, n_ = rms_acc.get(i, (0., 0))
            rms_acc[i] = (s_ + float(x.float().pow(2).mean().sqrt()), n_ + 1)
        return h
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
    VAL = int(os.environ.get('KF_VAL_EVERY', '0') or 0)          # every VAL steps: held-out bits per byte per domain, forward only
    if VAL:                                                       # (eval_kf12's decision metric, on this worker's live weights)
        import eval_kf12 as E
        vtok = KF.load_tokenizer(os.environ.get('KF_VAL_TOK', 'tok17/bpe65536_r1.json')); vsegs = {}
        for f in sorted(glob.glob(os.environ.get('KF_VAL_DIR', 'tok/heldout') + '/*.jsonl')):
            texts = [json.loads(l)[:6000] for _, l in zip(range(int(os.environ.get('KF_VAL_DOCS', '150'))), open(f))]
            vsegs[os.path.basename(f)[:-6]] = ([(i, [K.EOT] + vtok.encode(t, add_special_tokens=False).ids[:E.SEQ - 2], 1) for i, t in enumerate(texts)],
                                               sum(len(t.encode()) for t in texts))
        vbytes = {}
        for f in sorted(glob.glob(os.environ.get('KF_VAL_DIR', 'tok/heldout') + '/*.jsonl')):
            vbytes[os.path.basename(f)[:-6]] = [len(json.loads(l)[:6000].encode()) for _, l in zip(range(int(os.environ.get('KF_VAL_DOCS', '150'))), open(f))]
        vexcl = {d: v['exclude_over_10pct'] for d, v in json.load(open(os.environ['KF_VAL_EXCLUDE']))['domains'].items()} if os.environ.get('KF_VAL_EXCLUDE') else {}
        if not vsegs or E.SEQ != c.seq:
            emit(dict(event='val_off', reason='no held-out files or sequence length mismatch')); VAL = 0
    def run_val(step):
        nonlocal_val = [0]
        try:                                                      # any failure turns the check off; it must never stop training
            tv = time.time(); rms_acc.clear()
            hs = [b.register_forward_hook(rms_hook(i)) for i, b in enumerate(model.blocks)]
            try:
                with shadow.on(), torch.no_grad():
                    lp = {d: E.logprobs(model, c, sg) for d, (sg, nb) in vsegs.items()}
                bpb = {d: round(float(-lp[d].sum() / math.log(2) / vsegs[d][1]), 4) for d in vsegs}
                clean = {}
                if vexcl:                                         # held-out docs that share > 10 % of their 13-grams with the reels left out
                    for d in vsegs:
                        keep = [i for i in range(len(lp[d])) if i not in set(vexcl.get(d, []))]
                        clean[d] = round(float(-lp[d][keep].sum() / math.log(2) / sum(vbytes[d][i] for i in keep)), 4)
            finally:
                for h_ in hs:
                    h_.remove()
            torch.cuda.synchronize()
            emit(dict(event='val', step=step, bpb=bpb, mean=round(sum(bpb.values()) / len(bpb), 4), seconds=round(time.time() - tv, 1),
                      **(dict(clean_bpb=clean, clean_mean=round(sum(clean.values()) / len(clean), 4)) if clean else {}),
                      layer_rms=[round(rms_acc[i][0] / rms_acc[i][1], 3) for i in sorted(rms_acc)]))
            return time.time() - tv
        except Exception as e:
            emit(dict(event='val_error', step=step, error=f'{type(e).__name__}: {e}'[:300]))
            return 0.
    if VAL and step == 0:
        run_val(0)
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
        for g, b, an in zip(groups, base, annealed):
            g['lr'] = b * f * (fa if an else 1.)
        if os.environ.get('KF_LR_DEBUG') and step % 10 == 0:
            print(json.dumps(dict(event='lr_debug', step=step, lr=[round(g['lr'], 8) for g in groups])), flush=True)
        total = torch.zeros((), device='cuda'); kd_stats['kl'] = kd_stats['ce'] = 0.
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
                    loss, aux = kd_loss(x, y, mk) if teacher is not None else model(x, y, mk, ckpt_layers=a.ckpt_layers)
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
            om.zero_grad(set_to_none=True); oa.zero_grad(set_to_none=True)
            ema_g = gnf if ema_g is None else 0.98 * ema_g + 0.02 * gnf
        if tm:
            torch.cuda.synchronize(); tp['opt'] = time.perf_counter() - td
            emit(dict(event='timing', step=step, **{k: round(v, 4) for k, v in tp.items()}))
        with torch.no_grad():
            loads = torch.stack([m.load for m in moes]).clone() if moes else None     # all-dense configs (proxy ablation) have no router
            for m in moes:
                m.bias.add_(a.router_bias_lr * torch.sign(m.load.mean() - m.load)); m.bias.sub_(m.bias.mean()); m.load.zero_()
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
                if news:
                    C3 = loads.view(loads.size(0), -1, news[0].E0)           # (layers, copies, 44)
                    bal['copy_share'] = [round(x, 4) for x in (C3.sum(2) / C3.sum((1, 2)).unsqueeze(1)).mean(0).tolist()]
                    bal['copy_cv'] = round((C3.std(1) / (C3.mean(1) + 1e-6)).mean().item(), 4)   # 0 = the copies of an expert get identical load
                bal = dict(**bal, router_cv=round(cv, 3), cv_mean=round(cvs.mean().item(), 3), cv_layers=[round(x, 3) for x in cvs.tolist()],
                           load_min=round(frac.min().item(), 3), load_max=round(frac.max().item(), 3), dead=int((frac < 0.1).sum().item()))
            if getattr(model, 'last_mtp', None) is not None:
                bal['mtp'] = round(model.last_mtp.item(), 4); bal['main'] = round(total.item() - model.lam * model.last_mtp.item(), 4)
            if teacher is not None:                                     # mean KL / CE of the last logged step
                bal['kd_kl'] = round(kd_stats['kl'], 5); bal['kd_ce'] = round(kd_stats['ce'], 4)
            emit(dict(step=step, loss=round(lossf, 4), gnorm=round(gnf, 3), gnorm_ema=round(ema_g or 0., 3), lr=round(groups[0]['lr'], 7), tok_s=round(seen / dt), **bal,
                      peak_gib=round(torch.cuda.max_memory_reserved() / 2**30, 1), alloc_retries=torch.cuda.memory_stats().get('num_alloc_retries', 0),
                      epochs=reels.epochs()))
            t0, seen = time.time(), 0
        if VAL and (step % VAL == 0 or step == (a.stop_step or a.steps)):
            t0 += run_val(step)                                   # keep tok_s a training-only rate
        if TWIN and step % TWIN == 0:
            twin_emit(step)
        if not a.no_save and (step % a.save_every == 0 or step == (a.stop_step or a.steps) or attach):
            torch.save(dict(model=model.state_dict(), om=om.state_dict(), oa=oa.state_dict(), reels=reels.state(), step=step, cfg=vars(c) if hasattr(c, '__dict__') else None), f'{a.out}/step_{step:07d}.pt.tmp')
            os.replace(f'{a.out}/step_{step:07d}.pt.tmp', f'{a.out}/step_{step:07d}.pt')
            if attach:
                outer.reattach(step, attach, f'step_{step:07d}.pt')
            if o17 and not sync18 and outer.pending is not None and outer.pending['step'] == step:
                open(f'{a.out}/step_{step:07d}.pt.outer17', 'w').write('round started; resume needs its outer state\n')
    if a.save_final:
        if news:
            out = dict(trainable=MX.trainable_state(model), spec=spec, step=step, cfg=vars(c) if hasattr(c, '__dict__') else None)
        else:
            out = dict(types=stu['types'] if stu else None, spec=stu.get('spec') if stu else None,
                       model={k: (v.detach().bfloat16() if v.dim() >= 2 else v.detach().float()).cpu() for k, v in model.state_dict().items() if not k.endswith('.load')},
                       step=step, cfg={k: getattr(c, k) for k in ('vocab', 'd', 'n_layer', 'n_head', 'n_kv', 'head_dim', 'n_dense', 'dense_ff', 'n_exp', 'top_k', 'exp_ff', 'shared_ff', 'seq', 'window', 'global_every', 'rope_theta', 'softcap', 'aux_alpha')})
        torch.save(out, a.save_final + '.tmp'); os.replace(a.save_final + '.tmp', a.save_final)
        emit(dict(event='saved_final', path=a.save_final, bytes=os.path.getsize(a.save_final)))
    emit(dict(event='done', step=step))


if __name__ == '__main__':
    main()

