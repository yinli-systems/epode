"""Shared pieces of the expert-transplant study (Epode pod).

load_saga()   : x24q as the trainer's Model12 (eager, FA4 varlen attention, fp32 master weights, bf16 autocast) - the same
                module code train_text13 uses, so captured hidden states are the training-time ones.
load_qwen()   : Qwen3-30B-A3B-Instruct-2507 bf16 (HF transformers 4.57, sdpa) from the read-only network disk.
pair_doc()    : tok17 / Qwen token boundary alignment of one text: positions whose token END (char offset) coincides, the last
                token of every end offset on both sides (a character split across byte tokens is complete only at its last piece).
saga_states() / qwen_states(): run a list of documents and gather hooked tensors at the aligned positions.
"""
import json, os, sys
import numpy as np, torch
import torch.nn.functional as F

R = '/opt/keyframe-v12-20261106'
W = '/opt/pretrain_next/expert_transplant'
X24Q = '/opt/saga_import/x24q/x24q.f16.pt'
QWEN = os.environ.get('QWEN', '/workspace/epode_pod_backup_20261129/other_projects/root_erag/models/Qwen3-30B-A3B-Instruct-2507')
SKIP_FIRST = 8          # first tokens of a document are attention-sink-like on both sides: not used for pairing
MAXS = 1024             # tok17 tokens per document


def tokenizers():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(R + '/tok17/bpe65536_r1.json'), Tokenizer.from_file(QWEN + '/tokenizer.json')


def load_docs(groups=None, split=None, per_domain=None):
    rows = [json.loads(l) for l in open(W + '/data/align_docs.jsonl')]
    rows = [r for r in rows if (groups is None or r['group'] in groups) and (split is None or r['split'] == split)]
    if per_domain:
        cnt, out = {}, []
        for r in rows:
            if cnt.get(r['domain'], 0) < per_domain:
                out.append(r); cnt[r['domain']] = cnt.get(r['domain'], 0) + 1
        rows = out
    return rows


def pair_doc(text, t17, tq):
    """-> dict(s_ids, q_ids, s_pos, q_pos, agree): s_pos index the Saga row [EOT] + s_ids (so +1), q_pos index q_ids."""
    es = t17.encode(text, add_special_tokens=False)
    s_ids, s_off = es.ids[:MAXS], es.offsets[:MAXS]
    limit = s_off[-1][1]
    eq = tq.encode(text, add_special_tokens=False)
    nq = sum(1 for o in eq.offsets if o[1] <= limit)      # offsets are monotone: a prefix
    q_ids, q_off = eq.ids[:nq], eq.offsets[:nq]
    s_last, q_last = {}, {}
    for i, o in enumerate(s_off):
        s_last[o[1]] = i
    for j, o in enumerate(q_off):
        q_last[o[1]] = j
    common = sorted(set(s_last) & set(q_last))
    s_pos = [s_last[e] + 1 for e in common if s_last[e] >= SKIP_FIRST]
    q_pos = [q_last[e] for e in common if s_last[e] >= SKIP_FIRST]
    agree = len(set(s_last) & set(q_last)) / max(1, len(s_last))
    return dict(s_ids=s_ids, q_ids=q_ids, s_pos=s_pos, q_pos=q_pos, agree=agree)


# ------------------------------------------------------------------ Saga (x24q) as the trainer's Model12
def saga_setup():
    import keyframe_train_take5_v4 as K
    import kf12_model as KF
    import keyframe_extreme_backend as backend
    torch.backends.cuda.matmul.allow_tf32 = True
    backend.configure_performance(True); backend.enable_fa4()
    return K, KF, backend


def load_saga(device='cuda'):
    K, KF, backend = saga_setup()
    c = K.Cfg()
    for k, v in json.load(open('/opt/saga_import/x24q/cfg.json')).items():
        setattr(c, k, v)
    model = KF.Model12(c)
    model.emb = KF.ScaledEmbedding(model.emb, c.d ** .5)
    sd = torch.load(X24Q, map_location='cpu', weights_only=False)['model']
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected or [m for m in missing if not m.endswith('.load')]:
        raise SystemExit(f'x24q mismatch {missing[:4]} {unexpected[:4]}')
    return model.to(device).eval(), c


def pack_rows(seqs, T=4096):
    """seqs: list of id lists (each already starting with EOT). -> rows (list of lists), place[i] = (row, offset)."""
    rows, place, cur = [], {}, []
    for i, s in enumerate(seqs):
        if len(cur) + len(s) > T:
            rows.append(cur); cur = []
        place[i] = (len(rows), len(cur)); cur = cur + list(s)
    if cur:
        rows.append(cur)
    return rows, place


@torch.no_grad()
def saga_states(model, c, pairs, taps, micro=8, T=4096):
    """taps: dict name -> (module, 'in'|'out'), hooked tensor gathered at every pair's s_pos.
    -> dict name -> (N, d) bf16 CPU tensor in pair order."""
    K, KF, backend = saga_setup()
    seqs = [[0] + p['s_ids'] for p in pairs]
    rows, place = pack_rows(seqs, T)
    want = {}                    # row -> list of flat positions in pair order (row-local)
    order = []
    for i, p in enumerate(pairs):
        r, o = place[i]
        want.setdefault(r, []).append((i, [o + s for s in p['s_pos']]))
    cur = {}
    hooks = []
    for name, (mod, side) in taps.items():
        def h(m, inp, out, name=name, side=side):
            t = inp[0] if side == 'in' else (out[0] if isinstance(out, tuple) else out)
            cur[name] = t.detach()
        hooks.append(mod.register_forward_hook(h))
    res = {n: [None] * len(pairs) for n in taps}
    try:
        for s in range(0, len(rows), micro):
            arr = np.full((micro, T), 0, dtype=np.int64)
            for b, r in enumerate(rows[s:s + micro]):
                arr[b, :len(r)] = r
            x = torch.from_numpy(arr).cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                model.hidden(x, backend.masks_from_cpu(arr, c))
            for b in range(min(micro, len(rows) - s)):
                for i, pos in want.get(s + b, []):
                    idx = torch.tensor(pos, device='cuda') + b * T
                    for n in taps:
                        res[n][i] = cur[n].reshape(-1, cur[n].shape[-1])[idx].bfloat16().cpu()
    finally:
        for h in hooks:
            h.remove()
    return {n: torch.cat(v) for n, v in res.items()}


# ------------------------------------------------------------------ Qwen3-30B-A3B
def load_qwen(n_layers=None):
    from transformers import AutoModelForCausalLM, AutoConfig
    torch.backends.cuda.enable_cudnn_sdp(False)          # cuDNN SDPA has no engine for the padded-mask case on this stack
    cfg = AutoConfig.from_pretrained(QWEN)
    if n_layers:
        cfg.num_hidden_layers = n_layers
    m = AutoModelForCausalLM.from_pretrained(QWEN, config=cfg, torch_dtype=torch.bfloat16, device_map='cuda', attn_implementation='sdpa')
    return m.eval()


class _Stop(Exception):
    pass


@torch.no_grad()
def qwen_states(model, pairs, taps, batch=16, stop_module=None, positions='q_pos'):
    """taps: dict name -> (module, 'in'|'out'|callable(m, inp, out)->tensor); gathered at pair[positions]. stop_module: raise after its
    forward (skip the rest of the model)."""
    cur, hooks = {}, []
    for name, (mod, side) in taps.items():
        def h(m, inp, out, name=name, side=side):
            if callable(side):
                t = side(m, inp, out)
            else:
                t = inp[0] if side == 'in' else (out[0] if isinstance(out, tuple) else out)
            cur[name] = t.detach()
        hooks.append(mod.register_forward_hook(h))
    if stop_module is not None:
        def hs(m, inp, out):
            raise _Stop()
        hooks.append(stop_module.register_forward_hook(hs))
    res = {n: [None] * len(pairs) for n in taps}
    try:
        for s in range(0, len(pairs), batch):
            chunk = pairs[s:s + batch]
            L = max(len(p['q_ids']) for p in chunk)
            ids = torch.full((len(chunk), L), 151643, dtype=torch.long)
            att = torch.zeros((len(chunk), L), dtype=torch.long)
            for b, p in enumerate(chunk):
                ids[b, :len(p['q_ids'])] = torch.tensor(p['q_ids']); att[b, :len(p['q_ids'])] = 1
            try:
                model.model(input_ids=ids.cuda(), attention_mask=att.cuda(), use_cache=False)
            except _Stop:
                pass
            for b, p in enumerate(chunk):
                idx = torch.tensor(p[positions], device='cuda') + b * L
                for n in taps:
                    t = cur[n].reshape(-1, cur[n].shape[-1])[idx]
                    res[n][s + b] = (t.float() if t.shape[-1] <= 256 else t.bfloat16()).cpu()   # router logits fp32, states bf16
    finally:
        for h in hooks:
            h.remove()
    return {n: torch.cat(v) for n, v in res.items()}


# ------------------------------------------------------------------ linear algebra
def center(x):
    return x - x.mean(0, keepdim=True)


def linear_cka(x, y):
    """x (N, a), y (N, b), float32/64 on GPU."""
    x, y = center(x.double()), center(y.double())
    xy = (x.T @ y).pow(2).sum()
    return float(xy / ((x.T @ x).pow(2).sum().sqrt() * (y.T @ y).pow(2).sum().sqrt()))


def ridge(x, y, lam_rel=1e-3):
    """W (b, a) with y ~ x @ W.T + bias; lam relative to mean diagonal of the covariance. Returns W, bias."""
    x, y = x.double(), y.double()
    mx, my = x.mean(0), y.mean(0)
    xc, yc = x - mx, y - my
    C = xc.T @ xc
    lam = lam_rel * C.diagonal().mean()
    Wt = torch.linalg.solve(C + lam * torch.eye(C.shape[0], device=C.device, dtype=C.dtype), xc.T @ yc)
    W = Wt.T
    return W.float(), (my - mx @ Wt).float()


def procrustes(x, y):
    """Scaled orthogonal map: y ~ s * x @ Q.T (no centering of the map, means handled by bias). Returns W = s Q, bias."""
    x, y = x.double(), y.double()
    mx, my = x.mean(0), y.mean(0)
    xc, yc = x - mx, y - my
    U, S, Vh = torch.linalg.svd(xc.T @ yc)
    Qt = U @ Vh                                   # x @ Qt ~ y
    s = S.sum() / xc.pow(2).sum()
    W = (s * Qt).T
    return W.float(), (my - mx @ (s * Qt)).float()


def fit_scores(pred, y):
    """R^2 (1 - SSE / total variance, all dims) and mean cosine of pred vs target rows, plus cosine after removing the mean."""
    pred, y = pred.double(), y.double()
    sse = (pred - y).pow(2).sum(); sst = center(y).pow(2).sum()
    cos = F.cosine_similarity(pred, y, dim=1).mean()
    mu = y.mean(0)
    cosc = F.cosine_similarity(pred - mu, y - mu, dim=1).mean()
    return dict(r2=round(float(1 - sse / sst), 4), cos=round(float(cos), 4), cos_centered=round(float(cosc), 4))
