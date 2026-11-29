"""Shared pieces of the layer_redundancy study (x24q = Saga 7B base).

* engine():      the fused HF inference engine (/opt/t18ev/fused/modeling_epode.py, the one fast_mc uses), loaded once
* build_x24q():  lm_eval17.build_direct(x24q) -> EpodeForCausalLM (bf16 weights, fp32 norms / router / bias), unchanged loader
* docs():        held-out text per domain (tok/heldout/*.jsonl, documents the training mix never saw) + a plain-text chat sample
* forward_states(): the model's own forward, block by block, returning every residual-stream state
                 (s0 = embedding, s(2l+1) = after attention of layer l, s(2l+2) = after the FFN/MoE of layer l)
* apply_variant(): structural edits for ablations / merges (drop blocks, zero sub-blocks, replace blocks) and undo
* param_count(): total / active parameters of a (possibly edited) model, kf12_model.parameter_report arithmetic
"""
import copy, glob, importlib.util, json, math, os, sys
import torch
import torch.nn.functional as F

R = '/opt/keyframe-v12-20261106'
X24Q = '/opt/saga_import/x24q/x24q.f16.pt'
CFG = R + '/kf7b65_cfg.json'
TOKF = R + '/tok17/bpe65536_r1.json'
CHAT_SRC = '/opt/saga_v3/experiments/dpo_deep_20261124/data_ready_v2/retention_train.jsonl'
DOMAINS = ['edu_en', 'wiki_en', 'wiki_zh', 'code_py', 'code_doc', 'math', 'math_web', 'chat_plain']
_M = None


def engine():
    global _M
    if _M is None:
        sys.path.insert(0, R); sys.path.insert(0, R + '/hf17')
        p = os.path.join(os.environ.get('FASTMC_ENGINE', '/opt/t18ev/fused'), 'modeling_epode.py')
        cur = sys.modules.get('modeling_epode')
        if cur is not None and os.path.abspath(getattr(cur, '__file__', '')) == os.path.abspath(p):
            _M = cur                             # already loaded by the calling script (fast_mc): ONE module object
            return _M
        sp = importlib.util.spec_from_file_location('modeling_epode', p)
        _M = importlib.util.module_from_spec(sp); sys.modules['modeling_epode'] = _M; sp.loader.exec_module(_M)
    return _M


def build_x24q():
    M = engine()
    import lm_eval17
    m = lm_eval17.build_direct(X24Q, CFG).eval()
    assert type(m).__module__ == M.__name__
    for i, b in enumerate(m.blocks):
        b.orig_index = i
    return m


def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(TOKF)


def chat_texts(n, skip=0):
    """Plain-text rendering of SFT conversations (x24q is a base model that never saw the chat control tokens)."""
    out = []
    for i, l in enumerate(open(CHAT_SRC)):
        if i < skip:
            continue
        j = json.loads(l)
        if 'messages' not in j:                  # replay rows hold token ids only
            continue
        parts = []
        for m in j['messages']:
            parts.append(('User: ' if m['role'] == 'user' else 'Assistant: ' if m['role'] == 'assistant' else m['role'] + ': ') + m['content'].strip())
        out.append('\n\n'.join(parts))
        if len(out) >= n:
            break
    return out


def docs(n, seq, min_len=128, skip=0, domains=DOMAINS, chars=24000):
    """{domain: [token id lists]}: [EOT] + first seq-1 tokens of each held-out document (documents shorter than min_len dropped)."""
    tok = tokenizer(); out = {}
    for d in domains:
        if d == 'chat_plain':
            texts = chat_texts(4 * n + skip)[skip:]
        else:
            texts = [json.loads(l) for i, l in zip(range(skip + 4 * n), open(f'{R}/tok/heldout/{d}.jsonl'))][skip:]
        rows = []
        for t in texts:
            ids = [0] + tok.encode(t[:chars], add_special_tokens=False).ids[:seq - 1]
            if len(ids) >= min_len:
                rows.append(ids)
            if len(rows) >= n:
                break
        out[d] = rows
    return out


def text_bytes(n, domains, chars=6000):
    """the trainer's KF_VAL protocol (tok/heldout, first n docs, 6000 chars, [EOT] + ids[:SEQ-2]) for BPB: (ids, bytes) lists."""
    tok = tokenizer(); out = {}
    for d in domains:
        if d == 'chat_plain':
            texts = [t[:chars] for t in chat_texts(n, skip=5000)]
        else:
            texts = [json.loads(l)[:chars] for _, l in zip(range(n), open(f'{R}/tok/heldout/{d}.jsonl'))]
        out[d] = [([0] + tok.encode(t, add_special_tokens=False).ids[:4096 - 2], len(t.encode())) for t in texts]
    return out


@torch.no_grad()
def forward_states(model, ids):
    """EpodeForCausalLM.forward's fused prefill path (Block.forward_handoff + MoE.fused_tail), unrolled so that every
    intermediate is kept; same kernels, same dtypes, one unpadded sequence. Returns dict: S (2L+1, T, d) fp32 residual states,
    routed / shared (L, T, d) fp32 MoE parts (dense layers: routed 0, shared = the dense MLP), gate (L, T, E) sigmoid router
    scores, top (L, T, k) chosen experts, logits (T, V) softcapped."""
    M = engine(); c = model.config
    x_ids = torch.tensor([ids], device='cuda'); T = len(ids); D = c.d
    pos = torch.arange(T, device='cuda')[None]
    mk = M._FlashMask(None, T)
    inv = M._rope(c, c.rope_theta, 'cuda'); inv_g = M._rope(c, c.rope_theta_global or c.rope_theta, 'cuda')
    x = (model.emb(x_ids).float() * (D ** .5)).reshape(T, D).contiguous()
    bf = model.head.weight.dtype
    v1 = None; S = [x.clone()]; routed, shared, gate, top = [], [], [], []
    h16 = torch.empty(T, D, device='cuda', dtype=bf)
    M._k_rms[(T,)](x, x, model.blocks[0].n1.weight, x, x, h16, M._EPS, D=D, HAS_A=False, OUT32=False, OUT16=True)
    for i, b in enumerate(model.blocks):
        a, v1 = b.attn(h16.view(1, T, D), pos, inv_g if b.is_global else inv, mk, v1, None)
        xn = torch.empty_like(x); h32 = torch.empty_like(x); hb = torch.empty_like(h16)
        M._k_rms[(T,)](x, a.reshape(T, D), b.n2.weight, xn, h32, hb, M._EPS, D=D, HAS_A=True, OUT32=True, OUT16=True)
        S.append(xn.clone())
        if b.is_moe:
            m = b.ffn
            if M.MOE_FUSED and T <= M.MOE_DENSE_MAX:
                out, wt = M._moe_routed(m, h32, hb)
            else:
                out, wt = M._moe_grouped_triton(m, h32, hb)
            sc = torch.sigmoid(F.linear(h32, m.router))
            idx = torch.topk(sc + m.bias, c.moe_top_k, dim=-1).indices
            rt = torch.zeros(T, D, device='cuda')
            for j in range(c.moe_top_k):                 # _k_combine: fp32 sum of w_j * out_j, then + shared
                rt += wt[:, j:j + 1] * out.view(T, c.moe_top_k, D)[:, j].float()
            sh = M._mlp_fused(m.shared, hb).float()
            routed.append(rt); shared.append(sh); gate.append(sc); top.append(idx)
            x = xn + (rt + sh)
        else:
            f = M._mlp_fused(b.ffn, hb).float()
            routed.append(torch.zeros_like(f)); shared.append(f); gate.append(None); top.append(None)
            x = xn + f
        S.append(x.clone())
        nw = model.blocks[i + 1].n1.weight if i + 1 < len(model.blocks) else model.norm.weight
        h16 = torch.empty(T, D, device='cuda', dtype=bf)
        M._k_rms[(T,)](x, x, nw, x, x, h16, M._EPS, D=D, HAS_A=False, OUT32=False, OUT16=True)
    z = F.linear(h16, model.head.weight).float()
    logits = c.softcap * torch.tanh(z / c.softcap)
    return dict(S=torch.stack(S), routed=routed, shared=shared, gate=gate, top=top, logits=logits)


def lens_logits(model, s):
    """logit lens: final norm + tied head + softcap applied to residual state(s) s (..., d)."""
    c = model.config
    z = F.linear(model.norm(s).to(model.head.weight.dtype), model.head.weight).float()
    return c.softcap * torch.tanh(z / c.softcap)


# ----------------------------------------------------------------------------------------------------------------------
# variants: {"drop": [layers], "zero_attn": [..], "zero_ffn": [..], "zero_shared": [..], "zero_routed": [..],
#            "replace": {layer: Block}, "n_exp_keep": ...}
# Zeroing a sub-block = zeroing its output projection (wo / w2), so the edited model runs unchanged on every engine path
# (fast_mc prefill, CUDA-graph decode); zeroing layer 0's wo keeps its value projection as the value-residual source.
# Dropping a block removes it from model.blocks (the next kept block becomes "first" if layer 0 is dropped).
# Every block keeps its own local/global attention type and dense/MoE type (Block attributes, set at construction).

def apply_variant(model, v):
    """edits model in place; returns an undo() closure. Layer numbers are ORIGINAL x24q indices."""
    blocks = list(model.blocks); saved = []
    byi = {b.orig_index: b for b in blocks}

    def zero(t):
        saved.append((t, t.data.clone())); t.data.zero_()
    for l in v.get('zero_attn', []):
        zero(byi[l].attn.wo.weight)
    for l in v.get('zero_ffn', []):
        f = byi[l].ffn
        if byi[l].is_moe:
            zero(f.w2); zero(f.shared.w2.weight)
        else:
            zero(f.w2.weight)
    for l in v.get('zero_shared', []):
        zero(byi[l].ffn.shared.w2.weight)
    for l in v.get('zero_routed', []):
        zero(byi[l].ffn.w2)
    pr = v.get('prune_experts')                  # {"layer": [expert ids]}: routing mask (bias -1e4), as the progprune pipeline
    if pr:
        for l, es in pr.items():
            bb = byi[int(l)].ffn.bias
            saved.append((bb, bb.data.clone())); bb.data[torch.as_tensor(es, device=bb.device)] = -1e4
    rep = v.get('replace_blocks', {})            # {orig layer: new Block} (merges)
    keep = []
    for b in blocks:
        if b.orig_index in v.get('drop', []):
            continue
        keep.append(rep.get(b.orig_index, b))
    _set_blocks(model, keep)

    def undo():
        for t, d in saved:
            t.data.copy_(d)
        _set_blocks(model, blocks)
    return undo


def _set_blocks(model, blist):
    model.blocks = torch.nn.ModuleList(blist)
    for i, b in enumerate(model.blocks):
        b.attn.layer = i                         # KV-cache slot during generation
    model.config.n_layer = len(blist)
    for k in ('_fused_ready', '_fp8_ready'):
        if hasattr(model, k):
            setattr(model, k, False)


def build_any(ck):
    """eval model for a compressed checkpoint ({"model", "types"}: export_student.py or train_text13_heal --save-final):
    x24q-shaped EpodeForCausalLM with the kept blocks, each with its original attention type, loaded like build_direct."""
    import lm_eval17
    M = engine()
    raw = torch.load(ck, map_location='cpu', weights_only=False, mmap=True)
    if not raw.get('types'):                                # full 24-layer checkpoint (e.g. the CE control): the unchanged loader
        del raw
        m = lm_eval17.build_direct(ck, CFG).eval()
        for i, b in enumerate(m.blocks):
            b.orig_index = i
        return m
    types = raw['types']; cfg = json.load(open(CFG))
    sd = {k.replace('emb.base.', 'emb.'): v for k, v in raw['model'].items() if not k.endswith('.load') and k != 'head.weight'}
    old = torch.get_default_dtype(); torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device('cuda'):
            hf = M.EpodeForCausalLM(M.EpodeConfig(vocab_size=cfg['vocab'], moe_top_k=cfg['top_k'],
                                    **{k: v for k, v in cfg.items() if k not in ('vocab', 'aux_alpha', 'top_k')}))
    finally:
        torch.set_default_dtype(old)
    blocks = list(hf.blocks)
    keep = [blocks[t['orig']] for t in types]               # block objects built for the original indices: right types
    for b, t in zip(keep, types):
        b.orig_index = t['orig']
    _set_blocks(hf, keep)
    for n, p in hf.named_parameters():
        if p.dim() < 2 or n.endswith('router'):
            p.data = p.data.float()
    missing, unexpected = hf.load_state_dict(sd, strict=False)
    missing = [m for m in missing if m != 'head.weight']
    if missing or unexpected:
        raise SystemExit(f'checkpoint does not match: missing {missing[:4]} unexpected {unexpected[:4]}')
    for n, b in hf.named_buffers():
        if n.endswith('ffn.bias') and n in sd:
            b.data = sd[n].float().cuda()
    hf.compressed_types = types
    return hf.eval()


ATTN_P = 2048 * 2 * 16 * 128 + 2048 * 2 * 4 * 128 + 16 * 128 * 2048     # 14.68M (q+gate, k+v, o; norms excluded)
EXPERT_P = 3 * 2048 * 1024
SHARED_P = 3 * 2048 * 2048
DENSE_P = 3 * 2048 * 6144
EMB_P = 65536 * 2048


def param_count(model, v=None):
    """(total, active) parameters of the edited model: removed blocks and zeroed sub-blocks do not count (they can be deleted)."""
    v = v or {}
    tot = act = EMB_P
    for b in model.blocks:
        l = getattr(b, 'orig_index', -1)
        a = 0 if l in v.get('zero_attn', []) else ATTN_P
        tot += a; act += a
        if l in v.get('zero_ffn', []):
            continue
        if b.is_moe:
            E = b.ffn.w13.size(0) - len((v.get('prune_experts') or {}).get(str(l), [])); k = model.config.moe_top_k
            r = 0 if l in v.get('zero_routed', []) else E * EXPERT_P          # router excluded, as kf12_model.parameter_report
            ra = 0 if l in v.get('zero_routed', []) else k * EXPERT_P
            s = 0 if l in v.get('zero_shared', []) else SHARED_P
            tot += r + s; act += ra + s
        else:
            tot += DENSE_P; act += DENSE_P
    return tot, act
