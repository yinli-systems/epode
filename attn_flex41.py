"""FlexAttention drop-in for keyframe_extreme_backend.run_fa4 (2026-11-21), for GPUs without FA4 (RTX PRO 6000 = sm_120,
A100 = sm_80). Same semantics as the FA4 call: packed tokens [T, H, D], documents given by mask.cu (row starts are
document starts), causal, local layers see the last `mask.window` keys (FA4 window_size=(window-1, 0)), GQA (H = 4 x Hkv).
One fused Triton kernel per call instead of the per-document SDPA loop of eval_kf12_sdpa.py.
T is padded to a multiple of PAD so torch.compile sees few distinct shapes; padded tokens form their own document.
use: import attn_flex41; attn_flex41.install()   (after keyframe_extreme_backend is imported)"""
import torch
from torch.nn.attention.flex_attention import flex_attention, create_block_mask

PAD = 8192
_flex = torch.compile(flex_attention, dynamic=False)
_cache = {}          # one block mask per (document layout, window): built once per forward, reused by all 24 layers


def _block_mask(cu, T, Tp, W, dev):
    key = (cu.data_ptr(), int(cu.numel()), T, W)
    bm = _cache.get(key)
    if bm is None:
        doc = torch.searchsorted(cu[1:].to(torch.int64), torch.arange(T, device=dev), right=True)
        if Tp != T:
            doc = torch.cat([doc, torch.full((Tp - T,), -1, device=dev, dtype=doc.dtype)])

        def mm(b, h, qi, ki):
            m = (doc[qi] == doc[ki]) & (qi >= ki)
            return m & (qi - ki < W) if W else m

        bm = create_block_mask(mm, None, None, Tp, Tp, device=dev, BLOCK_SIZE=128, _compile=True)
        if len(_cache) > 8:
            _cache.clear()
        _cache[key] = bm
    return bm


@torch.compiler.disable
def run_flex(q, key, value, mask):
    T, H, D = q.shape
    Tp = -(-T // PAD) * PAD
    if Tp != T:
        z = lambda x: torch.cat([x, x.new_zeros((Tp - T,) + x.shape[1:])])
        q, key, value = z(q), z(key), z(value)
    bm = _block_mask(mask.cu, T, Tp, int(mask.window or 0), q.device)
    o = _flex(q.transpose(0, 1)[None], key.transpose(0, 1)[None], value.transpose(0, 1)[None], block_mask=bm, enable_gqa=True)
    return o[0].transpose(0, 1)[:T]


def install():
    import keyframe_extreme_backend as backend
    backend.run_fa4 = run_flex
