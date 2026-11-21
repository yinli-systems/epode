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
# One block mask per (document layout, window), built once per forward and reused by all layers. It is stored ON the
# forward's cu tensor object, not in a dict keyed by cu.data_ptr(): the caching allocator hands the same address to the
# next forward's cu, and a pointer-keyed cache then reuses a stale mask for a different layout (found 2026-11-21).


def _block_mask(cu, T, Tp, W, dev):
    store = getattr(cu, '_kf_block_masks', None)
    if store is None:
        store = {}; cu._kf_block_masks = store
    key = (T, Tp, W)
    bm = store.get(key)
    if bm is None:
        doc = torch.searchsorted(cu[1:].to(torch.int64), torch.arange(T, device=dev), right=True)
        if Tp != T:
            doc = torch.cat([doc, torch.full((Tp - T,), -1, device=dev, dtype=doc.dtype)])

        def mm(b, h, qi, ki):
            m = (doc[qi] == doc[ki]) & (qi >= ki)
            return m & (qi - ki < W) if W else m

        bm = create_block_mask(mm, None, None, Tp, Tp, device=dev, BLOCK_SIZE=128, _compile=True)
        store[key] = bm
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
