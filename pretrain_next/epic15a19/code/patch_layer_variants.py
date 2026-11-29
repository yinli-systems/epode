"""epic15a19: optional per-layer FFN variants for proxy experiments (audit item c: late-layer routed share is low).
Inserted after `import keyframe_train_take5_v4 as K` in our copy of train_text13_arch.py. Inactive unless the cfg has:
  n_dense_last: last N layers are dense SwiGLU with ff = dense_last_ff (default top_k*exp_ff + shared_ff, i.e. iso-active)
  shared_ff_late + n_late: the last n_late MoE layers get a shared expert of width shared_ff_late
Model math for configs without these keys is unchanged."""
import sys
p = sys.argv[1]; s = open(p).read()
anchor = "import keyframe_train_take5_v4 as K\n"
assert s.count(anchor) == 1
add = anchor + '''_epic_orig_block_init = K.Block.__init__
def _epic_block_init(s, c, layer):                 # epic15a19 layer variants (code/patch_layer_variants.py)
    _epic_orig_block_init(s, c, layer)
    nl = int(getattr(c, 'n_dense_last', 0) or 0)
    if nl and layer >= c.n_layer - nl:
        s.is_moe = False; s.ffn = K.MLP(c.d, int(getattr(c, 'dense_last_ff', 0) or (c.top_k * c.exp_ff + c.shared_ff)))
    nlate = int(getattr(c, 'n_late', 0) or 0)
    if nlate and s.is_moe and layer >= c.n_layer - nl - nlate:
        s.ffn.shared = K.MLP(c.d, int(c.shared_ff_late))
K.Block.__init__ = _epic_block_init
'''
s = s.replace(anchor, add)
open(p, 'w').write(s); print('patched', p)
