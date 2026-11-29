#!/usr/bin/env python3
"""Exact total / active parameter counts of x24q and the expansion candidates, with the repo's formula
(kf12_model.parameter_report, vision=audio=0, i.e. the language model only).  Run on the Epode pod:
  PYTHONPATH=/opt/keyframe-v12-20261106:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace \
  /opt/omni-tide-20261102/.venv/bin/python expand_param_report.py > ../results/param_report.json
Inserted layers are counted by raising n_layer (an inserted MoE layer has the same shape as the others)."""
import json, sys, types

try:
    import kf12_model as KF
    report = lambda c: KF.parameter_report(c, 0, 0)
    src = 'kf12_model.parameter_report'
except Exception as e:                       # same arithmetic, copied verbatim, for running off the pod
    src = f'local copy ({type(e).__name__})'

    def report(c):
        attention = c.d * 2 * c.n_head * c.head_dim + c.d * 2 * c.n_kv * c.head_dim + c.n_head * c.head_dim * c.d
        expert, shared, dense = 3 * c.d * c.exp_ff, 3 * c.d * c.shared_ff, 3 * c.d * c.dense_ff
        n_moe, embedding = c.n_layer - c.n_dense, c.vocab * c.d
        trunk = c.n_layer * attention + n_moe * (c.n_exp * expert + shared) + c.n_dense * dense
        active = c.n_layer * attention + n_moe * (c.top_k * expert + shared) + c.n_dense * dense
        return dict(embedding=embedding, trunk=trunk, language=embedding + trunk, active_trunk=active, active_with_head=active + embedding)

X24Q = dict(vocab=65536, d=2048, n_layer=24, n_head=16, n_kv=4, head_dim=128, n_dense=2, dense_ff=6144, n_exp=44, top_k=4,
            exp_ff=1024, shared_ff=2048)
CANDIDATES = [
    ('x24q', {}, 'reference'),
    ('dup2_top8', dict(n_exp=88, top_k=8), 'every expert x2 + router rows x2, top-4 -> top-8'),
    ('dup3_top12', dict(n_exp=132, top_k=12), 'every expert x3, top-12'),
    ('dup3_top12_sh6144', dict(n_exp=132, top_k=12, shared_ff=6144), 'x3 experts + shared expert 2048 -> 6144 (zero-init new units)  [CHOSEN: D]'),
    ('dup4_top16', dict(n_exp=176, top_k=16), 'every expert x4, top-16'),
    ('wide3', dict(exp_ff=3072), 'each expert FFN 1024 -> 3072 (zero-init W2 of new units), top-4'),
    ('wide3_sh6144', dict(exp_ff=3072, shared_ff=6144), 'wide x3 + shared 6144  [second candidate: W]'),
    ('dup2_top8_wide1.5_sh6144', dict(n_exp=88, top_k=8, exp_ff=1536, shared_ff=6144), 'x2 experts, each widened 1.5x, shared 6144'),
    ('shared16k', dict(shared_ff=16384), 'only the shared expert enlarged 2048 -> 16384'),
    ('layers48', dict(n_layer=48), '24 inserted zero-init layers (one after every layer)'),
    ('layers66', dict(n_layer=66), '42 inserted layers (to reach ~20B by depth alone)'),
    ('dup2_top8_layers36', dict(n_exp=88, top_k=8, n_layer=36), 'x2 experts + 12 inserted layers'),
]
rows = []
for name, delta, note in CANDIDATES:
    c = types.SimpleNamespace(**{**X24Q, **delta})
    r = report(c)
    rows.append(dict(name=name, note=note, cfg=delta, total_B=round(r['language'] / 1e9, 4), active_B=round(r['active_with_head'] / 1e9, 4),
                     total=r['language'], active=r['active_with_head'], ratio=round(r['language'] / r['active_with_head'], 2)))
print(json.dumps(dict(source=src, rows=rows), indent=1))
print(f"{'name':28s} {'total B':>8s} {'active B':>9s} {'tot/act':>7s}  note", file=sys.stderr)
for r in rows:
    print(f"{r['name']:28s} {r['total_B']:8.3f} {r['active_B']:9.3f} {r['ratio']:7.2f}  {r['note']}", file=sys.stderr)
