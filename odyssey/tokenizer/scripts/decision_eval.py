"""DECISION (b): bits-per-byte of a C-proxy checkpoint on the tokenizer workstream's held-out domains (corpus/heldout, line-disjoint
and exact-deduped vs the training stream). Every document is scored as EOT-led segments of <= seq-1 tokens (same rule for every
tokenizer); bpb = sum NLL / (doc bytes * ln2). usage: decision_eval.py NAME RUN CFG OUT.json"""
import glob, json, math, sys, numpy as np, torch
import kf12_model as KF, keyframe_train_take5_v4 as K, eval_kf12 as E, keyframe_extreme_backend as backend
R = '/opt/pretrain_next/tokenizer'; name, run, cfgp, outp = sys.argv[1:5]
backend.configure_performance(True); backend.enable_fa4()
c = K.Cfg(); raw = json.load(open(cfgp))
for k, v in raw.items():
    if k != 'rope_theta_global': setattr(c, k, v)
K.ROPE['theta_global'] = float(raw.get('rope_theta_global', 0) or 0)
model = KF.Model12(c); model.init_weights(1); model.emb = KF.ScaledEmbedding(model.emb, c.d ** .5)
ck = sorted(glob.glob(f'{run}/step_*.pt'))[-1]
sd = torch.load(ck, map_location='cpu', weights_only=False)
model.load_state_dict(sd['model']); model = model.cuda().eval()
E.SEQ = c.seq; L = c.seq - 1
meta = json.load(open(f'{R}/cache/lm/{name}/meta.json')); sep = meta['sep']; h = np.load(f'{R}/cache/lm/{name}/held.npz')
res = {}
for f in sorted(h.files):
    if not f.endswith('__ids'): continue
    d = f[:-5]; ids = h[f].astype(np.int64)
    if sep:
        z, s = ids == 0, ids == sep; ids[z] = sep; ids[s] = 0
    segs, off = [], 0
    for n in h[d + '__lens']:
        doc = ids[off:off + n]; off += n
        for s0 in range(0, n, L - 1):
            segs.append((len(segs), [0] + doc[s0:s0 + L - 1].tolist(), 1))
    lp = E.logprobs(model, c, segs)
    res[d] = round(float(-lp.sum() / math.log(2) / h[d + '__bytes'].sum()), 5)
    print(d, res[d], flush=True)
json.dump(dict(name=name, run=run, ckpt=ck, step=sd['step'], cfg=raw, bpb=res), open(outp, 'w'), indent=1)
