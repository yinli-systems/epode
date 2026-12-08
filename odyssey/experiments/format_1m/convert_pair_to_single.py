#!/usr/bin/env python3
"""convert_pair_to_single.py RANK0 RANK1 OUT (pod vm9 1x B300; 2026-12-04, router-bias fix prep).

Turns the flagship's pair checkpoint (two shards, train_owner_generic.py PAIR save) into the single-process checkpoint the same trainer
resumes from with WORLD_SIZE=1: dict(model, om, oa, reels, step, cfg) (+ guard_state, rope, provenance; the single path ignores extras).
  model: rank0 model (owned + shared + buffers) plus rank1's owned tensors (disjoint, checked).
  om (NorMuon17): in PAIR each rank's optimizer holds only its owned Muon matrices, in the global Muon order. The global order is the
      named-parameter order restricted to owner < world (exactly the Muon list the shadow was built with); rank r's local index j
      maps to the j-th name owned by r. Every buffer's shape is checked against its parameter; group hyper-parameters must agree.
  oa (AdamW: embedding, routers, flat), reels, step: from rank 0 (replicated in PAIR).
After saving, the output is reloaded (mmap) and every model tensor and optimizer state tensor is compared bit-for-bit with its source."""
import os, sys, json, time, torch
t0 = time.time()
r0 = torch.load(sys.argv[1], map_location='cpu', weights_only=False, mmap=True)
r1 = torch.load(sys.argv[2], map_location='cpu', weights_only=False, mmap=True); out = sys.argv[3]
def need(c, m):
    if not c: raise SystemExit('CONVERT_FAIL ' + m)
need(r0['rank'] == 0 and r1['rank'] == 1 and r0['world'] == r1['world'] == 2, 'rank/world')
for k in ('step', 'owner', 'cfg', 'rope'): need(r0[k] == r1[k], 'mismatch ' + k)
W = 2; own = r0['owner']; names = list(own)
muon = [n for n in names if own[n] < W]; owned = {r: [n for n in muon if own[n] == r] for r in (0, 1)}
model = dict(r0['model'])
need(set(r1['model']) == set(owned[1]), 'rank1 model keys != rank1 owned names')
need(not (set(model) & set(r1['model'])), 'overlapping model keys')
model.update(r1['model'])
need(all(n in model for n in names), 'a named parameter is missing from the merged model')
state, pg = {}, None
gi = {n: i for i, n in enumerate(muon)}
for r, s in ((0, r0), (1, r1)):
    g = s['om']['param_groups']; need(len(g) == 1 and len(g[0]['params']) == len(owned[r]), f'rank{r} om group size')
    need(sorted(s['om']['state']) == list(range(len(owned[r]))), f'rank{r} om state ids')
    hp = {k: v for k, v in g[0].items() if k != 'params'}
    if pg is None: pg = hp
    need(hp == pg, 'om hyper-parameters differ between ranks')
    for j, n in enumerate(owned[r]):
        st = s['om']['state'][j]
        need(tuple(st['buf'].shape) == tuple(model[n].shape), f'buf shape {n}')
        need(st['v'].shape[0] * st['v'].shape[1] * model[n].shape[-1] == model[n].numel(), f'v shape {n}')
        state[gi[n]] = st
om = dict(state=state, param_groups=[dict(pg, params=list(range(len(muon))))])
sd = dict(model=model, om=om, oa=r0['oa'], reels=r0['reels'], step=r0['step'], cfg=r0['cfg'], guard_state=r0.get('guard_state'),
          rope=r0['rope'], converted_from=dict(rank0=sys.argv[1], rank1=sys.argv[2], muon=len(muon), owned=[len(owned[0]), len(owned[1])]))
os.makedirs(os.path.dirname(out), exist_ok=True)
torch.save(sd, out + '.tmp'); os.replace(out + '.tmp', out)
t1 = time.time()
c = torch.load(out, map_location='cpu', weights_only=False, mmap=True)
need(c['step'] == r0['step'] and c['reels'] == r0['reels'], 'step/reels roundtrip')
for n, v in model.items(): need(torch.equal(c['model'][n], v), 'model roundtrip ' + n)
for i, n in enumerate(muon):
    r = own[n]; j = owned[r].index(n); src = (r0, r1)[r]['om']['state'][j]
    for k in ('buf', 'v'): need(torch.equal(c['om']['state'][i][k], src[k]), f'om roundtrip {n} {k}')
for i, st in r0['oa']['state'].items():
    for k, v in st.items(): need(torch.equal(c['oa']['state'][i][k], v), f'oa roundtrip {i} {k}')
print(json.dumps(dict(event='convert_done', out=out, bytes=os.path.getsize(out), step=c['step'], model_tensors=len(model), muon=len(muon),
                      owned=[len(owned[0]), len(owned[1])], oa_states=len(r0['oa']['state']), save_s=round(t1 - t0), verify_s=round(time.time() - t1))), flush=True)
