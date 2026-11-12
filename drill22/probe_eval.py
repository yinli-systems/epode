#!/usr/bin/env python3
"""Score an exported model on the drill22 probe (held-out families, never trained on).

For every question the options are shown in PERMS different orders (the same orders for every model). Three numbers per
family separate "prefers a position" from "does not know":
  letter      accuracy when the model answers with a letter (mean over the orders)
  stable      share of questions where the model picks the same OPTION TEXT in every order (right or wrong)
  content     accuracy when no letters are shown: the option whose text is the likeliest continuation of
              "Question ... Answer:" (per-character normalised, as lm-eval's acc_norm)
plus chance (1 / number of options) and how often each letter position was chosen against how often it held the key.
Few-shot: SHOTS solved questions from OTHER probe families in front of each prompt (fixed per question).

usage: probe_eval.py <probe.jsonl> <model.f16.pt> <out.json> [mem_frac=0.2] [perms=4] [shots=3]
"""
import collections, json, random, sys, time, torch
R = '/opt/keyframe-v12-20261106'
sys.path.insert(0, R + '/hf17'); sys.path.insert(0, R)
from tokenizers import Tokenizer
from lm_eval17 import build_direct

probe_p, ck, out_p = sys.argv[1:4]; frac = float(sys.argv[4]) if len(sys.argv) > 4 else 0.2
PERMS = int(sys.argv[5]) if len(sys.argv) > 5 else 4; SHOTS = int(sys.argv[6]) if len(sys.argv) > 6 else 3
torch.cuda.set_per_process_memory_fraction(frac)
tok = Tokenizer.from_file(R + '/tok17/bpe65536_r1.json'); EOT = 0; L10 = 'ABCDEFGHIJ'
enc = lambda t: tok.encode(t, add_special_tokens=False).ids
LET = [enc(' ' + c) for c in L10]; assert all(len(x) == 1 for x in LET), LET
LET = [x[0] for x in LET]
rows = [json.loads(l) for l in open(probe_p)]


def opts_of(r):
    def wu(v, u):
        if not u: return v
        if v == '1' and u.endswith('s'): u = u[:-3] + 'f' if u.endswith('ves') else u[:-1]
        return f'{v} {u}'
    return [wu(r['answer'], r.get('unit', ''))] + [wu(w, r.get('unit', '')) for w in r['wrong']]


def lettered(q, opts, key=None):
    return f'Question: {q}\n' + '\n'.join(f'{L10[i]}. {o}' for i, o in enumerate(opts)) + '\nAnswer:' + (f' {L10[key]}' if key is not None else '')


def plain(q, ans=None):
    return f'Question: {q}\nAnswer:' + (f' {ans}' if ans is not None else '')


def shots_for(i, rng):
    other = [j for j, r in enumerate(rows) if r['family'] != rows[i]['family']]; return rng.sample(other, SHOTS) if SHOTS else []


def logits_last(model, seqs, bs=24):
    """Next-token log-probabilities after each sequence (left-truncated to 4000 tokens)."""
    out = [None] * len(seqs); order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]; batch = [seqs[i][-4000:] for i in idx]; L = max(map(len, batch))
        x = torch.tensor([s + [EOT] * (L - len(s)) for s in batch], device='cuda'); am = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in batch], device='cuda')
        lg = model(input_ids=x, attention_mask=am).logits
        for k, i in enumerate(idx): out[i] = torch.log_softmax(lg[k, len(batch[k]) - 1].float(), -1).cpu()
    return out


def loglik(model, ctxs, conts, bs=24):
    """Sum of log-probabilities of each continuation after its context."""
    seqs = [(c + t)[-4000:] for c, t in zip(ctxs, conts)]; out = [0.0] * len(seqs); order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]; batch = [seqs[i] for i in idx]; L = max(map(len, batch))
        x = torch.tensor([s + [EOT] * (L - len(s)) for s in batch], device='cuda'); am = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in batch], device='cuda')
        lp = torch.log_softmax(model(input_ids=x, attention_mask=am).logits[:, :-1].float(), -1).gather(-1, x[:, 1:, None])[..., 0]
        for k, i in enumerate(idx):
            n = len(conts[i]); e = len(batch[k]); out[i] = float(lp[k, e - 1 - n:e - 1].sum())
    return out


t0 = time.time(); model = build_direct(ck, R + '/kf7b65_cfg.json').eval()
letter_jobs, content_jobs = [], []                        # (question, order index, permutation) / (question, option index)
with torch.inference_mode():
    seqs = []; cctx = []; ccont = []
    for i, r in enumerate(rows):
        rng = random.Random(1000 + i); opts = opts_of(r); sh = shots_for(i, rng); pre_l = ''; pre_p = ''
        for j in sh:
            o = opts_of(rows[j]); p = list(range(len(o))); rng.shuffle(p)
            pre_l += lettered(rows[j]['q'], [o[x] for x in p], p.index(0)) + '\n\n'; pre_p += plain(rows[j]['q'], o[0]) + '\n\n'
        for k in range(PERMS):
            p = list(range(len(opts))); rng.shuffle(p)
            seqs.append([EOT] + enc(pre_l + lettered(r['q'], [opts[x] for x in p]))); letter_jobs.append((i, k, p))
        base = [EOT] + enc(pre_p + plain(r['q']))
        for x, o in enumerate(opts):
            cctx.append(base); ccont.append(enc(' ' + o)); content_jobs.append((i, x, len(o)))
    last = logits_last(model, seqs); ll = loglik(model, cctx, ccont)
pick = collections.defaultdict(list); pos_pick = collections.Counter(); pos_key = collections.Counter()
for (i, k, p), lp in zip(letter_jobs, last):
    c = max(range(len(p)), key=lambda x: float(lp[LET[x]])); pick[i].append(p[c]); pos_pick[L10[c]] += 1; pos_key[L10[p.index(0)]] += 1
best = {}; bestn = {}
for (i, x, n), v in zip(content_jobs, ll):
    if i not in best or v > best[i][0]: best[i] = (v, x)
    if i not in bestn or v / n > bestn[i][0]: bestn[i] = (v / n, x)
agg = collections.defaultdict(lambda: collections.Counter())
for i, r in enumerate(rows):
    for g in (r['family'], 'AREA ' + r['area'], 'ALL'):
        a = agg[g]; a['n'] += 1; a['letter'] += sum(x == 0 for x in pick[i]) / PERMS; a['stable'] += len(set(pick[i])) == 1; a['all_right'] += all(x == 0 for x in pick[i])
        a['content'] += bestn[i][1] == 0; a['content_raw'] += best[i][1] == 0; a['chance'] += 1 / (1 + len(r['wrong']))
res = {g: {k: round(100 * v / a['n'], 2) if k != 'n' else v for k, v in a.items()} for g, a in agg.items()}
json.dump(dict(model=ck, perms=PERMS, shots=SHOTS, results=res, position_chosen=dict(sorted(pos_pick.items())), position_of_key=dict(sorted(pos_key.items())),
               picks={i: pick[i] for i in pick}), open(out_p, 'w'), indent=1)
print('PROBE22', ck.split('/')[-1], f'{round(time.time() - t0)} s')
for g in sorted(res, key=lambda g: (not g.startswith('A'), g)):
    a = res[g]; print(f"  {g:34s} n {a['n']:4d}  letter {a['letter']:6.2f}  stable {a['stable']:6.2f}  all orders right {a['all_right']:6.2f}  content {a['content']:6.2f}  chance {a['chance']:6.2f}")
print('  position chosen', dict(sorted(pos_pick.items())), '| position of key', dict(sorted(pos_key.items())))
