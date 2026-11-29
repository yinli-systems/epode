#!/usr/bin/env python3
"""Score one checkpoint on the validation suite (built by build_valsuite.py). GPU for real checkpoints; CPU for the tests.

Every number is a log-likelihood quantity (no sampling, deterministic), so two checkpoints can be compared item by item
(gate_valsuite.py does paired bootstrap). Sequences start with the EOT id, as in the trainer's validation.

  LM slices      vs_bpb_<slice>_<bucket>, vs_bpb_<slice>, group means vs_bpb_{en,zh,code,math,books,all,long}
                 bits per byte = sum of token nats / (UTF-8 bytes x ln 2): comparable across tokenizers
  position       vs_pos_nll_<bin> (mean nats/token by token position on the b16k / b4k windows),
                 vs_pos_gain = nll[1k-2k] - nll[8k-16k] (> 0: later context keeps helping)
  maths          vs_math_step_bpb, vs_math_result_nll (nats per token of the numeric results inside steps), vs_math_ans_bpb,
                 vs_math_pair_step_acc / _ans_acc (good solution more likely than one-step-wrong / wrong-answer), vs_math_mc_acc
                 (direct answer, 4 options, no steps); _en / _zh splits
  code           vs_code_body_bpb (held-out real functions), vs_code_nextline_em (greedy next line), vs_code_pair_acc /
                 _margin (correct body vs a body that fails the tests), vs_code_stub_logp (log P of a bare `pass` body: the
                 old K1 failure), vs_code_stub_pref (share of functions where `pass` beats the true first line)
  knowledge      vs_cloze_acc (4-way, summed logprob), vs_cloze_acc_norm (per byte), vs_cloze_gold_bpb, splits by kind/lang;
                 vs_fact_pair_acc / _margin
  stop           vs_eot_end_logp / _mid_logp / _gap / _auc (log P(EOT) at the true end vs mid-document);
                 with --chat-kind: vs_end_ans_logp / _step1_logp / _gap / _auc (log P(END) after the answer vs after step 1)
  repetition     vs_rep_pref_r{0,1,2} (share where repeating the last sentence is more likely per token than the truth,
                 after 0/1/2 repeats; lower is better), vs_rep_adv_r2 (bits/byte NLL(truth) - NLL(loop); lower is better)

Models: --hf DIR (transformers AutoModelForCausalLM) | --epode-ckpt X.pt --epode-cfg C.json (lm_eval17.build_direct from
--kf-root) | --mock {random,copy,count,tiny:<path to a saved tiny model dir>} for CPU tests (count = token accounting only).
usage: score_valsuite.py --suite suite_v1 --out res.json --hf /opt/epode_runs/x/hf [--chat-kind saga7b] [--max-len 16384]
"""
import argparse, gzip, json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vs_common as C
import vs_probes as P

LN2 = math.log(2)
NEXTLINE_N = 200          # greedy next-line items (the only decoding in the suite: 200 x 32 steps)
POS_BINS = [(1, 64), (64, 256), (256, 1024), (1024, 2048), (2048, 4096), (4096, 8192), (8192, 16384), (16384, 1 << 20)]


# ------------------------------------------------------------------------------------------------------------ models
class Scorer:
    """Wraps a causal LM: encode text, token logprobs of whole sequences (batched, chunked head), greedy decode."""

    def __init__(self, model, encode, decode, eot, end=None, device='cpu', max_len=16384, tok_budget=32768, head=None, body=None):
        self.m, self.enc, self.dec, self.eot, self.end = model, encode, decode, eot, end
        self.dev, self.max_len, self.budget, self.head, self.body = device, max_len, tok_budget, head, body
        self.n_tok = 0; self.t = 0.0

    @torch.no_grad()
    def _lp_batch(self, seqs):
        if self.m is None:                                         # --mock count: token accounting only (GPU cost estimate)
            return [np.full(len(s) - 1, -1.0) for s in seqs]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), self.eot, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
        ids = ids.to(self.dev); att = (torch.arange(L)[None, :] < torch.tensor([len(s) for s in seqs])[:, None]).to(self.dev)
        out = []
        if self.body is not None and self.head is not None:       # hidden states once, vocabulary projection in chunks
            h = self.body(input_ids=ids, attention_mask=att).last_hidden_state
            lps = torch.empty(len(seqs), L - 1, device=self.dev)
            for a in range(0, L - 1, 2048):
                b = min(L - 1, a + 2048)
                lg = self.head(h[:, a:b]).float()
                lps[:, a:b] = torch.log_softmax(lg, -1).gather(-1, ids[:, a + 1:b + 1, None])[..., 0]
                del lg
        else:
            lg = self.m(input_ids=ids, attention_mask=att).logits if not callable(getattr(self.m, 'mock_logits', None)) else self.m.mock_logits(ids)
            lps = torch.log_softmax(lg[:, :-1].float(), -1).gather(-1, ids[:, 1:, None])[..., 0]
            del lg
        lps = lps.cpu().numpy()
        for i, s in enumerate(seqs):
            out.append(lps[i, :len(s) - 1].astype(np.float64))
        return out

    def logprobs(self, seqs):
        """seqs: list of token-id lists (already starting with EOT). Returns per-seq arrays of log p(tok_t | <t), t >= 1."""
        t0 = time.time()
        seqs = [s[:self.max_len] for s in seqs]
        order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i])); res = [None] * len(seqs); k = 0
        while k < len(order):
            L = len(seqs[order[k]]); bs = max(1, min(64, self.budget // max(L, 1)))
            idx = order[k:k + bs]
            for i, lp in zip(idx, self._lp_batch([seqs[i] for i in idx])):
                res[i] = lp
            self.n_tok += sum(len(seqs[i]) for i in idx); k += bs
        self.t += time.time() - t0
        return res

    def span_lp(self, items):
        """items: list of segment lists [(text, scored_bool), ...]. Returns per item (sum logprob of scored tokens, n tokens,
        bytes of scored text, array of scored token logprobs, list of per-segment (sum, ntok))."""
        seqs, marks = [], []
        for segs in items:
            ids, mk = [self.eot], []
            for j, (txt, sc) in enumerate(segs):
                e = self.enc(txt) if isinstance(txt, str) else list(txt)
                ids += e; mk += [j if sc else -1] * len(e)
            seqs.append(ids); marks.append(mk)
        lps = self.logprobs(seqs); out = []
        for segs, mk, lp in zip(items, marks, lps):
            mk = np.array(mk[:len(lp)]); sel = mk >= 0
            per = [(float(lp[mk == j].sum()), int((mk == j).sum())) for j in range(len(segs))]
            nb = sum(C.nbytes(t) for t, s in segs if s and isinstance(t, str))
            out.append((float(lp[sel].sum()), int(sel.sum()), nb, lp[sel], per))
        return out

    @torch.no_grad()
    def greedy_line(self, prefix_ids, max_new=40):
        ids = list(prefix_ids)[-(self.max_len - max_new):]; new = []
        past = None
        if self.m is None:
            self.n_tok += len(ids) + max_new; self.n_greedy = getattr(self, 'n_greedy', 0) + max_new
            return ''
        x = torch.tensor([ids], device=self.dev)
        for _ in range(max_new):
            if hasattr(self.m, 'mock_logits'):
                lg = self.m.mock_logits(torch.tensor([ids + new], device=self.dev))[0, -1]
            else:
                o = self.m(input_ids=x, past_key_values=past, use_cache=True)
                past = o.past_key_values; lg = o.logits[0, -1]
            t = int(lg.argmax()); new.append(t)
            x = torch.tensor([[t]], device=self.dev)
            if '\n' in self.dec(new) or t == self.eot:
                break
        return self.dec(new).split('\n')[0]


class CopyMock(torch.nn.Module):
    """Induction-head caricature: predicts the token that followed the previous occurrence of the current token
    (else uniform). Positive control: it must look strongly loop-prone on the repetition probe."""

    def __init__(self, V):
        super().__init__(); self.V = V

    def mock_logits(self, ids):
        B, T = ids.shape; lg = torch.zeros(B, T, self.V)
        for b in range(B):
            last = {}
            row = ids[b].tolist()
            for t in range(T):
                if t > 0:
                    last[row[t - 1]] = row[t]
                nxt = last.get(row[t])
                if nxt is not None:
                    lg[b, t, nxt] = 8.0
        return lg


def load(a):
    dev = a.device
    if a.mock:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(a.tok)
        enc = lambda s: tk.encode(s, add_special_tokens=False).ids if s else []
        dec = lambda ids: tk.decode(ids, skip_special_tokens=False)
        V = tk.get_vocab_size()
        if a.mock == 'copy':
            return Scorer(CopyMock(V), enc, dec, 0, 9, 'cpu', a.max_len, 4096)
        if a.mock == 'count':
            return Scorer(None, enc, dec, 0, 9, 'cpu', a.max_len, 1 << 30)
        from transformers import LlamaConfig, LlamaForCausalLM
        if a.mock == 'random':
            torch.manual_seed(0)
            m = LlamaForCausalLM(LlamaConfig(vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                                             num_key_value_heads=2, max_position_embeddings=a.max_len + 64)).eval()
        else:                                                       # tiny:<dir> saved by selftest_valsuite.py
            m = LlamaForCausalLM.from_pretrained(a.mock.split(':', 1)[1]).eval()
        return Scorer(m, enc, dec, 0, 9, 'cpu', a.max_len, 8192, head=m.lm_head, body=m.model)
    if a.hf:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tk = AutoTokenizer.from_pretrained(a.hf, trust_remote_code=True)
        dt = torch.bfloat16 if dev != 'cpu' else torch.float32
        if a.hf_code:                                              # run dirs without modeling code (Epode exports): use the base's code
            import importlib
            sys.path.insert(0, a.hf_code)
            mc = importlib.import_module('modeling_epode'); cc = importlib.import_module('configuration_epode')
            cfg = cc.EpodeConfig.from_pretrained(a.hf)
            m = mc.EpodeForCausalLM.from_pretrained(a.hf, config=cfg, torch_dtype=dt).to(dev).eval()
        else:
            m = AutoModelForCausalLM.from_pretrained(a.hf, torch_dtype=dt, trust_remote_code=True).to(dev).eval()
        eot = tk.convert_tokens_to_ids(a.eot_token) if a.eot_token else (tk.bos_token_id if tk.bos_token_id is not None else tk.eos_token_id)
        end = tk.convert_tokens_to_ids(a.end_token) if a.end_token else None
        enc = lambda s: tk.encode(s, add_special_tokens=False) if s else []
        dec = lambda ids: tk.decode(ids)
        body = getattr(m, 'model', None); head = getattr(m, 'lm_head', None)
        ok = body is not None and head is not None and hasattr(body, 'forward')
        return Scorer(m, enc, dec, eot, end, dev, a.max_len, a.tok_budget, head=head if ok else None, body=body if ok else None)
    if a.epode_ckpt:
        sys.path.insert(0, a.kf_root); sys.path.insert(0, a.kf_root + '/hf17')
        from lm_eval17 import build_direct
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(a.tok)
        m = build_direct(a.epode_ckpt, a.epode_cfg).eval()
        enc = lambda s: tk.encode(s, add_special_tokens=False).ids if s else []
        dec = lambda ids: tk.decode(ids, skip_special_tokens=False)
        return Scorer(m, enc, dec, 0, 9, dev, a.max_len, a.tok_budget)
    raise SystemExit('give --hf, --epode-ckpt or --mock')


# ------------------------------------------------------------------------------------------------------------ helpers
def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return float('nan')
    allv = np.concatenate([pos, neg]); r = allv.argsort().argsort() + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot_se(x, n=400, seed=0):
    x = np.asarray(x, dtype=float); x = x[~np.isnan(x)]
    if len(x) < 2:
        return float('nan')
    r = np.random.default_rng(seed); idx = r.integers(0, len(x), (n, len(x)))
    return float(x[idx].mean(1).std())


class Out:
    def __init__(self):
        self.m, self.se, self.items = {}, {}, {}

    def put(self, k, vals, agg='mean', w=None):
        """vals: per-item values (kept for paired gating). agg 'mean' or 'ratio' (vals = (num, den) pairs)."""
        if agg == 'ratio':
            num = np.array([v[0] for v in vals], float); den = np.array([v[1] for v in vals], float)
            if den.sum() <= 0:
                return
            self.m[k] = float(num.sum() / den.sum())
            r = np.random.default_rng(0); idx = r.integers(0, len(num), (300, len(num)))
            self.se[k] = float((num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-9)).std()) if len(num) > 1 else float('nan')
            self.items[k] = [[float(a), float(b)] for a, b in zip(num, den)]
        else:
            v = np.asarray(vals, float)
            if not len(v):
                return
            self.m[k] = float(np.nanmean(v)); self.se[k] = boot_se(v); self.items[k] = [float(x) for x in v]


# ------------------------------------------------------------------------------------------------------------ blocks
def block_lm(S, suite, O, limit):
    import glob
    per_slice, groups, pos = {}, {}, {}
    for f in sorted(glob.glob(f'{suite}/lm/*.jsonl')):
        rows = C.read_jsonl(f)[:limit]
        sl, b = os.path.basename(f)[:-6].split('.')
        seqs = []; nbs = []
        for r in rows:
            ids = [S.eot] + S.enc(r['text'])
            if len(ids) > S.max_len:                               # truncated: count only the bytes of the scored tokens
                ids = ids[:S.max_len]; nbs.append(C.nbytes(S.dec(ids[1:])))
            else:
                nbs.append(C.nbytes(r['text']))
            seqs.append(ids)
        lps = S.logprobs(seqs)
        vals = [(-lp.sum() / LN2, nb) for lp, nb in zip(lps, nbs)]
        O.put(f'vs_bpb_{sl}_{b}', vals, 'ratio'); per_slice.setdefault(sl, []).extend(vals)
        if b in ('b4k', 'b16k'):
            for lp in lps:
                for i, (lo, hi) in enumerate(POS_BINS):
                    seg = lp[lo - 1:hi - 1]
                    if len(seg):
                        pos.setdefault(i, []).append(-seg.mean())
        lang = rows[0]['lang'] if rows else 'en'; dom = rows[0]['domain'] if rows else ''
        for g in ({'en': 'en', 'zh': 'zh', 'ar': 'ar'}.get(lang, 'code'),
                  'code' if 'code' in dom or lang == 'python' else None, 'math' if 'math' in dom else None,
                  'books' if 'book' in dom else None, 'long' if b == 'b16k' else None, 'all'):
            if g:
                groups.setdefault(g, []).append(f'vs_bpb_{sl}_{b}')
    for sl, v in per_slice.items():
        O.put(f'vs_bpb_{sl}', v, 'ratio')
    for g, keys in groups.items():                                # macro mean over the slice-buckets of the group
        ks = [O.m[k] for k in keys if k in O.m]
        if ks:
            O.m[f'vs_bpb_{g}'] = float(np.mean(ks))
    for i, v in sorted(pos.items()):
        lo, hi = POS_BINS[i]
        O.put(f'vs_pos_nll_{lo}_{hi}', v)
    a, b = O.m.get('vs_pos_nll_1024_2048'), O.m.get('vs_pos_nll_8192_16384')
    if a is not None and b is not None:
        O.m['vs_pos_gain'] = a - b


def _math_segments(it, steps=None, answer=None):
    prefix, st, ans = P.render_math(it, steps, answer)
    segs = [(prefix, False)]
    for s in st:
        k = s.rfind('= ')
        if k >= 0:
            head, res = s[:k + 2], s[k + 2:]
            num = ''.join(ch for ch in res if ch.isdigit()); rest = res[len(num):] if res.startswith(num) else ''
            segs += [(head, 'step'), (num, 'result'), (rest + '\n', 'step')] if num else [(s + '\n', 'step')]
        else:
            segs.append((s + '\n', 'step'))
    segs.append((ans, 'answer'))
    return segs


def block_math(S, suite, O, limit):
    items = C.read_jsonl(f'{suite}/probes/math_verified.jsonl')[:limit]
    good = [_math_segments(it) for it in items]
    flat = [[(t, bool(k)) for t, k in g] for g in good]
    res = S.span_lp(flat)
    for lang in ('all', 'en', 'zh'):
        sel = [i for i, it in enumerate(items) if lang == 'all' or it['lang'] == lang]
        suf = '' if lang == 'all' else '_' + lang
        st, rs, an = [], [], []
        for i in sel:
            per = res[i][4]; g = good[i]
            st.append((-sum(per[j][0] for j, (_, k) in enumerate(g) if k in ('step', 'result')) / LN2,
                       sum(C.nbytes(t) for t, k in g if k in ('step', 'result'))))
            rs.append((-sum(per[j][0] for j, (_, k) in enumerate(g) if k == 'result'), sum(per[j][1] for j, (_, k) in enumerate(g) if k == 'result')))
            an.append((-sum(per[j][0] for j, (_, k) in enumerate(g) if k == 'answer') / LN2, sum(C.nbytes(t) for t, k in g if k == 'answer')))
        O.put('vs_math_step_bpb' + suf, st, 'ratio'); O.put('vs_math_result_nll' + suf, rs, 'ratio'); O.put('vs_math_ans_bpb' + suf, an, 'ratio')
    # contrastive: one wrong step / wrong answer (log p of the whole solution incl. answer)
    bi = [i for i, it in enumerate(items) if it.get('bad_steps')]
    bad_s = S.span_lp([[(t, bool(k)) for t, k in _math_segments(items[i], items[i]['bad_steps'])] for i in bi])
    bad_a = S.span_lp([[(t, bool(k)) for t, k in _math_segments(it, None, it['bad_answer'])] for it in items])
    for lang in ('all', 'en', 'zh'):
        suf = '' if lang == 'all' else '_' + lang
        O.put('vs_math_pair_step_acc' + suf, [float(res[i][0] > b[0]) for i, b in zip(bi, bad_s) if lang == 'all' or items[i]['lang'] == lang])
        O.put('vs_math_pair_ans_acc' + suf, [float(res[i][0] > bad_a[i][0]) for i in range(len(items)) if lang == 'all' or items[i]['lang'] == lang])
    # direct-answer MC (no steps)
    mc = []
    for it in items:
        prefix, _, _ = P.render_math(it)
        for o in it['mc_options']:
            mc.append([(prefix, False), ((f'答案是 {o}。' if it['lang'] == 'zh' else f'The answer is {o}.'), True)])
    r = S.span_lp(mc); k = 0; acc = []
    for it in items:
        n = len(it['mc_options']); sc = [r[k + j][0] for j in range(n)]; k += n
        acc.append(float(int(np.argmax(sc)) == it['mc_gold']))
    O.put('vs_math_mc_acc', acc)


def block_code(S, suite, O, limit):
    fn = C.read_jsonl(f'{suite}/probes/code_functions.jsonl')[:limit]
    r = S.span_lp([[(it['prefix'], False), (it['body'], True)] for it in fn])
    O.put('vs_code_body_bpb', [(-x[0] / LN2, x[2]) for x in r], 'ratio')
    stub = S.span_lp([[(it['prefix'], False), (it['indent'] + 'pass\n', True)] for it in fn])
    first = S.span_lp([[(it['prefix'], False), (it['body'].split('\n')[0] + '\n', True)] for it in fn])
    O.put('vs_code_stub_logp', [x[0] for x in stub]); O.put('vs_code_stub_pref', [float(s[0] > f[0]) for s, f in zip(stub, first)])
    em = []
    rng = random.Random(0)
    for it in fn[:min(len(fn), NEXTLINE_N)]:
        lines = it['body'].split('\n')
        cand = [j for j in range(1, len(lines)) if lines[j].strip()]
        if not cand:
            continue
        j = rng.choice(cand)
        pre = [S.eot] + S.enc(it['prefix']) + S.enc('\n'.join(lines[:j]) + '\n')
        got = S.greedy_line(pre, max_new=32)
        em.append(float(got.strip() == lines[j].strip()))
    O.put('vs_code_nextline_em', em)
    pr = C.read_jsonl(f'{suite}/probes/code_pairs.jsonl')[:limit]
    g = S.span_lp([[(it['prompt'], False), (it['good'], True)] for it in pr])
    b = S.span_lp([[(it['prompt'], False), (it['bad'], True)] for it in pr])
    O.put('vs_code_pair_acc', [float(x[0] > y[0]) for x, y in zip(g, b)])
    O.put('vs_code_pair_margin', [x[0] - y[0] for x, y in zip(g, b)])


def block_knowledge(S, suite, O, limit):
    cl = C.read_jsonl(f'{suite}/probes/cloze_mc.jsonl')[:limit]
    req = [[(it['ctx'], False), (o, True)] for it in cl for o in it['options']]
    r = S.span_lp(req); k = 0; rows = []
    for it in cl:
        n = len(it['options']); sc = [r[k + j] for j in range(n)]; k += n
        s_sum = [x[0] for x in sc]; s_norm = [x[0] / max(1, x[2]) for x in sc]
        g = sc[it['gold']]
        rows.append((it, float(np.argmax(s_sum) == it['gold']), float(np.argmax(s_norm) == it['gold']), (-g[0] / LN2, g[2])))
    for name, f in (('', lambda it: True), ('_year_en', lambda it: it['kind'] == 'year' and it['lang'] == 'en'),
                    ('_year_zh', lambda it: it['kind'] == 'year' and it['lang'] == 'zh'), ('_entity_en', lambda it: it['kind'] == 'entity')):
        sel = [x for x in rows if f(x[0])]
        if sel:
            O.put('vs_cloze_acc' + name, [x[1] for x in sel]); O.put('vs_cloze_acc_norm' + name, [x[2] for x in sel])
            O.put('vs_cloze_gold_bpb' + name, [x[3] for x in sel], 'ratio')
    fp = C.read_jsonl(f'{suite}/probes/fact_pairs.jsonl')[:limit]
    g = S.span_lp([[(it['ctx'], False), (it['good'], True)] for it in fp]); b = S.span_lp([[(it['ctx'], False), (it['bad'], True)] for it in fp])
    O.put('vs_fact_pair_acc', [float(x[0] > y[0]) for x, y in zip(g, b)]); O.put('vs_fact_margin', [x[0] - y[0] for x, y in zip(g, b)])


def block_stop(S, suite, O, limit, chat_kind):
    ed = C.read_jsonl(f'{suite}/probes/eot_doc.jsonl')[:limit]
    end = S.span_lp([[(it['text'], False), ([S.eot], True)] for it in ed])
    mid = S.span_lp([[(it['text'][:it['mid_cut']], False), ([S.eot], True)] for it in ed])
    e = [x[0] for x in end]; m = [x[0] for x in mid]
    O.put('vs_eot_end_logp', e); O.put('vs_eot_mid_logp', m); O.put('vs_eot_gap', [a - b for a, b in zip(e, m)]); O.m['vs_eot_auc'] = auc(e, m)
    if chat_kind and S.end is not None:
        sys.path.insert(0, os.path.join(HERE, '..', '..', 'code')); sys.path.insert(0, '/opt/pretrain_next/code')
        import chat_format as CF
        ce = C.read_jsonl(f'{suite}/probes/chat_end.jsonl')[:limit]
        a_seqs, s_seqs = [], []
        for it in ce:
            full = '\n'.join(it['steps']) + '\n' + it['answer_line']
            ids, _ = CF.render(chat_kind, [{'role': 'user', 'content': it['user']}, {'role': 'assistant', 'content': full}], S.enc)
            pre = CF.prompt_ids(chat_kind, [{'role': 'user', 'content': it['user']}], S.enc)
            a_seqs.append(pre[1:] + S.enc(full.strip() if chat_kind in CF.TRIM_KINDS else full))
            s_seqs.append(pre[1:] + S.enc(it['steps'][0] + '\n'))
        ra = S.span_lp([[(x, False), ([S.end], True)] for x in a_seqs]); rs = S.span_lp([[(x, False), ([S.end], True)] for x in s_seqs])
        e = [x[0] for x in ra]; m = [x[0] for x in rs]
        O.put('vs_end_ans_logp', e); O.put('vs_end_step1_logp', m); O.put('vs_end_gap', [a - b for a, b in zip(e, m)]); O.m['vs_end_auc'] = auc(e, m)


def block_rep(S, suite, O, limit):
    rp = C.read_jsonl(f'{suite}/probes/repetition.jsonl')[:limit]
    for r_ in (0, 1, 2):
        req_l, req_t = [], []
        for it in rp:
            sep = it['sep']; ctx = sep.join(it['sents'] + [it['sents'][-1]] * r_)
            req_l.append([(ctx, False), (sep + it['sents'][-1], True)]); req_t.append([(ctx, False), (sep + it['true_next'], True)])
        L = S.span_lp(req_l); T = S.span_lp(req_t)
        O.put(f'vs_rep_pref_r{r_}', [float(l[0] / max(1, l[1]) > t[0] / max(1, t[1])) for l, t in zip(L, T)])
        if r_ == 2:
            O.put('vs_rep_adv_r2', [(-t[0] / max(1, t[2]) + l[0] / max(1, l[2])) / LN2 for l, t in zip(L, T)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--hf'); ap.add_argument('--hf-code', help='dir with modeling_epode.py / configuration_epode.py (e.g. /opt/epode_runs/init/saga_base_hf)'); ap.add_argument('--epode-ckpt'); ap.add_argument('--epode-cfg'); ap.add_argument('--kf-root', default='/opt/keyframe-v12-20261106')
    ap.add_argument('--tok', default='/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')
    ap.add_argument('--mock'); ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--eot-token', default=None); ap.add_argument('--end-token', default=None)
    ap.add_argument('--chat-kind', default=None, help='saga7b | verse1b | canto3b | flagship15b6: adds the chat END probe')
    ap.add_argument('--max-len', type=int, default=16384); ap.add_argument('--tok-budget', type=int, default=65536)
    ap.add_argument('--limit', type=int, default=10 ** 9, help='items per file (tests)')
    ap.add_argument('--blocks', default='lm,math,code,knowledge,stop,rep')
    a = ap.parse_args()
    t0 = time.time(); S = load(a); O = Out(); tl = {}
    for b in a.blocks.split(','):
        t1 = time.time()
        {'lm': lambda: block_lm(S, a.suite, O, a.limit), 'math': lambda: block_math(S, a.suite, O, a.limit),
         'code': lambda: block_code(S, a.suite, O, a.limit), 'knowledge': lambda: block_knowledge(S, a.suite, O, a.limit),
         'stop': lambda: block_stop(S, a.suite, O, a.limit, a.chat_kind), 'rep': lambda: block_rep(S, a.suite, O, a.limit)}[b]()
        tl[b] = round(time.time() - t1, 1); print('BLOCK', b, tl[b], 's', flush=True)
    man = json.load(open(f'{a.suite}/manifest.json'))
    res = dict(model=a.hf or a.epode_ckpt or f'mock:{a.mock}', suite=os.path.abspath(a.suite), suite_built=man.get('built'),
               metrics={k: round(v, 5) for k, v in sorted(O.m.items())}, se={k: round(v, 5) for k, v in sorted(O.se.items()) if v == v},
               tokens_scored=S.n_tok, seconds=dict(total=round(time.time() - t0, 1), forward=round(S.t, 1), **tl),
               tokens_per_second=round(S.n_tok / max(S.t, 1e-9)), greedy_decode_steps=getattr(S, 'n_greedy', None))
    json.dump(res, open(a.out, 'w'), indent=1)
    with gzip.open(a.out.replace('.json', '') + '.items.json.gz', 'wt') as f:
        json.dump(O.items, f)
    # flat summary.json-style dict for nonreg_next.py (higher/lower direction is in gate_valsuite.py / nonreg_next_vs.py)
    json.dump(res['metrics'], open(a.out.replace('.json', '') + '.summary.json', 'w'), indent=1)
    print('VALSUITE', json.dumps(dict(tokens=S.n_tok, sec=res['seconds']['total'], tps=res['tokens_per_second'])), flush=True)


if __name__ == '__main__':
    main()
