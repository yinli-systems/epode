"""fast_ll.py.

FastHFLM = lm-eval's HFLM with one method replaced: _loglikelihood_tokens. Everything else is unchanged: prompts, few-shot examples,
tokenisation (HFLM._encode_pair, BOS), metrics and aggregation. So the scores are lm-eval's scores; only the arithmetic is shared.

Why it is faster: a multiple-choice question sends K requests (context, option_k) with the SAME context. Stock HFLM runs every request
as its own sequence (it only shares logits when the option is a single token), so a 5-shot MMLU cloze question costs 4 forwards over a
~700-token prompt. Here:
  1 prefix pass: each distinct context once, LEFT-padded into a batch, use_cache=True, logits of the last position only
    (= the distribution of every option's first token);
  2 option pass: the cached keys/values are gathered per (question, option) row, and only option[:-1] is run on top of them
    (option tokens 2..n). Option logits are scored with the same log_softmax / argmax as HFLM.
Exactness: with left padding every row's context ends at the same slot, so the option tokens are contiguous with their context and
slot distance = real token distance: the sliding-window mask (window 1024) and RoPE positions (explicit position_ids) are exactly the
ones of the unpadded single sequence. Padding keys are masked. Requests longer than max_length + 1 (lm-eval truncates from the left)
and empty contexts/options go to the stock HFLM path.

Knobs: FL_TOK_CTX (context tokens per prefix pass, default 16384 = the port's MoE bmm-path limit), FL_TOK_OPT (option tokens per
option pass, default 8192)."""
import os
from collections import OrderedDict
import torch
import torch.nn.functional as F
from tqdm import tqdm
from lm_eval.models.huggingface import HFLM
from transformers.cache_utils import DynamicCache

TOK_CTX = int(os.environ.get("FL_TOK_CTX", "16384"))
TOK_OPT = int(os.environ.get("FL_TOK_OPT", "8192"))


def _kv(cache):
    if hasattr(cache, "layers"):
        return [(l.keys, l.values) for l in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


class FastHFLM(HFLM):
    def _loglikelihood_tokens(self, requests, disable_tqdm=False, override_bs=None):
        n = len(requests); res = [None] * n; dev = self.device; m = self.model
        stock = [i for i, (_, c, t) in enumerate(requests) if len(c) == 0 or len(t) == 0 or len(c) + len(t) > self.max_length + 1]
        if stock:
            for i, r in zip(stock, super()._loglikelihood_tokens([requests[i] for i in stock], disable_tqdm=True, override_bs=override_bs)):
                res[i] = r
        G = OrderedDict()
        for i, (_, c, t) in enumerate(requests):
            if res[i] is None:
                G.setdefault(tuple(c), []).append(i)
        ctxs = sorted(G, key=len, reverse=True)
        bar = tqdm(total=len(ctxs), disable=disable_tqdm or self.rank != 0, desc="fast loglikelihood (contexts)")
        b = 0
        while b < len(ctxs):
            T = len(ctxs[b]); batch = ctxs[b:b + max(1, TOK_CTX // T)]; b += len(batch); B = len(batch)
            ids = torch.zeros(B, T, dtype=torch.long); am = torch.zeros(B, T, dtype=torch.long); pos = torch.zeros(B, T, dtype=torch.long)
            for r, c in enumerate(batch):
                L = len(c); ids[r, T - L:] = torch.tensor(c); am[r, T - L:] = 1; pos[r, T - L:] = torch.arange(L)
            am_cpu = am; ids, am, pos = ids.to(dev), am.to(dev), pos.to(dev)
            with torch.no_grad():
                out = m(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=True, logits_to_keep=1)
            first = F.log_softmax(out.logits[:, -1].float(), dim=-1)                      # (B, V): every option's first token
            kv = _kv(out.past_key_values); del out
            rows = [(i, r) for r, c in enumerate(batch) for i in G[c]]
            part = {}
            for i, r in rows:
                t0 = requests[i][2][0]
                part[i] = [first[r, t0].item(), bool(first[r].argmax().item() == t0)]
            multi = sorted([(i, r) for i, r in rows if len(requests[i][2]) > 1], key=lambda x: -len(requests[x[0]][2]))
            k = 0
            while k < len(multi):
                C = len(requests[multi[k][0]][2]) - 1
                chunk = multi[k:k + max(1, TOK_OPT // C)]; k += len(chunk); R = len(chunk)
                sel = torch.tensor([r for _, r in chunk], device=dev)
                cache = DynamicCache()
                for li, (K, V) in enumerate(kv):
                    cache.update(K.index_select(0, sel), V.index_select(0, sel), li)
                inp = torch.zeros(R, C, dtype=torch.long); am2 = torch.zeros(R, T + C, dtype=torch.long); pos2 = torch.zeros(R, C, dtype=torch.long)
                for j, (i, r) in enumerate(chunk):
                    t = requests[i][2]; L = len(batch[r]); n1 = len(t) - 1
                    inp[j, :n1] = torch.tensor(t[:-1]); am2[j, :T] = am_cpu[r]; am2[j, T:T + n1] = 1
                    pos2[j] = L + torch.arange(C)
                inp, am2, pos2 = inp.to(dev), am2.to(dev), pos2.to(dev)
                with torch.no_grad():
                    lg = m(input_ids=inp, attention_mask=am2, position_ids=pos2, past_key_values=cache, use_cache=True).logits
                del cache
                for j, (i, r) in enumerate(chunk):
                    t = requests[i][2]; tgt = torch.tensor(t[1:], device=dev)
                    lp = F.log_softmax(lg[j, :len(t) - 1].float(), dim=-1)
                    part[i][0] += lp.gather(-1, tgt[:, None]).sum().item()
                    part[i][1] = part[i][1] and bool((lp.argmax(-1) == tgt).all().item())
                del lg
            for i, _ in rows:
                res[i] = (part[i][0], part[i][1])
                self.cache_hook.add_partial("loglikelihood", requests[i][0], res[i])
            del kv
            bar.update(len(batch))
        bar.close()
        return res
