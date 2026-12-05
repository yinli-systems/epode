"""Add FastVLLM (prompt logprobs only for the continuation rows + prefix-cache reads) to /opt/peer_eval/run_model.py.
Usage on the peer-eval pod: python3 patch_fast.py /opt/peer_eval/run_model.py"""
import sys

p = sys.argv[1]
s = open(p).read()
assert 'FastVLLM' not in s, 'already patched'
old = "from lm_eval.tasks import TaskManager\n"
new = '''from lm_eval.tasks import TaskManager
from lm_eval.models.utils import Collator
from tqdm import tqdm
from vllm import SamplingParams


class FastVLLM(VLLM):
    """lm-eval's vLLM loglikelihood, but each request asks vLLM for prompt logprobs only from the last context row on
    (prompt_logprob_start = ctxlen - 1) and reads the prefix cache (skip_reading_prefix_cache=False). Stock lm-eval scores every
    prompt row over the full vocabulary and, because prompt logprobs are requested, vLLM then skips the prefix cache, so a 5-shot
    4-option question recomputes its whole context 4 times. The continuation log-probs are the same quantities."""

    def _loglikelihood_tokens(self, requests, disable_tqdm=False):
        max_cxt_len = self.max_length - 1
        res = []
        re_ord = Collator(requests, sort_fn=lambda x: (-len(x[1] + x[2]), tuple(x[1] + x[2])))
        chunks = re_ord.get_batched(n=int(self.batch_size) if self.batch_size != "auto" else 0, batch_fn=None)
        pbar = tqdm(total=len(requests), disable=disable_tqdm, desc="Running loglikelihood requests (fast)")
        for chunk in chunks:
            inputs, ctxlens, sps = [], [], []
            for _, context_enc, continuation_enc in chunk:
                inp = (context_enc + continuation_enc)[-max_cxt_len:]
                ctxlen = len(context_enc) - max(0, len(context_enc) + len(continuation_enc) - max_cxt_len)
                inputs.append(inp)
                ctxlens.append(ctxlen)
                sps.append(SamplingParams(temperature=0, prompt_logprobs=1, max_tokens=1, detokenize=False,
                                          prompt_logprob_start=max(ctxlen - 1, 0), skip_reading_prefix_cache=False))
            outputs = self._model_generate(requests=inputs, generate=True, sampling_params=sps)
            for output, ctxlen, (cache_key, _, _), inp in zip(outputs, ctxlens, chunk, inputs, strict=True):
                answer = self._parse_logprobs(tokens=inp, outputs=output, ctxlen=ctxlen)
                res.append(answer)
                if cache_key is not None:
                    self.cache_hook.add_partial("loglikelihood", cache_key, answer)
                pbar.update(1)
        pbar.close()
        return re_ord.get_original(res)
'''
assert old in s
s = s.replace(old, new, 1)
old2 = "lm = VLLM(**kw)"
assert old2 in s
s = s.replace(old2, 'lm = (FastVLLM if os.environ.get("FASTLL", "1") == "1" else VLLM)(**kw)\nprint("LL_PATH", type(lm).__name__, flush=True)')
open(p, 'w').write(s)
print('patched')
