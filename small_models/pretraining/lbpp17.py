#!/usr/bin/env python3
"""LBPP (CohereForAI/lbpp, python, 162 problems; held-out, in the decontamination index) for base models.

Prompt (same for us and every competitor): a fixed import prelude, the task as a module docstring, the function
signature; the model completes the body (greedy, stops at the next top-level statement). Code = prelude + signature +
completion, run against the dataset's test_list in the pt_exec sandbox (pass@1, greedy). The dataset's completion /
test fields are base64 + zlib + pickle: decoded with an unpickler that refuses every class.
usage: lbpp17.py (--hf MODEL_ID | --ckpt X.pt --cfg CFG --tok TOK) --out out.json [--limit N] [--batch 8] [--mem-frac F]
"""
import argparse, base64, io, json, multiprocessing as mp, os, pickle, re, sys, time, zlib
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PRELUDE = 'import math\nimport re\nimport heapq\nimport itertools\nimport collections\nfrom collections import defaultdict, deque, Counter\nfrom typing import List, Dict, Tuple, Optional, Set, Any\nimport numpy as np\n'
STOPS = ['\ndef ', '\nclass ', '\nif __name__', '\nprint(', '\n#', '\n"""', '\nassert ']


class Safe(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f'refused {module}.{name}')


def dec(s):
    v = Safe(io.BytesIO(zlib.decompress(base64.b64decode(s)))).load()
    return json.loads(v) if isinstance(v, str) else v


def items():
    from hf17load import ld
    out = []
    for r in ld('CohereForAI/lbpp', 'python', 'test'):
        out.append(dict(uid=r['task_id'], instruction=r['instruction'].strip(), signature=r['signature'].strip(), tests=dec(r['test_list'])))
    return out


def prompt(it):
    return PRELUDE + '\n\n"""' + it['instruction'] + '"""\n' + it['signature'] + '\n'


def trim(text):
    cut = len(text)
    for s in STOPS:
        k = text.find(s)
        if k != -1:
            cut = min(cut, k)
    return text[:cut]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hf'); ap.add_argument('--ckpt'); ap.add_argument('--cfg'); ap.add_argument('--tok')
    ap.add_argument('--out', required=True); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--max-new', type=int, default=512); ap.add_argument('--mem-frac', type=float, default=0)
    a = ap.parse_args()
    if a.mem_frac:
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    torch.backends.cuda.enable_cudnn_sdp(False)
    from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast
    if a.hf:
        tok = AutoTokenizer.from_pretrained(a.hf); model = AutoModelForCausalLM.from_pretrained(a.hf, dtype=torch.bfloat16).cuda().eval()
    else:
        from lm_eval17 import build_direct
        tok = PreTrainedTokenizerFast(tokenizer_file=a.tok, bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
        model = build_direct(a.ckpt, a.cfg)
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    its = items()[:a.limit or None]
    t0 = time.time(); gens = []
    for i in range(0, len(its), a.batch):
        batch = its[i:i + a.batch]; ps = [prompt(it) for it in batch]
        enc = tok(ps, return_tensors='pt', padding=True).to('cuda'); enc.pop('token_type_ids', None)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for j, it in enumerate(batch):
            gens.append(trim(tok.decode(out[j, enc['input_ids'].shape[1]:], skip_special_tokens=True)))
        print(f'generated {min(i + a.batch, len(its))}/{len(its)} {round(time.time() - t0)}s', flush=True)
    import pt_exec
    lines = [json.dumps(dict(uid=it['uid'], code=PRELUDE + it['signature'] + '\n' + g, tests=it['tests'] + ['assert True'] * 2)) for it, g in zip(its, gens)]
    with mp.get_context('spawn').Pool(8) as pool:
        res = pool.map(pt_exec.run, lines)
    passed = sum(s == 'pass' for _, s in res)
    out = dict(model=a.hf or a.ckpt, n=len(its), pass_at_1=round(100 * passed / max(1, len(its)), 2), seconds=round(time.time() - t0),
               results=[dict(uid=u, status=s) for u, s in res], samples=[dict(uid=it['uid'], completion=g) for it, g in zip(its[:20], gens[:20])])
    json.dump(out, open(a.out, 'w'), indent=1)
    print(f'LBPP pass@1 {out["pass_at_1"]} ({passed}/{len(its)}) {out["seconds"]}s', flush=True)


if __name__ == '__main__':
    main()
