"""Throughput / latency benchmark of Saga under vLLM: configs bf16-eager (old eval setting), bf16+CUDA graphs, fp8+CUDA graphs.
Offline throughput with 1024 chat prompts (256 new tokens), single-stream decode latency, and 16k-context prefill.
usage: bench_serve.py HFX OUT.json"""
import json, sys, time, gc, torch
from vllm import LLM, SamplingParams
import chat_format as CF
H, OUT = sys.argv[1], sys.argv[2]
enc = CF.encoder('saga7b'); STOP = [CF.END_ID['saga7b'], CF.EOT_ID['saga7b']]
us = [json.loads(l)['users'][0] for f in ['mt_bench', 'empathy_en', 'empathy_zh', 'zh_chat'] for l in open(f'/opt/chat17/evalsets/{f}.jsonl')]
P = [{'prompt_token_ids': CF.prompt_ids('saga7b', [{'role': 'user', 'content': us[i % len(us)] + f' ({i})'}], enc)} for i in range(1024)]
long_p = {'prompt_token_ids': (enc('The quick brown fox jumps over the lazy dog. ' * 1800))[:16000]}
res = {}
for name, kw in [('bf16_eager', dict(enforce_eager=True)), ('bf16_cudagraph', dict()), ('fp8_cudagraph', dict(quantization='fp8'))]:
    try:
        llm = LLM(H, dtype='bfloat16', max_model_len=32768, gpu_memory_utilization=0.40, attention_backend='TRITON_ATTN', max_num_seqs=512, seed=0, **kw)
        sp = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=256, ignore_eos=True, seed=0)
        llm.generate(P[:32], sp, use_tqdm=False)
        t = time.time(); o = llm.generate(P, sp, use_tqdm=False); dt = time.time() - t
        ntok = sum(len(x.outputs[0].token_ids) for x in o)
        t = time.time(); llm.generate([P[0]], SamplingParams(temperature=0, max_tokens=256, ignore_eos=True), use_tqdm=False); d1 = time.time() - t
        t = time.time(); llm.generate([long_p], SamplingParams(temperature=0, max_tokens=1), use_tqdm=False); pf = time.time() - t
        res[name] = dict(throughput_tok_s=round(ntok / dt), batch_1024_s=round(dt, 1), single_stream_tok_s=round(256 / d1, 1), prefill_16k_s=round(pf, 2))
        print('BENCH', name, json.dumps(res[name]), flush=True)
        del llm; gc.collect(); torch.cuda.empty_cache(); time.sleep(5)
    except Exception as e: res[name] = dict(error=str(e)[:200]); print('BENCH_FAIL', name, e, flush=True)
json.dump(res, open(OUT, 'w'), indent=1); print('BENCH_DONE', json.dumps(res))
