"""Throughput benchmark of the distillation teacher Qwen3.8-Flash-Next-FP8 on pod M (2026-11-26: start distillation).
Offline vLLM 0.34 engine (/opt/vllm-q38-venv), non-thinking mode, real workload: 1024 English Wikipedia passages rewritten as
textbook sections, max 1024 new tokens. MTP=1 enables the model's own MTP head for speculative decoding (2 draft tokens).
Prints one BENCH line: wall seconds, prompt / output tokens, output tok/s, share finished by EOS. Writes the outputs for a
quality look to /opt/saga_loop/distill/bench_out_<tag>.jsonl."""
import json, os, time
from vllm import LLM, SamplingParams
MTP = os.environ.get('MTP') == '1'; TAG = 'mtp' if MTP else 'base'
D = '/opt/saga_loop/dl/qwen38_flash_next_fp8'
rows = [json.loads(l) for l in open('/opt/saga_loop/distill/bench_prompts.jsonl')]
kw = dict(model=D, max_model_len=8192, gpu_memory_utilization=0.92, max_num_seqs=int(os.environ.get('MAXSEQS', '512')),
          enable_prefix_caching=True, limit_mm_per_prompt={'image': 0, 'video': 0}, seed=0)
if MTP: kw['speculative_config'] = {'method': os.environ.get('MTP_METHOD', 'mtp'), 'num_speculative_tokens': 2}
t0 = time.time(); llm = LLM(**kw); print('LOADED', round(time.time() - t0), 's', flush=True)
INS = ('Rewrite the following Wikipedia passage as a clear, information-dense textbook section for students. Keep every fact, '
       'explain key concepts briefly, and use headings or lists where they help. Do not add facts that are not in the passage.\n\n')
msgs = [[{'role': 'user', 'content': INS + f"Title: {r['title']}\n\n{r['doc']}"}] for r in rows]
sp = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=0.5, max_tokens=1024)
t1 = time.time()
outs = llm.chat(msgs, sp, chat_template_kwargs={'enable_thinking': False}, use_tqdm=False)
dt = time.time() - t1
pt = sum(len(o.prompt_token_ids) for o in outs); ot = sum(len(o.outputs[0].token_ids) for o in outs)
stop = sum(o.outputs[0].finish_reason == 'stop' for o in outs) / len(outs)
print('BENCH', TAG, json.dumps(dict(seconds=round(dt, 1), n=len(outs), prompt_tokens=pt, output_tokens=ot,
                                   out_tok_s=round(ot / dt), total_tok_s=round((pt + ot) / dt), finished_share=round(stop, 3))), flush=True)
with open(f'/opt/saga_loop/distill/bench_out_{TAG}.jsonl', 'w') as f:
    for r, o in zip(rows, outs): f.write(json.dumps(dict(title=r['title'], out=o.outputs[0].text, fin=o.outputs[0].finish_reason), ensure_ascii=False) + '\n')
