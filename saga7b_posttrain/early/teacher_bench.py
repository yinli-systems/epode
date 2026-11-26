"""Teacher throughput benchmark with the production engine settings.
Same workload as q38_bench.py: 1024 English Wikipedia passages rewritten as textbook sections, non-thinking, max 1024 new tokens,
temperature 0.7 / top_p 0.8 / top_k 20 / presence 0.5. Offline vLLM 0.34 (/opt/vllm-q38b-venv: FlashInfer MoE/sampling, DeepGEMM).
env: D (model dir), MTP (draft tokens, 0 = off), KVFP8 1 (fp8 KV cache), INDEXER 1 (Flash-Next sparse-attention indexer KV in fp8),
     MAXSEQS (1024), BATCHTOK (32768), CGMAX (largest CUDA-graph batch; vLLM default only captures up to 512, bigger decode
     batches then run eager), ASYNC 1 (async scheduling: CPU scheduling overlaps the GPU step), UTIL (0.92), TAG.
Must run under a __main__ guard: the engine core is started with multiprocessing spawn.   Prints one BENCH line."""
import json, os, time
from vllm import LLM, SamplingParams


def main():
    D = os.environ['D']; TAG = os.environ.get('TAG', os.path.basename(D)); MTP = int(os.environ.get('MTP', 0))
    rows = [json.loads(l) for l in open('/opt/saga_loop/distill/bench_prompts.jsonl')]
    kw = dict(model=D, max_model_len=8192, gpu_memory_utilization=float(os.environ.get('UTIL', 0.92)), max_num_seqs=int(os.environ.get('MAXSEQS', 1024)),
              max_num_batched_tokens=int(os.environ.get('BATCHTOK', 32768)), enable_prefix_caching=True,
              seed=0)
    if os.environ.get('NOMM') != '1': kw['limit_mm_per_prompt'] = {'image': 0, 'video': 0}   # NOMM=1: text-only model
    if os.environ.get('KVFP8') == '1': kw['kv_cache_dtype'] = 'fp8'
    if os.environ.get('INDEXER') == '1': kw['attention_config'] = {'indexer_kv_dtype': 'fp8'}
    if MTP: kw['speculative_config'] = {'method': 'mtp', 'num_speculative_tokens': MTP}
    if os.environ.get('CGMAX'): kw['compilation_config'] = {'max_cudagraph_capture_size': int(os.environ['CGMAX'])}
    if os.environ.get('ASYNC') == '1': kw['async_scheduling'] = True
    t0 = time.time(); llm = LLM(**kw); load = round(time.time() - t0)
    INS = ('Rewrite the following Wikipedia passage as a clear, information-dense textbook section for students. Keep every fact, '
           'explain key concepts briefly, and use headings or lists where they help. Do not add facts that are not in the passage.\n\n')
    msgs = [[{'role': 'user', 'content': INS + f"Title: {r['title']}\n\n{r['doc']}"}] for r in rows]
    sp = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=0.5, max_tokens=1024)
    llm.chat(msgs[:64], sp, chat_template_kwargs={'enable_thinking': False}, use_tqdm=False)        # warm-up (graphs, JIT)
    t1 = time.time(); outs = llm.chat(msgs, sp, chat_template_kwargs={'enable_thinking': False}, use_tqdm=False); dt = time.time() - t1
    pt = sum(len(o.prompt_token_ids) for o in outs); ot = sum(len(o.outputs[0].token_ids) for o in outs)
    stop = sum(o.outputs[0].finish_reason == 'stop' for o in outs) / len(outs)
    print('BENCH', TAG, json.dumps(dict(mtp=MTP, kvfp8=kw.get('kv_cache_dtype') == 'fp8', maxseqs=kw['max_num_seqs'], cgmax=os.environ.get('CGMAX'),
                                       async_=kw.get('async_scheduling', False), load_s=load, seconds=round(dt, 1), n=len(outs),
                                       prompt_tokens=pt, output_tokens=ot, out_tok_s=round(ot / dt), total_tok_s=round((pt + ot) / dt),
                                       finished_share=round(stop, 3))), flush=True)
    with open(f'/opt/saga_loop/distill/bench_out_{TAG}.jsonl', 'w') as f:
        for r, o in zip(rows, outs): f.write(json.dumps(dict(title=r['title'], out=o.outputs[0].text, fin=o.outputs[0].finish_reason), ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
