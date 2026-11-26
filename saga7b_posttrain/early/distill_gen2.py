"""Maximum-throughput synthetic data generation with the teacher Qwen3.8-Flash-Next-FP8 (2026-11-26.
Same tasks, prompts and filters as distill_gen.py, but one long-lived AsyncLLM engine with continuous submission: INFLIGHT requests
are always queued, so the GPU never waits for the slowest item of a batch, and each result is written the moment it finishes
(resumable: OUT.done lists every finished item index, kept or not). All tasks of a mix share the one engine (one 4-minute load).

usage: distill_gen2.py OUT MIX [SEED]      MIX = task:count,task:count,...   e.g. en_textbook:20000,zh_qa:8000,math_worked:10000
Env: INFLIGHT (default 2048), MAXSEQS (1024), MAXTOK (2048), MTP (number of MTP draft tokens, 0 = off; default 3), UTIL (0.94),
     KVFP8=1 (fp8 KV cache + fp8 sparse-attention indexer cache, the vLLM recipe setting; default 1), BATCHTOK (32768).
Prints 'GEN2 done/total kept=.. tok=.. out_tok_s=.. {drop reasons}' every 60 s and 'GEN2_DONE' at the end."""
import asyncio, json, os, random, sys, time
OUT, MIX = sys.argv[1], sys.argv[2]; SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 26
_argv = sys.argv; sys.argv = [_argv[0], 'en_textbook', '/dev/null', '0', str(SEED)]   # reuse distill_gen.py's helpers only
src = open('/opt/saga_loop/distill/distill_gen.py').read().split('\nIT = items()')[0]   # (prompts, sources, filters; no engine)
dg = {'__name__': 'dg'}; exec(compile(src, 'distill_gen.py', 'exec'), dg); sys.argv = _argv
items_all = []
for part in MIX.split(','):
    task, cnt = part.split(':'); dg['TASK'] = task; dg['N'] = int(cnt); dg['R'] = random.Random(SEED + sum(map(ord, task)))
    if task == 'bench_wiki':                                    # throughput benchmark: fixed Wikipedia passages, textbook rewrite
        its = [dict(src='wiki_en', lang='en', prompt=dg['EN']['en_textbook'] + f"Title: {r['title']}\n\n{r['doc']}")
               for r in map(json.loads, open('/opt/saga_loop/distill/bench_prompts4k.jsonl'))][:int(cnt)]
    else:
        its = dg['items']()
    for it in its: it['task'] = task
    items_all += its; print('GEN2 items', task, len(its), flush=True)
random.Random(SEED).shuffle(items_all)
done = set()
if os.path.exists(OUT + '.done'):
    done = {int(l) for l in open(OUT + '.done') if l.strip()}
todo = [(i, it) for i, it in enumerate(items_all) if i not in done]
print('GEN2 total', len(items_all), 'done', len(done), 'todo', len(todo), flush=True)

from transformers import AutoTokenizer
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM
D = '/opt/saga_loop/dl/qwen38_flash_next_fp8'
tok = AutoTokenizer.from_pretrained(D)
kw = dict(model=D, max_model_len=8192, gpu_memory_utilization=float(os.environ.get('UTIL', '0.94')),
          max_num_seqs=int(os.environ.get('MAXSEQS', '1024')), max_num_batched_tokens=int(os.environ.get('BATCHTOK', '32768')),
          enable_prefix_caching=True, limit_mm_per_prompt={'image': 0, 'video': 0}, seed=SEED)
if os.environ.get('KVFP8', '1') == '1':
    kw['kv_cache_dtype'] = 'fp8'; kw['attention_config'] = {'indexer_kv_dtype': 'fp8'}
mtp = int(os.environ.get('MTP', '3'))
if mtp: kw['speculative_config'] = {'method': 'mtp', 'num_speculative_tokens': mtp}
sp = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=0.5, max_tokens=int(os.environ.get('MAXTOK', '2048')))
MATH = dg['MATH']


async def main():
    eng = AsyncLLM.from_engine_args(AsyncEngineArgs(**kw))
    fo = open(OUT, 'a'); fd = open(OUT + '.done', 'a'); st = {}; kept = [0]; ntok = [0]; fin = [len(done)]; t0 = time.time()
    sem = asyncio.Semaphore(int(os.environ.get('INFLIGHT', '2048')))

    async def one(i, it):
        async with sem:
            p = tok.apply_chat_template([{'role': 'user', 'content': it['prompt']}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            last = None
            async for o in eng.generate(p, sp, request_id=f'g{i}'):
                last = o
            x = last.outputs[0]; dg['TASK'] = it['task']; why = dg['keep'](it, x)
            if why: st[why] = st.get(why, 0) + 1
            else:
                text = x.text.strip()
                if it['task'] == 'math_worked': text = 'Problem: ' + it['prompt'][len(MATH):].strip() + '\n\nSolution:\n' + text
                fo.write(json.dumps(dict(id=f"{it['task']}-{SEED}-{i}", task=it['task'], src=it['src'], lang=it['lang'], text=text), ensure_ascii=False) + '\n')
                kept[0] += 1; ntok[0] += len(x.token_ids)
            fd.write(f'{i}\n'); fin[0] += 1

    async def report():
        while True:
            await asyncio.sleep(60); fo.flush(); fd.flush(); dt = time.time() - t0
            print('GEN2', fin[0], '/', len(items_all), f'kept={kept[0]} tok={ntok[0]} out_tok_s={round(ntok[0] / dt)}', json.dumps(st), flush=True)

    rep = asyncio.create_task(report())
    await asyncio.gather(*(one(i, it) for i, it in todo))
    rep.cancel(); fo.close(); fd.close()
    print('GEN2_DONE', kept[0], ntok[0], round(time.time() - t0), 's', json.dumps(st), flush=True)

asyncio.run(main())
