"""Saga RAG server. Loads the e5 retriever + Saga (vLLM AsyncLLMEngine), exposes an OpenAI-style endpoint:
  POST /v1/chat/completions {"messages":[...], "rag": true|false, "k": 5, "max_tokens": 512, "temperature": 0.7}
For rag=true the last user turn is used as the search query; top-k passages are prepended with the training template and the
response includes the sources. Long conversations (up to the 32k window) are supported.
usage: rag_serve.py HFX_DIR [--port 8300] [--fp8]"""
import argparse, asyncio, json, sys, time, uuid
sys.path.insert(0, '/opt/saga_loop/code')
from rag_lib import Retriever, rag_prompt
import chat_format as CF
from aiohttp import web
from vllm import AsyncLLMEngine, AsyncEngineArgs, SamplingParams
ap = argparse.ArgumentParser(); ap.add_argument('hfx'); ap.add_argument('--port', type=int, default=8300); ap.add_argument('--fp8', action='store_true')
ap.add_argument('--util', type=float, default=0.30); a = ap.parse_args()
enc = CF.encoder('saga7b'); STOP = [CF.END_ID['saga7b'], CF.EOT_ID['saga7b']]
eng = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(model=a.hfx, dtype='bfloat16', max_model_len=32768, gpu_memory_utilization=a.util,
                                                      attention_backend='TRITON_ATTN', enable_prefix_caching=True, max_num_seqs=256,
                                                      quantization='fp8' if a.fp8 else None))
ret = Retriever()   # after the engine process exists (CUDA must not be initialised before it starts)
tok = None
zh = lambda s: sum('一' <= c <= '鿿' for c in s) > 0.2 * max(1, len(s))
async def chat(req):
    global tok
    b = await req.json(); msgs = [m for m in b['messages'] if m['role'] in ('system', 'user', 'assistant')]; src = []
    if b.get('rag', True) and msgs and msgs[-1]['role'] == 'user':
        q = msgs[-1]['content']; hits = ret.search([q], k=int(b.get('k', 5)))[0]
        src = [dict(text=t[:300], url=u, score=round(s, 3)) for t, u, s in hits]
        msgs = msgs[:-1] + [{'role': 'user', 'content': rag_prompt(q, [t for t, _, _ in hits], zh(q))}]
    ids = CF.prompt_ids('saga7b', msgs, enc)[-31000:]
    sp = SamplingParams(temperature=float(b.get('temperature', 0.7)), top_p=float(b.get('top_p', 0.9)), max_tokens=int(b.get('max_tokens', 512)),
                        repetition_penalty=float(b.get('repetition_penalty', 1.05)), stop_token_ids=STOP)
    rid = uuid.uuid4().hex; final = None
    async for o in eng.generate({'prompt_token_ids': ids}, sp, rid): final = o
    if tok is None: tok = await eng.get_tokenizer()
    text = tok.decode(list(final.outputs[0].token_ids), skip_special_tokens=True).strip()
    return web.json_response(dict(id=rid, object='chat.completion', created=int(time.time()), sources=src,
                                  choices=[dict(index=0, message=dict(role='assistant', content=text), finish_reason=final.outputs[0].finish_reason)]))
app = web.Application(); app.router.add_post('/v1/chat/completions', chat)
web.run_app(app, host='<POD_IP>', port=a.port)
