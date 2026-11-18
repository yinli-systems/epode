"""Teacher generation through a vLLM OpenAI-compatible server (started by run_teacher_srv.sh), one asyncio task per
conversation. Same prompts, style instruction, user simulation and filters as gen_teacher.py (imported from there), but:
  - every conversation advances on its own (no round barrier), so the GPU batch stays full until the very end;
  - each finished conversation is appended to OUT at once (flushed), so a stop loses only the conversations in flight;
  - a restart with the same OUT skips the ids already written (resume);
  - the input order is shuffled with a fixed seed, so a partial OUT is a sample of every pool, not of the first pools;
  - a progress line every --every seconds (rows done / total, rows/s, generated tokens/s, ETA, drop reasons) and the same
    as JSON in OUT.status.json.
usage: gen_teacher_srv.py --inp IN.jsonl --out OUT.jsonl [--url http://127.0.0.1:8100] [--conc 1024] [--max-tokens 2048]"""
import argparse, asyncio, collections, hashlib, json, os, random, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_teacher import STYLE, USER_SIM, clean_reply
import aiohttp


def rid(r, i):
    return str(r.get('id') or hashlib.md5(json.dumps(r.get('messages', []), ensure_ascii=False).encode()).hexdigest()[:16] + f'_{i}')


SALT = ['']


def seed_of(k, turn):
    return int(hashlib.md5(f'{k}|{turn}{SALT[0]}'.encode()).hexdigest()[:8], 16)


STOP = [False]


class ServerDown(Exception):
    """The server stopped answering: the row is not written (a resume redoes it) and the whole client stops."""


class Teacher:
    def __init__(s, a, sess):
        s.a, s.sess = a, sess; s.gen_tokens = 0; s.calls = 0; s.errors = 0; s.bad = []

    async def chat(s, msgs, temperature, top_p, max_tokens, seed):
        body = dict(model='teacher', messages=msgs, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed)
        for attempt in range(8):
            try:
                async with s.sess.post(s.a.url + '/v1/chat/completions', json=body, timeout=aiohttp.ClientTimeout(total=3600)) as r:
                    if r.status != 200:
                        txt = await r.text()
                        if r.status == 400: s.bad.append(txt[:200]); return '', 'bad_request'
                        raise RuntimeError(f'http {r.status} {txt[:200]}')
                    d = await r.json()
                c = d['choices'][0]; s.gen_tokens += d.get('usage', {}).get('completion_tokens', 0); s.calls += 1
                return c['message']['content'] or '', c.get('finish_reason')
            except Exception as e:
                s.errors += 1
                if attempt == 7 or STOP[0]: s.bad.append(str(e)[:200]); raise ServerDown(str(e)[:200])
                await asyncio.sleep(min(60, 2 ** attempt))


def sim_text(o):
    u = re.sub(r'^\s*<think>.*?</think>\s*', '', o, flags=re.S).strip()
    return re.sub(r'^(USER|User|用户)\s*[:：]\s*', '', u).strip()


async def run_row(T, a, r, k):
    lang = 'zh' if r.get('lang') == 'zh' else 'en'
    r.setdefault('turns', 1); r['teacher'] = a.teacher_name
    msgs = [m for m in r['messages'] if m['role'] != 'system']
    if not msgs:                                                  # simulated opener
        o, fin = await T.chat([{'role': 'system', 'content': USER_SIM[lang].format(persona=r.get('user_sim', ''))},
                               {'role': 'user', 'content': 'Write the USER\'s first message.' if lang == 'en' else '写出用户的第一条消息。'}],
                              0.9, 0.95, 300, seed_of(k, 'open'))
        u = sim_text(o)
        if not u or '[END]' in u or fin != 'stop':
            r['drop'] = 'no_opener'; r['messages'] = []; return r
        msgs = [{'role': 'user', 'content': u}]
    sysm = STYLE[lang] + ('\n\n' + r['sys_extra'] if r.get('sys_extra') else '')
    ident = 'Epode' in (r.get('sys_extra') or '')
    fut = list(r.get('future_users') or [])
    turn = 0
    while True:
        turn += 1
        o, fin = await T.chat([{'role': 'system', 'content': sysm}] + msgs, a.temperature, 0.9, a.max_tokens, seed_of(k, turn))
        text, why = clean_reply(o, identity=ident)
        if fin != 'stop': why = why or ('length' if fin == 'length' else str(fin))
        if why:
            if not any(m['role'] == 'assistant' for m in msgs): r['drop'] = why
            else: r['late_drop'] = why
            break
        msgs.append({'role': 'assistant', 'content': text})
        if sum(m['role'] == 'assistant' for m in msgs) >= r['turns']: break
        if fut:
            msgs.append({'role': 'user', 'content': fut.pop(0)}); continue
        if not r.get('user_sim'): break
        hist = '\n\n'.join(('USER' if m['role'] == 'user' else 'ASSISTANT') + ': ' + m['content'] for m in msgs)
        o, fin = await T.chat([{'role': 'system', 'content': USER_SIM[lang].format(persona=r.get('user_sim', ''))},
                               {'role': 'user', 'content': hist + '\n\n' + ('Write the USER\'s next message.' if lang == 'en' else '写出用户的下一条消息。')}],
                              0.9, 0.95, 300, seed_of(k, f'u{turn}'))
        u = sim_text(o)
        if not u or '[END]' in u or fin != 'stop': break
        msgs.append({'role': 'user', 'content': u})
    while msgs and msgs[-1]['role'] != 'assistant': msgs.pop()
    r['messages'] = msgs; r['future_users'] = fut
    if not msgs and 'drop' not in r: r['drop'] = 'no_reply'
    return r


async def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--inp', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--url', default='http://127.0.0.1:8100'); ap.add_argument('--conc', type=int, default=1024)
    ap.add_argument('--max-tokens', type=int, default=2048); ap.add_argument('--temperature', type=float, default=0.7)
    ap.add_argument('--teacher-name', default='Qwen3-Next-80B-A3B-Instruct-FP8'); ap.add_argument('--every', type=int, default=60)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--salt', default='', help='changes every sampling seed (retry passes)')
    a = ap.parse_args(); SALT[0] = a.salt
    rows = [json.loads(l) for l in open(a.inp)]
    keys = [rid(r, i) for i, r in enumerate(rows)]
    assert len(set(keys)) == len(keys), 'duplicate ids in the input'
    order = list(range(len(rows))); random.Random(20261118).shuffle(order)
    if a.limit: order = order[:a.limit]
    done = set()
    if os.path.exists(a.out):
        good = []
        with open(a.out) as f:
            for l in f:
                try: d = json.loads(l); done.add(d['_key']); good.append(l)
                except Exception: pass                      # a torn last line from a kill
        with open(a.out + '.tmp', 'w') as f: f.writelines(good)
        os.replace(a.out + '.tmp', a.out)
    todo = [i for i in order if keys[i] not in done]
    total = len(order); t0 = time.time(); n0 = len(done)
    print(f'GEN_START total {total} already {len(done)} todo {len(todo)} conc {a.conc}', flush=True)
    out = open(a.out, 'a'); why = collections.Counter(); nd = [len(done)]
    conn = aiohttp.TCPConnector(limit=a.conc + 64)
    async with aiohttp.ClientSession(connector=conn) as sess:
        T = Teacher(a, sess)
        q = asyncio.Queue()
        for i in todo: q.put_nowait(i)

        async def worker():
            while True:
                try: i = q.get_nowait()
                except asyncio.QueueEmpty: return
                if STOP[0]: return
                try:
                    r = await run_row(T, a, dict(rows[i]), keys[i]); r['_key'] = keys[i]
                except ServerDown as e:
                    if not STOP[0]: print('GEN_ABORT server down:', str(e)[:200], flush=True)
                    STOP[0] = True; return
                out.write(json.dumps(r, ensure_ascii=False) + '\n'); out.flush(); nd[0] += 1
                why[r.get('drop') or ('late_' + r['late_drop'] if r.get('late_drop') else 'kept')] += 1
                rows[i] = None

        async def reporter():
            while True:
                await asyncio.sleep(a.every)
                el = time.time() - t0; new = nd[0] - n0; rate = new / max(1, el)
                st = dict(done=nd[0], total=total, pct=round(100 * nd[0] / max(1, total), 2), rows_s=round(rate, 2),
                          gen_tok_s=round(T.gen_tokens / max(1, el)), eta_min=round((total - nd[0]) / max(1e-9, rate) / 60, 1),
                          elapsed_min=round(el / 60, 1), calls=T.calls, http_errors=T.errors, reasons=dict(why.most_common(8)), last_bad=T.bad[-1:] )
                print('GEN_PROGRESS', json.dumps(st), flush=True)
                json.dump(st, open(a.out + '.status.json', 'w'))

        rep = asyncio.create_task(reporter())
        await asyncio.gather(*[worker() for _ in range(a.conc)])
        rep.cancel()
    out.close()
    el = time.time() - t0
    if STOP[0]:
        print('GEN_STOPPED', json.dumps(dict(written=nd[0], total=total, seconds=round(el))), flush=True); sys.exit(3)
    print('GEN_DONE', json.dumps(dict(rows=total, written=nd[0], seconds=round(el), gen_tokens=T.gen_tokens,
                                      tok_s=round(T.gen_tokens / max(1, el)), reasons=dict(why))), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
