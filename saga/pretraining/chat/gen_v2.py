#!/usr/bin/env python3
"""Chat data v2 candidates through the teacher's vLLM server (2026-11-22). Every assistant turn gets N candidates; the best is
picked later (select_v2.py: reward model + rule penalties). Two modes:

  rewrite  v1 conversations (raw.jsonl rows with "messages"): each assistant reply is rewritten turn by turn in the context
           of the conversation so far (earlier turns already rewritten). The teacher also sees the user's NEXT message, so
           the rewrite keeps whatever the user goes on to react to. Goal: same substance, natural length and style
           (proportional to the message, prose unless structure is needed, no cliches), in the user's language.
  if       if_data.py items: the teacher answers each user turn (turn 2 sees its own chosen turn-1 reply); constraints are
           part of the user text; candidates are checked later by if_data.check.

Writes one JSON line per conversation: {"id", "src", "lang", "mode", "turns": [{"user", "cands": [N texts], ...}], ...}
resumable (ids already in OUT are skipped), progress every --every s.
usage: gen_v2.py rewrite|if --inp IN.jsonl --out OUT.jsonl [--n 4] [--conc 256] [--url http://127.0.0.1:8100] [--limit K]"""
import argparse, asyncio, json, os, random, re, sys, time
import aiohttp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style_rules import penalty
import if_data

STYLE_EN = """You write the assistant's replies in a chat. Sound like a sharp, warm, well-informed friend texting back: natural, specific, human.
Length must fit the message. A casual or emotional message gets 1-4 sentences. An ordinary question gets a short, direct answer (usually under 120 words). Only real tasks that need it (a full piece of writing, code, a multi-step explanation the user asked for) go long.
Use plain prose. Use lists, headings or bold only if the user asked for structure or the content is genuinely a set of steps, options to compare, or code.
Never use filler or AI cliches: no "Certainly", "Great question", "I'd be happy to", "It's important to note", "In conclusion", "I hope this helps", "Feel free to", "Let me know if", no "not just X, but Y", no restating the question, no moralising, no emoji, no horizontal rules.
If feelings are involved, respond to them first, briefly and sincerely, then help. If the user is wrong, say so kindly and plainly. If you are not sure of a fact, say so instead of guessing.
Be correct. For maths, logic and code, think it through and give the final answer clearly."""
STYLE_ZH = """你负责写聊天里助手的回复。说话像一个反应快、有见识、有温度的朋友在回消息：自然、具体、有人味。
篇幅要和消息相称。随口聊天或倾诉，回一到四句话；普通问题，简短直接地答（一般不超过200字）；只有确实需要的任务（完整的写作、代码、用户要求的多步讲解）才写长。
用自然段落说话。只有在用户要求结构、或者内容本身就是步骤、选项对比、代码时，才用列表、标题或加粗。
不要套话和AI腔：不要说"当然""好问题""我很乐意""值得注意的是""总而言之""希望对你有帮助""如有其他问题"，不要"不仅仅是……更是……"，不要复述问题，不说教，不用表情符号，不用分隔线。
如果对方带着情绪，先简短真诚地接住，再帮忙。对方说错了，就温和直接地指出。不确定的事实就说不确定，不要编。
内容要对。数学、逻辑和代码要想清楚，最后清楚给出答案。用用户使用的语言回答。"""
REWRITE_EN = """Below is a conversation so far and the assistant's ORIGINAL next reply. Rewrite that reply so it follows the style rules: same useful substance and correctness, but natural, the right length for this message, and without cliches or needless formatting. Keep every fact, number, step or piece of code that the answer genuinely needs{nexthint}. If the user asked for a specific length, format or structure (a word count, a list, minutes with fields, a table, sections...), follow that request exactly. Output only the rewritten reply.

ORIGINAL REPLY:
{orig}"""
REWRITE_ZH = """下面是到目前为止的对话，以及助手原本的下一条回复。请按风格要求重写这条回复：保留有用的实质内容和正确性，但要自然、篇幅和这条消息相称、去掉套话和不必要的格式。答案真正需要的事实、数字、步骤或代码都要保留{nexthint}。如果用户明确要求了篇幅、格式或结构（字数、列表、带字段的纪要、表格、分部分等），必须严格照做。只输出重写后的回复。

原回复：
{orig}"""
HINT_EN = ('. The user\'s LATER message (for your information only) is: "{u}". If it refers to something specific in the original reply '
           '(a tip, a number, an example), keep that item. Do NOT answer, quote or mention the later message - the user has not written it yet')
HINT_ZH = ('。用户之后会发的消息（仅供参考）是："{u}"。如果它提到了原回复里的具体内容（某条建议、某个数字、某个例子），请保留那部分。'
           '不要回答、引用或提到这条之后的消息——用户此时还没有发出它')


async def chat(sess, url, msgs, seed, temp, max_tokens):
    for attempt in range(4):
        try:
            async with sess.post(url + '/v1/chat/completions', json={'model': 'teacher', 'messages': msgs, 'temperature': temp,
                                 'top_p': 0.95, 'max_tokens': max_tokens, 'seed': seed}, timeout=aiohttp.ClientTimeout(total=900)) as r:
                j = await r.json()
                ch = j['choices'][0]
                return ch['message']['content'].strip(), ch.get('finish_reason')
        except Exception as e:
            if attempt == 3:
                return None, f'error {type(e).__name__}'
            await asyncio.sleep(5 * (attempt + 1))


async def cands(sess, a, msgs, key):
    out = await asyncio.gather(*[chat(sess, a.url, msgs, (hash(key) + i) & 0x7fffffff, a.temp, a.max_tokens) for i in range(a.n)])
    return [{'text': t, 'finish': f} for t, f in out if t]


EN_STOP = set('the a an and or is are was were to of in on for with that this it you i he she we they be have has do does not can will what how why which'.split())


def zh_or_en(r):
    """every user turn is Chinese, or English (no Cyrillic / Arabic / Kana / Hangul / Thai..., and an English stop-word share
    of at least 12% for Latin-script text longer than 8 words)"""
    for m in r['messages']:
        if m['role'] != 'user': continue
        t = m['content']
        if re.search(r'[\u0400-\u04ff\u0600-\u06ff\u3040-\u30ff\uac00-\ud7af\u0e00-\u0e7f\u0900-\u097f]', t): return False
        if re.search(r'[\u4e00-\u9fff]', t): continue
        prose = '\n'.join(l for l in re.sub(r'```.*?```', ' ', t, flags=re.S).splitlines()
                          if not re.search(r'[(){};=<>\[\]#$]|^\s{2,}\S|\b(def|return|import|function|const|var|let|class|print)\b', l))
        w = re.findall(r"[a-zA-Z']+", prose)
        if len(w) > 8 and sum(x.lower() in EN_STOP for x in w) / len(w) < 0.12: return False
    return True


def grams(t, zh, n):
    toks = re.findall(r'[\u4e00-\u9fff]', t) if zh else re.findall(r"[a-z0-9']+", t.lower())
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def leak(reply, future, allowed, zh):
    """the reply shares a 6-word (ZH: 8-character) phrase with the user's later message that is in neither the original reply
    nor the current user message: it answers something the user has not said yet"""
    n = 8 if zh else 6
    return bool((grams(reply, zh, n) & grams(future, zh, n)) - grams(allowed, zh, n))


LONG_SRC = ('math', 'numina', 'gsm', 'kodcode', 'code')
LONG_ASK = r'\b(write|essay|story|article|code|script|function|program|explain in detail|step by step)\b|写一篇|写一个|作文|文章|故事|代码|程序|详细'


async def rm_scores(sess, a, ctx, cs):
    """reward of each candidate as the reply to ctx (list of user/assistant messages, no system)"""
    convs = [ctx + [{'role': 'assistant', 'content': c['text']}] for c in cs]
    for attempt in range(4):
        try:
            async with sess.post(a.rm + '/score', json={'convs': convs}, timeout=aiohttp.ClientTimeout(total=900)) as r:
                return (await r.json())['scores']
        except Exception:
            await asyncio.sleep(5 * (attempt + 1))
    return None


async def choose(sess, a, ctx, cs, lang, src, cons=None, future=None, orig=None):
    """score = reward - rule penalty; with constraints only candidates passing every check qualify. Returns index or None."""
    import re
    user = ctx[-1]['content']; need_long = src.startswith(LONG_SRC) or bool(re.search(LONG_ASK, user, re.I))
    rs = await rm_scores(sess, a, ctx, cs)
    if rs is None: return None
    for c, r in zip(cs, rs):
        pen, why = penalty(user, c['text'], lang, need_long, c.get('finish'))
        if future and leak(c['text'], future, (orig or '') + ' ' + user, lang == 'zh'):
            pen += 10; why = why + ['future_leak']
        c.update(rm=round(r, 3), pen=round(pen, 2), why=why, score=round(r - 3.0 * pen, 3))   # W = 3 (rm_server control)
        if cons is not None:
            ck = if_data.check(c['text'], [tuple(x) for x in cons], lang == 'zh'); c['if'] = ck; c['if_ok'] = all(ck.values())
    ok = [i for i, c in enumerate(cs) if (cons is None or c['if_ok']) and c['pen'] < 5]
    return max(ok, key=lambda i: cs[i]['score']) if ok else None


async def do_rewrite(sess, a, r):
    zh = r.get('lang') == 'zh'; sysm = {'role': 'system', 'content': STYLE_ZH if zh else STYLE_EN}
    msgs = [m for m in r['messages'] if m['role'] in ('user', 'assistant')]
    hist, turns = [], []
    for i, m in enumerate(msgs):
        if m['role'] == 'user':
            hist.append({'role': 'user', 'content': m['content']}); continue
        nxt = next((x['content'] for x in msgs[i + 1:] if x['role'] == 'user'), None)
        hint = ((HINT_ZH if zh else HINT_EN).format(u=nxt[:300]) if nxt else '')
        req = (REWRITE_ZH if zh else REWRITE_EN).format(orig=m['content'], nexthint=hint)
        conv = '\n\n'.join(('用户' if zh else 'USER') + ': ' + x['content'] if x['role'] == 'user' else ('助手' if zh else 'ASSISTANT') + ': ' + x['content'] for x in hist)
        cs = await cands(sess, a, [sysm, {'role': 'user', 'content': (('对话：\n' if zh else 'CONVERSATION:\n') + conv + '\n\n' + req)}], f"{r['id']}|{i}")
        if not cs:
            return None
        ctx = [{'role': x['role'], 'content': x['content']} for x in hist]
        k = await choose(sess, a, ctx, cs, r.get('lang', 'en'), r.get('src', ''), future=nxt, orig=m['content'])
        if k is None:
            return None
        turns.append({'user': hist[-1]['content'], 'orig': m['content'], 'cands': cs, 'chosen': k})
        hist.append({'role': 'assistant', 'content': cs[k]['text']})
    return turns


HINT_SYS = {'en': '\n\nPrivate note for you only (never mention it, reply naturally as if you just know this): {h}',
            'zh': '\n\n仅供你参考的内部说明（不要提及它，自然地回答，就像你本来就知道一样）：{h}'}


async def do_if(sess, a, r):
    zh = r.get('lang') == 'zh'
    sysm = {'role': 'system', 'content': (STYLE_ZH if zh else STYLE_EN) + (HINT_SYS['zh' if zh else 'en'].format(h=r['hint']) if r.get('hint') else '')}
    # 2026-11-22: the style rule "no restating the question" made the teacher refuse IFEval's "repeat the request first"
    # instruction (8% pass). When an item asks for it, the user's instruction wins.
    if any(c[0] in ('repeat_first',) or (c[0] == 'ifeval' and c[1].get('id') == 'combination:repeat_prompt') for t in r['turns'] for c in t['cons']):
        sysm['content'] += ('\n\n用户要求先原样重复问题时，必须一字不差地先重复，再回答；这条优先于"不要复述问题"。' if zh else
                            '\n\nIf the user asks you to repeat their request first, repeat it exactly, word for word, before answering; '
                            'this overrides the rule about not restating the question.')
    hist, turns = [sysm], []
    for i, t in enumerate(r['turns']):
        hist.append({'role': 'user', 'content': t['user']})
        cs = await cands(sess, a, hist, f"{r['id']}|{i}")
        if not cs:
            return None
        k = await choose(sess, a, hist[1:], cs, r.get('lang', 'en'), r.get('src', ''), cons=t['cons'])
        turns.append({'user': t['user'], 'cons': t['cons'], 'cands': cs, 'chosen': k})
        if k is None:
            return turns                     # no candidate passed: kept as a failure record (rejected pool), conversation stops
        hist.append({'role': 'assistant', 'content': cs[k]['text']})
    return turns


async def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['rewrite', 'if'])
    ap.add_argument('--inp', required=True); ap.add_argument('--out', required=True); ap.add_argument('--url', default='http://127.0.0.1:8100')
    ap.add_argument('--n', type=int, default=4); ap.add_argument('--conc', type=int, default=256); ap.add_argument('--temp', type=float, default=0.8)
    ap.add_argument('--max-tokens', type=int, default=2048); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--every', type=int, default=60)
    ap.add_argument('--seed', type=int, default=7); ap.add_argument('--rm', default='http://127.0.0.1:8300')
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.inp)]
    if a.mode == 'rewrite':
        rows = [r for r in rows if not r.get('drop') and any(m['role'] == 'assistant' for m in r.get('messages', []))]
        REF = re.compile(r'\b(references?|citations?|cite|bibliography|doi|reference list|works cited)\b|\b(provide|give|include|list|share|with)\b[^.?!\n]{0,30}\b(sources|links|urls)\b|参考文献|出处|文献|提供.{0,6}(来源|链接|网址)', re.I)
        nref = len(rows); rows = [r for r in rows if not any(m['role'] == 'user' and REF.search(m['content']) for m in r['messages'])]
        print(f'GENV2 dropped {nref - len(rows)} conversations asking for references / links (fabrication risk)', flush=True)
        nl = len(rows); rows = [r for r in rows if zh_or_en(r)]
        print(f'GENV2 dropped {nl - len(rows)} conversations not in Chinese or English', flush=True)
    random.Random(a.seed).shuffle(rows)
    if a.limit: rows = rows[:a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)['id'] for l in open(a.out)}
    todo = [r for r in rows if r['id'] not in done]
    print(f'GENV2 {a.mode}: {len(rows)} rows, {len(done)} done, {len(todo)} to go, n={a.n}', flush=True)
    q = asyncio.Queue(); [q.put_nowait(r) for r in todo]
    st = {'ok': 0, 'fail': 0, 't0': time.time()}
    f = open(a.out, 'a')
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=a.conc * a.n)) as sess:
        async def worker():
            while not q.empty():
                r = q.get_nowait()
                t = await (do_rewrite if a.mode == 'rewrite' else do_if)(sess, a, r)
                if t is None:
                    st['fail'] += 1; continue
                o = {k: r.get(k) for k in ('id', 'src', 'lang')}; o.update(mode=a.mode, turns=t)
                f.write(json.dumps(o, ensure_ascii=False) + '\n'); f.flush(); st['ok'] += 1

        async def reporter():
            while not q.empty() or st['ok'] + st['fail'] < len(todo):
                await asyncio.sleep(a.every); dt = time.time() - st['t0']; rate = st['ok'] / max(dt, 1)
                print(f"GENV2 progress {st['ok']}/{len(todo)} fail {st['fail']} {rate:.2f} rows/s ETA {(len(todo) - st['ok']) / max(rate, 1e-6) / 60:.0f} min", flush=True)
        rep = asyncio.create_task(reporter())
        await asyncio.gather(*[worker() for _ in range(a.conc)])
        rep.cancel()
    print(f"GENV2_DONE ok {st['ok']} fail {st['fail']} in {(time.time() - st['t0']) / 60:.1f} min", flush=True)


if __name__ == '__main__':
    asyncio.run(main())
