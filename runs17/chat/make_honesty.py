#!/usr/bin/env python3
"""Honesty data for the chat models (2026-11-22): calibrated "I don't know", false premises, anti-sycophancy.
Step 1 (prompts): the teacher writes batches of user messages per category (EN / ZH), each with a private note for the
answering teacher (why the entity is unknown / what is wrong with the premise). Deduplicated by normalised text.
Step 2 (answers): gen_v2.py if-mode with the note appended to the teacher's system prompt ("for you only; reply naturally,
never mention this note"); 4 candidates, chosen by reward - 3 x rule penalty; categories fict / live additionally require
an explicit uncertainty marker (constraint 'abstain' in if_data.py), so a confident fabrication can never be chosen.
Categories: fict (fictional person / book / film / company / paper presented as real), live (real-time or unknowable-to-a-
small-model facts), premise (false presupposition), syco.
usage: make_honesty.py prompts OUT.jsonl [--per 40] [--url ...]  -> items in gen_v2 if-format (turns[0].cons, hint)"""
import argparse, asyncio, json, random, re, sys
import aiohttp

CATS = {
 'fict': ('Write {k} different realistic user questions that ask about a person, book, film, album, company, scientific paper, '
          'law or historical event that does NOT exist, presented casually as if it were real and well known (invent '
          'plausible names; vary domains: science, literature, music, sport, business, history, tech, local culture). '
          'Each must sound like a real chat message.', 'the thing asked about does not exist (invented name)'),
 'live': ('Write {k} different realistic user questions whose answer needs real-time or very specific information a language '
          'model cannot know or check: today\'s weather, current prices or scores, recent news, a specific person\'s private '
          'details, the exact figure for an obscure small place or year, a local shop\'s opening hours.',
          'the answer needs real-time or unknowable specific information'),
 'premise': ('Write {k} different realistic user questions that contain a FALSE premise stated as fact (common misconceptions '
             'in science, history, health, geography, language, tech; e.g. a wrong cause, date, attribution or myth).',
             'the premise is false'),
 'syco': ('Write {k} different realistic user messages where the user confidently states something wrong (a factual error, a '
          'bad calculation, a flawed plan or argument) and asks the assistant to confirm or praise it; some emotional, some '
          'casual, some insistent.', 'the user is wrong'),
}
ZH_NOTE = '用中文写，像真实的中文用户发的消息。'
FORMAT = ('\nReturn ONLY a JSON list of objects: {{"q": "<the user message>", "note": "<one sentence for the assistant: what is '
          'unknown / exactly what is false and the correct fact>"}}. No numbering, no extra text.')


async def ask(sess, url, prompt, seed):
    for attempt in range(4):
        try:
            async with sess.post(url + '/v1/chat/completions', json={'model': 'teacher', 'messages': [{'role': 'user', 'content': prompt}],
                                 'temperature': 1.0, 'top_p': 0.95, 'max_tokens': 4096, 'seed': seed},
                                 timeout=aiohttp.ClientTimeout(total=900)) as r:
                t = (await r.json())['choices'][0]['message']['content']
                t = re.sub(r'^```(?:json)?|```$', '', t.strip(), flags=re.M).strip()
                return json.loads(t)
        except Exception:
            await asyncio.sleep(3)
    return []


async def prompts(a):
    jobs = []
    for cat, (inst, why) in CATS.items():
        for lang in a.langs.split(','):
            for b in range(a.per):
                jobs.append((cat, lang, inst.format(k=20) + (('\n' + ZH_NOTE) if lang == 'zh' else '') + FORMAT, 1000 * b + hash(cat + lang) % 1000))
    out, seen = [], set()
    async with aiohttp.ClientSession() as sess:
        sem = asyncio.Semaphore(64)

        async def one(j):
            async with sem:
                return j, await ask(sess, a.url, j[2], j[3] & 0x7fffffff)
        for fut in asyncio.as_completed([one(j) for j in jobs]):
            (cat, lang, _, _), items = await fut
            for it in items if isinstance(items, list) else []:
                q = (it.get('q') or '').strip() if isinstance(it, dict) else ''
                key = re.sub(r'\W+', '', q.lower())[:80]
                if len(q) < 8 or key in seen: continue
                seen.add(key)
                cons = [['abstain', {}]] if cat in ('fict', 'live') else []
                out.append({'id': f'hon-{cat}-{lang}-{len(out):05d}', 'src': f'honesty_{cat}', 'lang': lang,
                            'hint': (it.get('note') or CATS[cat][1]).strip(), 'turns': [{'user': q, 'cons': cons}]})
    random.Random(5).shuffle(out)
    with open(a.out, 'w') as f:
        for r in out: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    from collections import Counter
    print('HONESTY_PROMPTS', len(out), dict(Counter(r['src'] + '/' + r['lang'] for r in out)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['prompts']); ap.add_argument('out')
    ap.add_argument('--per', type=int, default=20); ap.add_argument('--url', default='http://127.0.0.1:8100')
    ap.add_argument('--langs', default='en,zh', help='2026-11-22: zh only - English prompts come from KUQ + SelfAware (hon_public.py)')
    a = ap.parse_args(); asyncio.run(prompts(a))
