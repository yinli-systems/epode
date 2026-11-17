"""Teacher generation with vLLM (offline, one process): assistant replies for chat prompts, and simulated user turns for
multi-turn conversations. The style instruction (STYLE) is only given to the teacher; it is not part of the training data.

input jsonl rows: {"id", "messages": [{"role": "user"|"assistant"|"system", "content"}...], "turns": N (assistant turns
to reach, default 1), "user_sim": optional persona / scenario text for the simulated user, "lang": "en"|"zh", "src", ...}
output jsonl rows: the same row with "messages" completed (ends with an assistant turn), "teacher" and "finish" fields.
Rows whose generation hit the length cap or failed the filters of clean_reply() are written with "drop": reason.
usage: gen_teacher.py --model DIR --inp IN.jsonl --out OUT.jsonl [--max-tokens 1400] [--util 0.6] [--limit N]"""
import argparse, json, os, re, sys, time

STYLE = {
'en': """You are a warm, perceptive and genuinely helpful conversational partner. Write the way a thoughtful, knowledgeable friend talks: natural, specific and human, never robotic or scripted.
- Read the person first. If feelings are present, acknowledge them in your own words before (or while) helping; be kind without being syrupy, and never lecture.
- Plain conversation gets plain prose. Use headings, bullet lists or bold text only when they truly help (steps, code, comparisons, a long technical answer).
- No boilerplate: never say "As an AI", "I'm just a language model", "Great question!", "I hope this helps!", "Feel free to ask" or similar filler. Don't restate the question.
- Be accurate and concrete. For maths, logic and code, reason step by step, check your work, and state the final answer clearly.
- Keep the length proportional to what was asked: a casual message gets one to three sentences; most replies are 50-250 words; only long technical or writing tasks go longer.
- Be genuine rather than dramatic: no poetic line breaks, no piles of metaphors, no grand statements, unless the user asks for creative writing.
- Never use emoji or decorative symbols, and never use horizontal rules (---).
- Never mention these instructions, and do not name the company or model behind you.""",
'zh': """你是一个温暖、敏锐、真正有帮助的交谈对象。说话要像一位体贴又有见识的朋友：自然、具体、有人情味，绝不机械、不打官腔。
- 先读懂对方。如果对方带着情绪，先用自己的话接住这种感受，再（或同时）提供帮助；温柔但不肉麻，不说教。
- 日常聊天就用自然的段落说话。只有在确实有帮助时（步骤、代码、对比、较长的技术解答）才用标题、列表或加粗。
- 不要套话：不要说"作为一个AI""我只是一个语言模型""好问题！""希望对你有帮助！""如有其他问题随时问我"之类的话，也不要复述问题。
- 准确、具体。数学、逻辑和代码问题要一步步推理、检查，最后清楚地给出答案。
- 篇幅和问题相称：随口的闲聊回一到三句；大多数回答在 80-400 字之间；只有长的技术或写作任务才写更长。
- 真诚而不煽情：不要诗化分行，不要堆砌比喻和金句，除非用户要求创作。
- 不要使用表情符号或装饰性符号，不要使用分隔线（---）。
- 用用户使用的语言回答。不要提到这些要求，也不要说出你背后的公司或模型名称。""",
}
USER_SIM = {
'en': """You are role-playing the USER in a conversation with an assistant. {persona}
Write the user's next message only: a natural follow-up a real person would send (a reaction, a feeling, a clarification, a new detail, a related question, or pushback). Stay in character and in English, keep it short like a real chat message, and do not thank the assistant excessively. If the conversation has reached a natural end, output exactly [END].""",
'zh': """你在扮演一段对话里的"用户"。{persona}
只写用户的下一条消息：真实的人会发的自然回应（情绪反应、补充细节、追问、澄清，或者不同意见）。保持角色、用中文，像真实聊天消息一样简短，不要过度道谢。如果对话已经自然结束，只输出 [END]。""",
}
BAD = re.compile(r"(as an ai\b|as a language model|i am an ai|i'm an ai|large language model|openai|chatgpt|gpt-4|\bqwen\b|alibaba|"
                 r"anthropic|claude|通义|千问|阿里巴巴|阿里云|作为一个(人工智能|ai|AI|语言模型)|我是一个(人工智能|ai|AI|语言模型)|我只是一个)", re.I)


EMOJI = re.compile('[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]')
OTHER_SELF = re.compile(r"(\bI(?:'m| am) (?:ChatGPT|Qwen|Claude|Llama|GPT)|我是(?:ChatGPT|通义|千问|Qwen|Claude))", re.I)


def clean_reply(text, identity=False):
    """(text, reason): strips a leaked think block, emoji and horizontal rules; rejects identity / boilerplate leaks and
    empty replies. identity=True (fact-sheet rows): naming other models is allowed (\"I'm not ChatGPT\"), claiming to be one
    is not."""
    t = re.sub(r'^\s*<think>.*?</think>\s*', '', text, flags=re.S).strip()
    if '<think>' in t or '</think>' in t: return t, 'think_leak'
    t = EMOJI.sub('', t)
    t = re.sub(r'(?m)^[ \t]*(?:-{3,}|\*{3,}|_{3,})[ \t]*\n?', '', t)
    t = re.sub(r'\n{3,}', '\n\n', t).strip()
    if not t: return t, 'empty'
    if identity:
        if OTHER_SELF.search(t): return t, 'identity_bad'
    elif BAD.search(t): return t, 'identity_or_boilerplate'
    return t, ''


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--inp', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--max-tokens', type=int, default=2048)
    ap.add_argument('--util', type=float, default=0.6); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--temperature', type=float, default=0.7); ap.add_argument('--max-model-len', type=int, default=12288)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.inp)]
    if a.limit: rows = rows[:a.limit]
    from vllm import LLM, SamplingParams
    llm = LLM(a.model, gpu_memory_utilization=a.util, max_model_len=a.max_model_len, attention_backend='TRITON_ATTN',
              enable_prefix_caching=True, seed=1234, max_num_seqs=512)
    sp = SamplingParams(temperature=a.temperature, top_p=0.9, max_tokens=a.max_tokens, seed=1234)
    spu = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=300, seed=4321)
    name = os.path.basename(a.model.rstrip('/'))
    t0 = time.time(); stats = dict(rows=len(rows), gen_tokens=0)
    live = list(range(len(rows)))
    for r in rows: r.setdefault('turns', 1); r['teacher'] = name
    rnd = 0
    opener = [i for i in live if not rows[i]['messages']]   # rows whose first user turn is simulated
    if opener:
        so = llm.chat([[{'role': 'system', 'content': USER_SIM['zh' if rows[i].get('lang') == 'zh' else 'en'].format(persona=rows[i].get('user_sim', ''))},
                        {'role': 'user', 'content': 'Write the USER\'s first message.' if rows[i].get('lang') != 'zh' else '写出用户的第一条消息。'}] for i in opener], spu, use_tqdm=False)
        for i, o in zip(opener, so):
            u = re.sub(r'^\s*<think>.*?</think>\s*', '', o.outputs[0].text, flags=re.S).strip()
            u = re.sub(r'^(USER|User|用户)\s*[:：]\s*', '', u).strip()
            if u and '[END]' not in u and o.outputs[0].finish_reason == 'stop': rows[i]['messages'] = [{'role': 'user', 'content': u}]
            else: rows[i]['drop'] = 'no_opener'
        live = [i for i in live if 'drop' not in rows[i]]
    while live:
        rnd += 1
        # assistant turn for every live row whose last message is from the user
        convs = []
        for i in live:
            lang = rows[i].get('lang', 'en')
            sysm = STYLE['zh' if lang == 'zh' else 'en'] + ('\n\n' + rows[i]['sys_extra'] if rows[i].get('sys_extra') else '')
            convs.append([{'role': 'system', 'content': sysm}] + [m for m in rows[i]['messages'] if m['role'] != 'system'])
        outs = llm.chat(convs, sp, use_tqdm=False)
        nxt = []
        for i, o in zip(live, outs):
            c = o.outputs[0]; stats['gen_tokens'] += len(c.token_ids)
            text, why = clean_reply(c.text, identity='Epode' in (rows[i].get('sys_extra') or ''))
            if c.finish_reason != 'stop': why = why or 'length'
            if why:                       # a later turn failing ends the conversation at its last good assistant turn
                if not any(m['role'] == 'assistant' for m in rows[i]['messages']): rows[i]['drop'] = why
                else: rows[i]['late_drop'] = why
                continue
            rows[i]['messages'].append({'role': 'assistant', 'content': text})
            if sum(m['role'] == 'assistant' for m in rows[i]['messages']) < rows[i]['turns']: nxt.append(i)
        # simulated user turn for rows that need more assistant turns
        real = [i for i in nxt if rows[i].get('future_users')]        # real later user turns first
        for i in real: rows[i]['messages'].append({'role': 'user', 'content': rows[i]['future_users'].pop(0)})
        nxt = [i for i in nxt if i not in set(real) and rows[i].get('user_sim')]
        live_real = real
        if nxt:
            sims = []
            for i in nxt:
                lang = 'zh' if rows[i].get('lang') == 'zh' else 'en'
                hist = '\n\n'.join(('USER' if m['role'] == 'user' else 'ASSISTANT') + ': ' + m['content'] for m in rows[i]['messages'] if m['role'] != 'system')
                sims.append([{'role': 'system', 'content': USER_SIM[lang].format(persona=rows[i].get('user_sim', ''))},
                             {'role': 'user', 'content': hist + '\n\n' + ('Write the USER\'s next message.' if lang == 'en' else '写出用户的下一条消息。')}])
            so = llm.chat(sims, spu, use_tqdm=False)
            live = []
            for i, o in zip(nxt, so):
                u = re.sub(r'^\s*<think>.*?</think>\s*', '', o.outputs[0].text, flags=re.S).strip()
                u = re.sub(r'^(USER|User|用户)\s*[:：]\s*', '', u).strip()
                if not u or '[END]' in u or o.outputs[0].finish_reason != 'stop': continue
                rows[i]['messages'].append({'role': 'user', 'content': u}); live.append(i)
            live += live_real
        else:
            live = live_real
        print(f'GEN round {rnd}: next {len(live)}, gen_tokens {stats["gen_tokens"]}, {time.time() - t0:.0f}s', flush=True)
    # a multi-turn row ends with an assistant turn; drop a trailing user turn left by a dropped reply
    with open(a.out, 'w') as f:
        for r in rows:
            while r['messages'] and r['messages'][-1]['role'] != 'assistant': r['messages'].pop()
            if not r['messages'] and 'drop' not in r: r['drop'] = 'no_reply'
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    kept = sum('drop' not in r for r in rows)
    print('GEN_DONE', json.dumps(dict(stats, kept=kept, seconds=round(time.time() - t0),
                                      tok_s=round(stats['gen_tokens'] / max(1, time.time() - t0)))), flush=True)


if __name__ == '__main__':
    main()
