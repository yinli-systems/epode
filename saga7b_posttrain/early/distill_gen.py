"""Synthetic continued-pretraining data from the teacher Qwen3.8-Flash-Next-FP8 (2026-11-26, synthetic data
for continued training so knowledge benchmarks like MMLU can rise). Sequence-level distillation: the teacher rewrites real
high-quality documents into knowledge-dense forms (textbook section, question-answer pairs, study notes, exam questions with
explanations) and writes worked math solutions that are checked against the gold answer. Non-thinking mode, so almost every
generated token is kept.

usage: distill_gen.py TASK OUT N [SEED]
  TASK  en_textbook | en_qa | en_notes | en_mcq | zh_textbook | zh_qa | zh_notes | math_worked
  OUT   output jsonl, appended to; OUT.progress holds "done total kept"; a restart resumes in the same seeded order.
Writes one line per kept sample: {id, task, src, lang, text}. Prints 'DISTILL <task> done/total kept tok' after every chunk.
Env: CHUNK (default 2048 prompts per engine call), MAXTOK (default 1536), MAXSEQS (default 512), MTP=1 (MTP speculative decoding),
UTIL (default 0.92)."""
import glob, json, os, random, re, sys
TASK, OUT, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 26
K = '/opt/saga_loop/kshards'; K2 = '/opt/saga_loop/kshards2'
SRC = {'en': ['fineweb_edu', 'wiki_en', 'knowhq', 'nemo_hq_med', 'stackexchange', 'cos_textbooks'],
       'zh': ['zh_edu', 'wiki_zh', 'zhihu', 'coig']}
EN = {
 'en_textbook': 'Rewrite the following document as a clear, information-dense textbook section for university students. Keep every fact, '
                'explain the key concepts and the reasoning behind them, and use headings or lists where they help. Do not add facts that '
                'are not supported by the document. Output only the textbook section.\n\n',
 'en_qa': 'Read the document and write 6 to 10 diverse question-answer pairs that test real understanding of its facts, concepts, causes '
          'and consequences (not trivia about wording). Each answer must be self-contained, correct, and explain briefly why. Format each '
          'pair as "Q: ..." on one line and "A: ..." on the next. Output only the pairs.\n\n',
 'en_notes': 'Turn the document into a concise, well-organized study note: key definitions, facts, numbers, dates, mechanisms, '
             'cause-effect relations and how the ideas connect. Use headings and bullet points. Output only the note.\n\n',
 'en_mcq': 'Write 4 challenging multiple-choice questions (options A, B, C, D, exactly one correct) that test understanding of the '
           'document. After each question give "Answer: X" and a 1-3 sentence explanation of why it is right and the others are wrong. '
           'Output only the questions.\n\n'}
ZH = {
 'zh_textbook': '请把下面的文档改写成一段清晰、信息密度高的大学教材内容。保留所有事实，解释关键概念及其背后的道理，必要时使用小标题或列表。'
                '不要添加文档中没有依据的事实。只输出教材内容。\n\n',
 'zh_qa': '阅读文档，写出 6 到 10 组多样的问答，考查对其中事实、概念、原因和结果的真正理解（不要考字面细节）。每个回答要完整、正确，并简要说明理由。'
          '每组用一行“问：……”和下一行“答：……”。只输出问答。\n\n',
 'zh_notes': '把文档整理成简洁、条理清楚的学习笔记：关键定义、事实、数字、时间、机制、因果关系以及各部分之间的联系。使用小标题和要点。只输出笔记。\n\n'}
MATH = ('Solve the problem step by step. Explain each step clearly so a student can follow the reasoning, check the result, and end with '
        '"The final answer is $\\boxed{...}$."\n\nProblem: ')
R = random.Random(SEED)


def docs(lang):
    """Documents of 1500-9000 characters from the cleaned text shards, round-robin over sources, shuffled per source."""
    pools = []
    for s in SRC[lang]:
        fs = sorted(glob.glob(f'{K}/{s}/*.jsonl') + glob.glob(f'{K2}/{s}/*.jsonl')); R.shuffle(fs)
        if fs: pools.append((s, fs))
    its = [(s, iter(fs)) for s, fs in pools]; buf = {s: [] for s, _ in pools}
    while its:
        for s, it in list(its):
            while len(buf[s]) < 64:
                f = next(it, None)
                if f is None: break
                rows = []
                with open(f) as fh:
                    for i, l in enumerate(fh):
                        if i % 7: continue                          # sample 1/7 of each shard for spread
                        try: t = json.loads(l).get('text', '')
                        except Exception: continue
                        if 1500 <= len(t) <= 9000: rows.append(t)
                R.shuffle(rows); buf[s].extend(rows)
            if not buf[s]: its.remove((s, it)); continue
            yield s, buf[s].pop()


def boxed(s):
    i = s.rfind('\\boxed{')
    if i < 0: return None
    j, d = i + 7, 1
    while j < len(s) and d: d += {'{': 1, '}': -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1]


norm = lambda s: re.sub(r'[\s\$\\{}()\.,。]|\\text|dfrac|frac', '', str(s)).lower()


def items():
    if TASK == 'math_worked':
        rows = [json.loads(l) for l in open('/opt/saga_loop/data/big/math_big.jsonl')]
        rows += [json.loads(l) for l in open('/opt/saga_loop/data/big/math_hard.jsonl')]
        R.shuffle(rows); out = []
        for r in rows:
            g = boxed(r['messages'][1]['content'])
            if g: out.append(dict(src=r.get('src', 'math'), lang='en', prompt=MATH + r['messages'][0]['content'], gold=g))
            if len(out) >= N: break
        return out
    lang = 'zh' if TASK.startswith('zh') else 'en'; ins = (ZH if lang == 'zh' else EN)[TASK]; out = []
    for s, t in docs(lang):
        out.append(dict(src=s, lang=lang, prompt=ins + t[:6000]))
        if len(out) >= N: break
    return out


def rep_frac(t, n=4):
    w = t.split() if ' ' in t[:2000] else list(t)
    g = [tuple(w[i:i + n]) for i in range(max(0, len(w) - n))]
    return 1 - len(set(g)) / max(1, len(g))


def keep(it, x):
    if x.finish_reason != 'stop': return 'cut'
    t = x.text.strip()
    if len(t) < 300: return 'short'
    if rep_frac(t) > 0.25: return 'repeat'
    if it['lang'] == 'zh' and len(re.findall(r'[一-鿿]', t)) < 0.25 * len(t): return 'lang'
    if re.search(r'as an ai|i cannot|作为一个?人工智能|我无法', t[:300], re.I): return 'refusal'
    if TASK == 'math_worked':
        g = boxed(t)
        if g is None or norm(g) != norm(it['gold']): return 'wrong'
    return None


IT = items()
start = int(open(OUT + '.progress').read().split()[0]) if os.path.exists(OUT + '.progress') else 0
print('DISTILL', TASK, 'start', start, 'of', len(IT), flush=True)
from vllm import LLM, SamplingParams
kw = dict(model='/opt/saga_loop/dl/qwen38_flash_next_fp8', max_model_len=8192, gpu_memory_utilization=float(os.environ.get('UTIL', '0.92')),
          max_num_seqs=int(os.environ.get('MAXSEQS', '512')), enable_prefix_caching=True, limit_mm_per_prompt={'image': 0, 'video': 0}, seed=SEED)
if os.environ.get('MTP') == '1': kw['speculative_config'] = {'method': 'mtp', 'num_speculative_tokens': 2}
llm = LLM(**kw)
sp = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=0.5, max_tokens=int(os.environ.get('MAXTOK', '1536')))
CH = int(os.environ.get('CHUNK', '2048'))
n = sum(1 for _ in open(OUT)) if os.path.exists(OUT) else 0; tok = 0; st = {}
for a in range(start, len(IT), CH):
    ch = IT[a:a + CH]
    outs = llm.chat([[{'role': 'user', 'content': it['prompt']}] for it in ch], sp, chat_template_kwargs={'enable_thinking': False}, use_tqdm=False)
    with open(OUT, 'a') as f:
        for it, o in zip(ch, outs):
            x = o.outputs[0]; why = keep(it, x)
            if why: st[why] = st.get(why, 0) + 1; continue
            text = x.text.strip()
            if TASK == 'math_worked': text = 'Problem: ' + it['prompt'][len(MATH):].strip() + '\n\nSolution:\n' + text
            f.write(json.dumps(dict(id=f'{TASK}-{SEED}-{n}', task=TASK, src=it['src'], lang=it['lang'], text=text), ensure_ascii=False) + '\n')
            n += 1; tok += len(x.token_ids)
    done = min(a + CH, len(IT)); open(OUT + '.progress', 'w').write(f'{done} {len(IT)} {n}\n')
    print('DISTILL', TASK, done, '/', len(IT), 'kept', n, 'tok', tok, json.dumps(st), flush=True)
print('DISTILL_DONE', TASK, n, tok, json.dumps(st), flush=True)
