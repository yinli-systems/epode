"""Fixed semantic/reasoning regression eval. Builds /opt/saga_loop/eval/semset.jsonl once (held-out splits + BBH + fresh puzzles + known failures),
then greedy-generates with the model and scores per task. usage: sem_eval.py NAME HFX [--hf] [--util U] [--theta_g T]"""
import argparse, json, os, re, sys, random, collections
sys.path.insert(0, '/opt/saga_loop/code'); sys.path.insert(0, '/opt/keyframe-v12-20261106/runs17/chat')
SET = '/opt/saga_loop/eval/semset.jsonl'
ap = argparse.ArgumentParser(); ap.add_argument('name'); ap.add_argument('model'); ap.add_argument('--hf', action='store_true'); ap.add_argument('--util', type=float, default=0.12); a = ap.parse_args()
if not os.path.exists(SET):
    import semdata, puzzles, puzzles2
    R = random.Random(2026); items = semdata.load('eval', R) + semdata.load_bbh(40)
    for p in puzzles2.make2(390, seed=777): items.append(dict(task='pz2_' + p['kind'], lang=p['lang'], q=p['q'], gold=p['gold'], acc=p['acc'], kind='exact'))
    for p in puzzles.make(120, seed=778): items.append(dict(task='pz1_' + p['kind'], lang=p['lang'], q=p['q'], gold=p['gold'], acc=[p['gold']], kind='exact'))
    FIX = [("David has three sisters. Each of his sisters has one brother. How many brothers does David have?", '0', 'en'),
           ("In a race, you overtake the runner in second place. What place are you in now?", '2', 'en'),
           ("One morning after sunrise, Suresh was standing facing a pole. The shadow of the pole fell exactly to his right. Which direction was he facing?", 'south', 'en'),
           ("我朋友说他二战了，结果还是没考上，挺难受的。这里的“二战”是什么意思？", '第二次考研', 'zh'),
           ("A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost in cents?", '5', 'en'),
           ("If it takes 5 machines 5 minutes to make 5 widgets, how many minutes would it take 100 machines to make 100 widgets?", '5', 'en'),
           ("小明的妈妈有三个孩子，老大叫大毛，老二叫二毛，老三叫什么？", '小明', 'zh'),
           ("一个人说：“我正在说谎。”这句话可能是真的吗？（回答是或否）", '否', 'zh')]
    ACC = {'第二次考研': ['第二次考研', '第二次参加考研', '考研第二次', '二次考研', '第二次参加研究生'], '2': ['2', 'second', '2nd'], '5': ['5', 'five', '5 cents', '0.05']}
    for q, g, l in FIX: items.append(dict(task='fix', lang=l, q=q, gold=g, acc=ACC.get(g, [g]), kind='exact'))
    with open(SET, 'w') as f:
        for it in items: f.write(json.dumps(it, ensure_ascii=False) + '\n')
items = [json.loads(l) for l in open(SET)]
if os.environ.get('BUILD_ONLY'): print('SET', len(items)); sys.exit(0)
from vllm import LLM, SamplingParams
if a.hf:
    llm = LLM(a.model, dtype='bfloat16', max_model_len=8192, gpu_memory_utilization=a.util, attention_backend='TRITON_ATTN', seed=1234, trust_remote_code=True)
    tok = llm.get_tokenizer(); render = lambda m: {'prompt_token_ids': tok.apply_chat_template(m, add_generation_prompt=True, tokenize=True, enable_thinking=False)}
    stop = None; dec = lambda o: o.outputs[0].text
else:
    import chat_format as CF
    enc = CF.encoder('saga7b'); stop = [CF.END_ID['saga7b'], CF.EOT_ID['saga7b']]
    llm = LLM(a.model, dtype='bfloat16', max_model_len=8192, gpu_memory_utilization=a.util, attention_backend='TRITON_ATTN', seed=1234)
    tok = llm.get_tokenizer(); render = lambda m: {'prompt_token_ids': CF.prompt_ids('saga7b', m, enc)[-7000:]}
    dec = lambda o: tok.decode(list(o.outputs[0].token_ids), skip_special_tokens=True)
INS_EN = "\n\nThink it through briefly, then give the final answer on the last line in the form 'Answer: X'" ; INS_ZH = "\n\n请简要思考，然后在最后一行用“答案：X”的格式给出最终答案"
def prompt(it):
    s = it['q'] + (INS_ZH if it['lang'] == 'zh' else INS_EN)
    if it['kind'] == 'mc': s += ("（X为选项字母）。" if it['lang'] == 'zh' else " where X is the option letter.")
    elif it['kind'] == 'yn': s += ("（X为“是”或“否”）。" if it['lang'] == 'zh' else " where X is yes or no.")
    else: s += ("。" if it['lang'] == 'zh' else ".")
    return [{'role': 'user', 'content': s}]
outs = llm.generate([render(prompt(it)) for it in items], SamplingParams(temperature=0, max_tokens=768, stop_token_ids=stop), use_tqdm=False)
def final(t):
    m = re.findall(r'(?:Answer|答案)\s*(?:is|是|为)?\s*[:：]?\s*(.+)', t)
    return (m[-1] if m else t[-200:]).strip().strip('*').strip()
def norm(x): return re.sub(r'[\s\.\。\*“”"\'()（）:：,，]', '', str(x)).lower()
def score(it, t):
    f = final(t); nf = norm(f)
    if it['kind'] in ('mc',):
        m = re.match(r'\(?([A-H])\b', f.strip()) or re.search(r'\b([A-H])\b', f)
        if m: return m.group(1) == it['gold']
        return norm(it['opts'][ord(it['gold']) - 65]) in nf
    if it['kind'] == 'yn':
        if nf.startswith(('no', '否', '不', 'false')): y = False
        elif nf.startswith(('yes', '是', '对', '相同', '一样', 'true')): y = True
        else: return False
        return y == (it['gold'] in ('yes', '是'))
    if it['kind'] == 'bbh':
        g = norm(it['gold']); return nf.startswith(g) or nf == g or (len(g) <= 2 and re.match(r'\(?' + re.escape(it['gold']) + r'\)?', f.strip()) is not None)
    return any(norm(x) and norm(x) in nf for x in it['acc'])
by = collections.defaultdict(list); fails = []
for it, o in zip(items, outs):
    t = dec(o).strip(); ok = score(it, t); grp = it['task'].split('_')[0] if it['task'].startswith(('pz1', 'pz2')) else it['task']
    by[it['task']].append(ok)
    if not ok and len(fails) < 400: fails.append(dict(task=it['task'], q=it['q'][-300:], gold=it['gold'], out=t[-500:]))
acc = {k: round(100 * sum(v) / len(v), 1) for k, v in sorted(by.items())}
grp = collections.defaultdict(list)
for k, v in by.items(): grp['bbh' if k.startswith('bbh') else 'puzzles' if k.startswith('pz') else 'zh_sem' if k in ('c3', 'cluewsc', 'ocnli', 'afqmc', 'lcqmc', 'chid', 'cmrc') else 'fix' if k == 'fix' else 'en_sem'].extend(v)
summ = {k: round(100 * sum(v) / len(v), 1) for k, v in grp.items()}; summ['sem_all'] = round(100 * sum(sum(v) for v in by.values()) / sum(len(v) for v in by.values()), 1)
os.makedirs(f'/opt/saga_loop/eval/{a.name}', exist_ok=True)
json.dump(dict(summary=summ, tasks=acc), open(f'/opt/saga_loop/eval/{a.name}/sem.json', 'w'), ensure_ascii=False, indent=1)
with open(f'/opt/saga_loop/eval/{a.name}/sem_fails.jsonl', 'w') as f:
    for x in fails: f.write(json.dumps(x, ensure_ascii=False) + '\n')
print('SEM_DONE', a.name, json.dumps(summ), flush=True); print(json.dumps(acc), flush=True)
