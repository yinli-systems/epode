"""Teacher-simulated multi-turn conversations (3-5 assistant turns): seeds = first user turns of mt_v4 (en/zh) and pool
'multi' prompts (excluding eval-set overlaps). Each round: teacher-as-user writes the next user message (follow-up,
push-back, topic shift, emotional reveal, constraint change...), then teacher-as-Saga answers with the persona prompt.
usage: r8_mtgen.py OUT.jsonl N"""
import json, random, sys, os, ast
from vllm import LLM, SamplingParams
sys.path.insert(0, '/opt/saga_loop/code')
OUT, N = sys.argv[1], int(sys.argv[2]); R = random.Random(8)
import importlib.util
spec = importlib.util.spec_from_file_location('g', '/opt/saga_loop/code/r2_gen.py')
PERSONA = open('/opt/saga_loop/code/r2_gen.py').read().split('PERSONA = """')[1].split('"""')[0]
ms = lambda x: ast.literal_eval(x) if isinstance(x, str) else x
evalq = set()
for f in ['mt_bench', 'empathy_en', 'empathy_zh', 'zh_chat', 'rewrite']:
    for l in open(f'/opt/chat17/evalsets/{f}.jsonl'):
        for u in json.loads(l)['users']: evalq.add(u.strip()[:60])
seeds = []
for l in open('/workspace/saga_deep_runs/mt_v4.clean.jsonl'):
    r = json.loads(l); m = ms(r['messages'])
    if m and m[0]['role'] == 'user' and m[0]['content'].strip()[:60] not in evalq: seeds.append((m[0]['content'], r.get('lang', 'en')))
R.shuffle(seeds); seeds = seeds[:N]
MOVES = ["ask a sharp follow-up that goes deeper", "push back or disagree with something the assistant said", "share a personal feeling or detail that changes the context",
         "change one constraint and ask for a revised answer", "ask for a concrete example or a short draft", "switch to a related but new topic",
         "ask the assistant for its honest opinion", "make a joke or tease the assistant a little, then ask something", "ask to make the previous answer shorter or in a different format"]
USER_SYS = """You are role-playing a real human user chatting with an AI assistant. Write ONLY the user's next message: natural, specific,
1-4 sentences, in the same language as the conversation ({lang}). Your goal for this message: {move}. Do not write the assistant's reply."""
T = os.environ['TEACHER']
llm = LLM(T, max_model_len=16384, gpu_memory_utilization=float(os.environ.get('UTIL', '0.40')), seed=8, attention_backend='TRITON_ATTN')
convs = [[{'role': 'user', 'content': s}] for s, _ in seeds]; langs = [('Chinese' if g == 'zh' else 'English') for _, g in seeds]
nturn = [R.randint(3, 5) for _ in seeds]
spA = SamplingParams(temperature=0.75, top_p=0.9, max_tokens=1200, seed=8); spU = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=200, seed=9)
for t in range(5):
    live = [i for i in range(len(convs)) if convs[i][-1]['role'] == 'user']
    outs = llm.chat([[{'role': 'system', 'content': PERSONA}] + convs[i] for i in live], spA, use_tqdm=False)
    for i, o in zip(live, outs): convs[i].append({'role': 'assistant', 'content': o.outputs[0].text.strip(), 'fin': o.outputs[0].finish_reason})
    cont = [i for i in range(len(convs)) if sum(m['role'] == 'assistant' for m in convs[i]) < nturn[i]]
    if not cont: break
    flip = lambda c: [{'role': 'assistant' if m['role'] == 'user' else 'user', 'content': m['content']} for m in c]
    outs = llm.chat([[{'role': 'system', 'content': USER_SYS.format(lang=langs[i], move=R.choice(MOVES))}] + flip(convs[i]) for i in cont], spU, use_tqdm=False)
    for i, o in zip(cont, outs): convs[i].append({'role': 'user', 'content': o.outputs[0].text.strip().strip('"')})
    print('ROUND', t, 'live', len(cont), flush=True)
kept = 0
with open(OUT, 'w') as f:
    for k, c in enumerate(convs):
        if c[-1]['role'] != 'assistant' or any(m.get('fin') == 'length' for m in c): continue
        f.write(json.dumps(dict(id=f'mtg-{k}', src='r8_mtgen', messages=[{'role': m['role'], 'content': m['content']} for m in c]), ensure_ascii=False) + '\n'); kept += 1
print('MTGEN', len(convs), 'kept', kept)
