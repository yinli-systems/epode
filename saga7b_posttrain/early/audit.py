"""Data quality audit: per dataset sample 3000 rows -> stats: empty/short assistant, signoff, loops, mojibake, special-token leaks, AI-disclaimers,
refusals, truncation, language of reply vs user, exact-dup rate, length. usage: audit.py"""
import json, re, random, collections, os, sys
sys.path.insert(0, '/opt/saga_loop/code')
from stopclean import SIGNOFF
R = random.Random(0)
F = {'r13_sft': '/opt/saga_loop/data/r13_sft.jsonl', 'r12_sft': '/opt/saga_loop/data/r12_sft.jsonl', 'math_sft2': '/opt/saga_loop/data/r3/math_sft2.jsonl', 'rft_math': '/opt/saga_loop/data/r5/rft_sft.jsonl',
     'code_sft': '/opt/saga_loop/data/r3/code_sft.jsonl', 'math_big': '/opt/saga_loop/data/big/math_big.jsonl', 'multistep': '/opt/saga_loop/data/big/multistep_60k.jsonl', 'puzzles120k': '/opt/saga_loop/data/big/puzzles_120k.jsonl',
     'if_prompts': '/opt/saga_loop/data/big/if_prompts_60k.jsonl', 'chatqa2': '/opt/saga_loop/data/big/chatqa2_long.jsonl', 'longalign': '/opt/saga_loop/dl/long/THUDM__LongAlign-10k/long.jsonl',
     'longwriter': '/opt/saga_loop/dl/long/THUDM__LongWriter-6k/long.jsonl', 'longmagpie': '/opt/saga_loop/data/big/longmagpie.jsonl', 'lc_mdqa': '/opt/saga_loop/data/lc32/lc_mdqa.jsonl', 'lc_kv': '/opt/saga_loop/data/lc32/lc_kv.jsonl',
     'teacher_if': '/opt/saga_chat/data/mix/teacher_if.jsonl', 'rlvr_ifeval': '/opt/saga_chat/data/mix/v4_canto_rlvr.noleak.jsonl', 'honesty': '/opt/saga_chat/data/mix/v2_canto_hon.clean.jsonl', 'r8_mtgen': '/opt/saga_loop/data/r8_mtgen.jsonl', 'r12_rag': '/opt/saga_loop/data/r12_rag.jsonl'}
TXT = {'l3_long': '/opt/saga_loop/data/big/l3_long.jsonl', 'zh_edu': '/opt/saga_loop/data/kcpt2/zh_edu.jsonl', 'wiki_zh': '/opt/saga_loop/data/kcpt2/wiki_zh.jsonl', 'wiki_en': '/opt/saga_loop/data/kcpt2/wiki_en.jsonl',
       'fineweb_edu': '/opt/saga_loop/data/kcpt2/fineweb_edu.jsonl', 'nemo_hq': '/opt/saga_loop/data/kcpt2/nemo_hq_med.jsonl', 'pg19': '/opt/saga_loop/data/kcpt2/pg19.jsonl', 'fw2_spa': '/opt/saga_loop/data/kcpt2/fw2_spa_Latn.jsonl',
       'long_web2': '/opt/saga_loop/data/cpt2/long_web.jsonl', 'short_web2': '/opt/saga_loop/data/cpt2/short_web.jsonl'}
MOJI = re.compile(r'ï»¿|Ã[\x80-\xbf]|â€|锟斤拷|�'); SPEC = re.compile(r'<\|[a-z_]+\|>|<think>|</think>|\[INST\]'); AI = re.compile(r'(as an ai|作为一个?(人工智能|AI)|I am an AI language model|我是一个AI语言模型)', re.I)
REF = re.compile(r"(I'm sorry, but I can't|I cannot assist|I can't help with|我无法(提供|协助|帮助)|抱歉，我不能)", re.I)
def zh(s): return len(re.findall(r'[一-鿿]', s)) / max(1, len(s))
def loop(t):
    w = t.split() if zh(t) < 0.2 else list(t)
    n = 6 if zh(t) < 0.2 else 10; g = collections.Counter(tuple(w[i:i + n]) for i in range(0, max(0, len(w) - n), 2)); return bool(g) and g.most_common(1)[0][1] >= 4
def sample(p, k=3000):
    rows = []
    with open(p) as f:
        for i, l in enumerate(f):
            if i < k: rows.append(l)
            else:
                j = R.randint(0, i)
                if j < k: rows[j] = l
            if i > 400000: break
    return rows
rep = {}; EX = {}
for name, p in F.items():
    if not os.path.exists(p): rep[name] = 'MISSING'; continue
    rows = sample(p, 2000 if os.path.getsize(p) < 3e9 else 600); s = collections.Counter(); L = []; seen = set()
    for l in rows:
        try: r = json.loads(l)
        except Exception: s['bad_json'] += 1; continue
        m = r.get('messages', r if isinstance(r, list) else None)
        if isinstance(m, str):
            import ast; m = ast.literal_eval(m)
        if not m: s['no_msgs'] += 1; continue
        A = [x['content'] for x in m if x.get('role') == 'assistant']; Uu = [x['content'] for x in m if x.get('role') == 'user']
        if not A: s['no_asst'] += 1; continue
        a = A[-1]; u = Uu[-1] if Uu else ''; s['n'] += 1; L.append(sum(len(x.get('content', '')) for x in m))
        key = (Uu[0][:300] if Uu else '') + a[:200]
        if key in seen: s['dup'] += 1
        seen.add(key)
        s['empty_or_tiny'] += len(a.strip()) < 2; s['signoff'] += bool(re.search(SIGNOFF, a[-200:])) if isinstance(SIGNOFF, (str, re.Pattern)) else 0
        s['loop'] += loop(a); s['mojibake'] += bool(MOJI.search(a + u)); s['spec_tok'] += bool(SPEC.search(a + u)); s['ai_disclaimer'] += bool(AI.search(a)); s['refusal'] += bool(REF.search(a[:300]))
        s['lang_mismatch'] += (zh(u) > 0.3 and zh(a) < 0.05 and 'english' not in u.lower() and '英文' not in u) or (zh(u) < 0.02 and zh(a) > 0.3 and '中文' not in u and 'chinese' not in u.lower())
        s['ends_mid'] += not re.search(r'[\.\!\?。！？…”"\)）\]】`$\d\w:：]\s*$', a.strip()[-3:] or 'x')
        EX.setdefault(name, []).append(m)
    n = max(1, s['n']); rep[name] = dict(n=s['n'], **{k: round(100 * v / n, 1) for k, v in s.items() if k != 'n'}, len_med=sorted(L)[len(L) // 2] if L else 0)
for name, p in TXT.items():
    if not os.path.exists(p): rep[name] = 'MISSING'; continue
    rows = sample(p, 800); s = collections.Counter(); L = []
    for l in rows:
        t = json.loads(l).get('text', ''); s['n'] += 1; L.append(len(t))
        s['mojibake'] += bool(MOJI.search(t[:5000])); s['spec_tok'] += bool(SPEC.search(t[:20000])); s['loop'] += loop(t[:6000])
        s['boiler'] += bool(re.search(r'(cookie|privacy policy|subscribe|All rights reserved|版权所有|点击查看|免责声明)', t[:3000], re.I))
        s['tiny'] += len(t) < 300
        EX.setdefault(name, []).append(t)
    n = max(1, s['n']); rep[name] = dict(n=s['n'], **{k: round(100 * v / n, 1) for k, v in s.items() if k != 'n'}, len_med=sorted(L)[len(L) // 2])
for k, v in rep.items(): print(k, json.dumps(v, ensure_ascii=False))
json.dump({k: v[:40] for k, v in EX.items()}, open('/opt/saga_loop/tmp/audit_examples.json', 'w'), ensure_ascii=False)
