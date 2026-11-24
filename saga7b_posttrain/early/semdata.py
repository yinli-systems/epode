"""Semantic-understanding task loaders -> unified items {task, lang, q, gold, acc, opts}. split='train' or 'eval' (eval uses validation/test splits only)."""
import glob, json, random, re, ast
import numpy as np, pandas as pd
D = '/opt/saga_loop/dl/sem'
L = 'ABCDEFGH'
def rp(p): f = sorted(glob.glob(f'{D}/{p}*.parquet')); return pd.concat([pd.read_parquet(x) for x in f]) if f else None
def mc(task, lang, stem, opts, gi):
    lines = '\n'.join(f"{L[i]}. {o}" for i, o in enumerate(opts))
    return dict(task=task, lang=lang, q=f"{stem}\n{lines}", gold=L[gi], acc=[L[gi], str(opts[gi])], opts=list(map(str, opts)), kind='mc')
def yn(task, lang, q, y):
    g = ('是' if y else '否') if lang == 'zh' else ('yes' if y else 'no')
    return dict(task=task, lang=lang, q=q, gold=g, acc=[g], kind='yn')
def L_(x): return list(x) if isinstance(x, (list, np.ndarray)) else ast.literal_eval(x) if isinstance(x, str) else list(x)
def load(split, R=None):
    R = R or random.Random(0); sp = lambda tr, ev: tr if split == 'train' else ev; out = []
    d = rp(sp('aps__super_glue/wic/train', 'aps__super_glue/wic/validation'))
    for r in d.itertuples(): out.append(yn('wic', 'en', f"Does the word \"{r.word}\" have the same meaning in these two sentences?\n1. {r.sentence1}\n2. {r.sentence2}", int(r.label) == 1))
    d = rp(sp('aps__super_glue/wsc.fixed/train', 'aps__super_glue/wsc.fixed/validation'))
    for r in d.itertuples(): out.append(yn('wsc', 'en', f"Sentence: {r.text}\nIn this sentence, does \"{r.span2_text}\" refer to \"{r.span1_text}\"?", int(r.label) == 1))
    d = rp(sp('aps__super_glue/copa/train', 'aps__super_glue/copa/validation'))
    for r in d.itertuples(): out.append(mc('copa', 'en', f"{r.premise}\nWhat was the {'cause' if r.question == 'cause' else 'most likely result'}?", [r.choice1, r.choice2], int(r.label)))
    d = rp(sp('aps__super_glue/rte/train', 'aps__super_glue/rte/validation'))
    for r in d.itertuples(): out.append(yn('rte', 'en', f"Passage: {r.premise}\nBased only on the passage, is this statement definitely true? \"{r.hypothesis}\"", int(r.label) == 0))
    d = rp(sp('allenai__winogrande/winogrande_xl/train', 'allenai__winogrande/winogrande_xl/validation'))
    d = d.sample(min(6000 if split == 'train' else 300, len(d)), random_state=1)
    for r in d.itertuples(): out.append(mc('winogrande', 'en', f"Which option best fills the blank?\n{r.sentence}", [r.option1, r.option2], int(r.answer) - 1))
    for rd in ['1', '2', '3']:
        d = rp(sp(f'facebook__anli/plain_text/train_r{rd}', f'facebook__anli/plain_text/test_r{rd}'))
        d = d.sample(min(5000 if split == 'train' else 100, len(d)), random_state=2)
        for r in d.itertuples(): out.append(mc('anli', 'en', f"Premise: {r.premise}\nHypothesis: {r.hypothesis}\nGiven the premise, the hypothesis is:", ['definitely true', 'possibly true or false (cannot tell)', 'definitely false'], int(r.label)))
    d = rp(sp('ehovy__race/all/train', 'ehovy__race/all/validation')); d = d.sample(min(8000 if split == 'train' else 200, len(d)), random_state=3)
    for r in d.itertuples(): out.append(mc('race', 'en', f"{r.article}\n\nQuestion: {r.question}", L_(r.options), L.index(r.answer)))
    f = pd.read_csv(f"{D}/nightingal3__fig-qa/{'train' if split == 'train' else 'dev'}.csv"); f = f.sample(min(5000 if split == 'train' else 300, len(f)), random_state=12)
    for r in f.itertuples(): out.append(mc('figqa', 'en', f"What does this figurative sentence mean?\n\"{r.startphrase}\"", [r.ending1, r.ending2], int(r.labels)))
    if split == 'train':
        f = pd.read_csv(f"{D}/pkavumba__balanced-copa/train.csv")
        for r in f.itertuples(): out.append(mc('copa', 'en', f"{r.premise}\nWhat was the {'cause' if r.question == 'cause' else 'most likely result'}?", [r.choice1, r.choice2], int(r.label)))
        d = rp('aps__super_glue/boolq/train').sample(5000, random_state=4)
        for r in d.itertuples(): out.append(yn('boolq', 'en', f"{r.passage}\n\nQuestion: {r.question}?", int(r.label) == 1))
    # Chinese
    d = rp(sp('clue__clue/c3/train', 'clue__clue/c3/validation')); d = d.sample(min(8000 if split == 'train' else 200, len(d)), random_state=5)
    for r in d.itertuples():
        ch = L_(r.choice)
        if r.answer in ch: out.append(mc('c3', 'zh', '\n'.join(L_(r.context)) + f"\n\n问题：{r.question}", ch, ch.index(r.answer)))
    d = rp(sp('clue__clue/cluewsc2020/train', 'clue__clue/cluewsc2020/validation'))
    for r in d.itertuples():
        t = r.target if isinstance(r.target, dict) else ast.literal_eval(str(r.target))
        out.append(yn('cluewsc', 'zh', f"句子：{r.text}\n这句话里的“{t['span2_text']}”指的是“{t['span1_text']}”吗？", int(r.label) == 0))
    for nm in (['ocnli', 'cmnli'] if split == 'train' else ['ocnli']):
        d = rp(f'clue__clue/{nm}/' + ('train' if split == 'train' else 'validation')); d = d[d.label.astype(int) >= 0]
        d = d.sample(min(6000 if split == 'train' else 200, len(d)), random_state=6)
        for r in d.itertuples(): out.append(mc('ocnli', 'zh', f"前提：{r.sentence1}\n假设：{r.sentence2}\n根据前提，这个假设：", ['一定正确', '可能正确也可能错误（无法判断）', '一定错误'], [1, 0, 2][int(r.label)]))
    d = rp(sp('clue__clue/afqmc/train', 'clue__clue/afqmc/validation')); d = d.sample(min(4000 if split == 'train' else 150, len(d)), random_state=7)
    for r in d.itertuples(): out.append(yn('afqmc', 'zh', f"下面两句话问的是同一个意思吗？\n1. {r.sentence1}\n2. {r.sentence2}", int(r.label) == 1))
    d = rp(sp('C-MTEB__LCQMC/data/train', 'C-MTEB__LCQMC/data/test')); d = d.sample(min(4000 if split == 'train' else 150, len(d)), random_state=8)
    for r in d.itertuples(): out.append(yn('lcqmc', 'zh', f"下面两句话意思相同吗？\n1. {r.sentence1}\n2. {r.sentence2}", int(r.score) == 1))
    d = rp(sp('clue__clue/chid/train', 'clue__clue/chid/validation')); d = d.sample(min(12000 if split == 'train' else 600, len(d)), random_state=9); n_ch = 0
    for r in d.itertuples():
        cont = L_(r.content); ans = r.answers if isinstance(r.answers, dict) else None
        if ans is None: continue
        txt = list(ans['text']); cands = L_(r.candidates); tags = [t for c in cont for t in re.findall(r'#idiom\d+#', c)]
        if len(tags) != len(txt): continue
        k = 0
        for c in cont:
            tg = re.findall(r'#idiom\d+#', c)
            if len(tg) == 1 and txt[k] in cands:
                opts = R.sample([x for x in cands if x != txt[k]], 3) + [txt[k]]; R.shuffle(opts)
                out.append(mc('chid', 'zh', f"选择最合适的成语填入空格：\n{c.replace(tg[0], '____')[:600]}", opts, opts.index(txt[k]))); n_ch += 1
                break
            k += len(tg)
        if split == 'eval' and n_ch >= 200: break
    d = rp(sp('clue__clue/cmrc2018/train', 'clue__clue/cmrc2018/validation')); d = d.sample(min(5000 if split == 'train' else 150, len(d)), random_state=10)
    for r in d.itertuples():
        a = r.answers if isinstance(r.answers, dict) else None
        if a is None: continue
        g = list(a['text']); out.append(dict(task='cmrc', lang='zh', q=f"{r.context}\n\n根据上文回答：{r.question}", gold=g[0], acc=list(set(g)), kind='span'))
    if split == 'train':
        for lg in ['zh', 'en']:
            d = rp(f'google-research-datasets__paws-x/{lg}/train').sample(8000, random_state=13)
            for r in d.itertuples():
                q = (f"下面两句话意思相同吗？注意词序和细微差别。\n1. {r.sentence1}\n2. {r.sentence2}" if lg == 'zh' else f"Do these two sentences mean the same thing? Watch word order and small changes.\n1. {r.sentence1}\n2. {r.sentence2}")
                out.append(yn('pawsx_' + lg, lg, q, int(r.label) == 1))
        d = rp('google-research-datasets__paws/labeled_final/train').sample(6000, random_state=14)
        for r in d.itertuples(): out.append(yn('paws', 'en', f"Are these two sentences paraphrases of each other?\n1. {r.sentence1}\n2. {r.sentence2}", int(r.label) == 1))
        d = rp('facebook__xnli/zh/train'); d = d[d.label.astype(int) >= 0].sample(8000, random_state=15)
        for r in d.itertuples(): out.append(mc('xnli', 'zh', f"前提：{r.premise}\n假设：{r.hypothesis}\n根据前提，这个假设：", ['一定正确', '可能正确也可能错误（无法判断）', '一定错误'], int(r.label)))
    return out
BBH = ['disambiguation_qa', 'logical_deduction_five_objects', 'tracking_shuffled_objects_five_objects', 'navigate', 'date_understanding', 'snarks', 'hyperbaton', 'causal_judgement', 'web_of_lies', 'temporal_sequences', 'penguins_in_a_table', 'formal_fallacies', 'reasoning_about_colored_objects']
def load_bbh(n=40):
    out = []
    for t in BBH:
        d = rp(f'lukaemon__bbh/{t}/test').sample(n, random_state=11)
        for r in d.itertuples(): out.append(dict(task='bbh_' + t, lang='en', q=r.input, gold=r.target.strip('()'), acc=[r.target.strip('()')], kind='bbh'))
    return out
