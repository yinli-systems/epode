#!/usr/bin/env python3
"""Lettered multiple-choice questions in chat form (2026-11-22, Saga Chat v1). Canto's chat SFT kept avg8 but lost ~1 point of
MMLU-Pro: the chat data had almost no "answer with the letter" items, and the base was trained to answer exam questions that
way. Source: cais/mmlu auxiliary_train (ARC / OBQA / RACE / MCTest training questions, NOT MMLU test items); every item goes
through decon_chat.py against all scored sets afterwards. Styles: 50% bare letter ("B"), 30% "The answer is B.", 20% one-line
reason + answer is NOT generated here (no teacher): only the first two, both exact.
usage: mcq_chat.py OUT.jsonl [--n 6000]"""
import json, random, sys
from datasets import load_dataset
out = sys.argv[1]; n = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 6000
ds = load_dataset('cais/mmlu', 'auxiliary_train', split='train')
rng = random.Random(5); idx = list(range(len(ds))); rng.shuffle(idx); L = 'ABCD'
INTRO = ['Answer with the letter of the correct option.', 'Which option is correct? Reply with the letter only.',
         'Choose the correct answer.', '']
w = 0
with open(out, 'w') as f:
    for i in idx:
        r = ds[i]; r = r.get('train', r)
        q, ch, a = r['question'].strip(), r['choices'], int(r['answer'])
        if len(ch) != 4 or not q or len(q) > 1500: continue
        intro = rng.choice(INTRO)
        user = (intro + '\n\n' if intro else '') + q + '\n' + '\n'.join(f'{L[k]}. {c}' for k, c in enumerate(ch))
        ans = L[a] if (intro and 'only' in intro) or rng.random() < 0.55 else f'The answer is {L[a]}.'
        f.write(json.dumps({'id': f'mcq-{i}', 'src': 'mcq_aux', 'lang': 'en',
                            'messages': [{'role': 'user', 'content': user}, {'role': 'assistant', 'content': ans}]}) + '\n'); w += 1
        if w >= n: break
print('MCQ_CHAT', w)
