#!/usr/bin/env python3
"""Client tokenizer for lm-eval's local-completions (served quality runs): a copy of our tokenizer whose post-processor
prepends <|eot|> (id 0), so add_bos_token=True gives [0] + ids, the input of the offline reference (HFLM add_bos_token=True,
runs17/fulleval7b.py). lm-eval's API model only sets add_special_tokens, and the plain tokenizer has no post-processor.
Positive control: ids of the new tokenizer == [0] + ids of the old one on sample strings.
usage: make_bos_tok.py <tokenizer dir> <new dir>"""
import json, os, shutil, sys
from transformers import AutoTokenizer
src, dst = sys.argv[1:3]
os.makedirs(dst, exist_ok=False)
d = json.load(open(os.path.join(src, 'tokenizer.json')))
assert d.get('post_processor') is None, 'tokenizer already has a post-processor'
d['post_processor'] = {'type': 'TemplateProcessing', 'single': [{'SpecialToken': {'id': '<|eot|>', 'type_id': 0}}, {'Sequence': {'id': 'A', 'type_id': 0}}],
                       'pair': [{'SpecialToken': {'id': '<|eot|>', 'type_id': 0}}, {'Sequence': {'id': 'A', 'type_id': 0}}, {'Sequence': {'id': 'B', 'type_id': 1}}],
                       'special_tokens': {'<|eot|>': {'id': '<|eot|>', 'ids': [0], 'tokens': ['<|eot|>']}}}
json.dump(d, open(os.path.join(dst, 'tokenizer.json'), 'w'), ensure_ascii=False)
for f in os.listdir(src):
    if f != 'tokenizer.json':
        shutil.copy(os.path.join(src, f), dst)
a, b = AutoTokenizer.from_pretrained(src), AutoTokenizer.from_pretrained(dst)
S = ['Question: Natalia sold clips to 48 of her friends in April.\nAnswer:', 'def f(x):\n    return x + 1\n', ' leading space']
ok = all(b(s)['input_ids'] == [0] + a(s, add_special_tokens=False)['input_ids'] for s in S) and \
     all(b(s, add_special_tokens=False)['input_ids'] == a(s, add_special_tokens=False)['input_ids'] for s in S)
print('BOS_TOK_OK' if ok else 'BOS_TOK_FAIL', b(S[0])['input_ids'][:6], flush=True)
