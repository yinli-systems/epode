"""DECISION (e): special/reserved rows, chat-template tokens, digit and whitespace handling for the 4 candidates."""
import json, sys
sys.path.insert(0, '/opt/pretrain_next/tokenizer/scripts')
import tok_registry as TR
from tokenizers import Tokenizer
reg = {**TR.public(), **TR.ours()}
out = {}
PROBES = {'digits': '12345678 3.14159 2026-11-29', 'indent': 'def f(x):\n        return x  \n\t\tpass\n\n\n', 'ar': 'السلام عليكم ورحمة الله', 'zh': '机器学习模型的训练数据质量',
          'think': '<think>\nreason\n</think>', 'im': '<|im_start|>user\nhi<|im_end|>'}
for k in ['tok17_65k', 'tok17x_128k_r3', 'qwen3', 'qwen3.8_teacher']:
    t = reg[k](); j = json.load(open(t.path)); added = j.get('added_tokens', [])
    sp = [a['content'] for a in added if a.get('special')]
    r = dict(vocab_file=t.path, base_vocab=len(j['model']['vocab']), n_added=len(added), n_special=len(sp),
             special_sample=sp[:12] + (['...'] + sp[-6:] if len(sp) > 18 else sp[12:]),
             reserved_like=sum(('reserved' in s or 'extra' in s or 'PAD' in s.upper()) for s in sp),
             pretok=json.dumps(j.get('pre_tokenizer'))[:400], norm=json.dumps(j.get('normalizer'))[:150])
    r['probes'] = {n: [(t.token_bytes(i) or ('<SP:%d>' % i).encode()).decode('utf-8', 'replace') for i in t.encode(s)] for n, s in PROBES.items()}
    out[k] = r; print(k, r['base_vocab'], r['n_added'], r['n_special'], r['reserved_like']); print(' ', r['special_sample'])
    for n, v in r['probes'].items(): print('  ', n, len(v), v[:30])
json.dump(out, open('/opt/pretrain_next/tokenizer/results/decision_risks.json', 'w'), indent=1, ensure_ascii=False)
