"""Build the K-stage (knowledge CPT) mix by byte budgets with random line sampling; writes /opt/saga_loop/data/kmix/*.jsonl and src_k.json.
~3B tokens: zh ~40% (zh_edu, wiki_zh), en ~45% (wiki_en, fineweb_edu, Nemotron-HQ), tier-2 multilingual ~6%, books, + chat/long replay."""
import json, os, random, glob
K = '/opt/saga_loop/data/kcpt2'; O = '/opt/saga_loop/data/kmix'; os.makedirs(O, exist_ok=True); R = random.Random(42); GB = 1 << 30
B = {f'{K}/zh_edu.jsonl': 2.6, f'{K}/wiki_zh.jsonl': 1.3, f'{K}/wiki_en.jsonl': 2.2, f'{K}/fineweb_edu.jsonl': 1.8, f'{K}/nemo_hq_med.jsonl': 1.0, f'{K}/pg19.jsonl': 0.3}
for l in ['spa_Latn', 'fra_Latn', 'deu_Latn', 'por_Latn', 'ita_Latn', 'ind_Latn', 'rus_Cyrl', 'vie_Latn']: B[f'{K}/fw2_{l}.jsonl'] = 0.07
for l in ['jpn_Jpan', 'kor_Hang']: B[f'{K}/fw2_{l}.jsonl'] = 0.03
kp = sorted(glob.glob('/opt/saga_loop/data/big/know_parts/*.jsonl'))
src = []
for f, gb in list(B.items()) + [('KNOWPARTS', 1.0)]:
    files = kp if f == 'KNOWPARTS' else [f]; tot = sum(os.path.getsize(x) for x in files); p = min(1.0, gb * GB / tot)
    name = 'knowhq' if f == 'KNOWPARTS' else os.path.basename(f)[:-6]; out = f'{O}/{name}.jsonl'; n = w = 0
    if not os.path.exists(out + '.done'):
        with open(out, 'w') as g:
            for x in files:
                for line in open(x):
                    if R.random() < p and len(line) > 400: g.write(line); n += 1; w += len(line)
        open(out + '.done', 'w').write(json.dumps(dict(n=n, gb=round(w / GB, 2))))
    print(name, open(out + '.done').read(), flush=True)
    src.append([name, out, 'lm', 99999999, 1.0, False])
# replay: long docs (keep 64k skill), chat SFT (keep chat format), math/reasoning/code
src += [['long_web2', '/opt/saga_loop/data/cpt2/long_web.jsonl', 'lm', 4000, 1.0, False],
        ['r16_sem', '/opt/saga_loop/data/big/r16_sem.jsonl', 'chat', 30000, 0.5, False], ['r13', '/opt/saga_loop/data/r13_sft.jsonl', 'chat', 99999, 0.5, False],
        ['r12_sft', '/opt/saga_loop/data/r12_sft.jsonl', 'chat', 99999, 0.5, False], ['math_sft2', '/opt/saga_loop/data/r3/math_sft2.jsonl', 'chat', 15000, 0.5, False],
        ['code_sft', '/opt/saga_loop/data/r3/code_sft.jsonl', 'chat', 99999, 0.5, False], ['rft_math', '/opt/saga_loop/data/r5/rft_sft.jsonl', 'chat', 99999, 0.5, False]]
json.dump(src, open('/opt/saga_loop/code/src_k.json', 'w'), indent=0); print('KMIX_DONE', len(src), flush=True)
