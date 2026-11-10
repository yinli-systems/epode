"""Train byte-level BPE candidates on the 7B-mix sample (tok17/sample/sample.jsonl) and score them on its held-out set.
Pre-tokenizer variants: 'r1' = current regex (single digits); 'r2' = o200k-style (splits CamelCase / letter-case runs, single digits).
usage: tok_train17.py train <vocab> <r1|r2> | eval"""
import glob, json, os, sys, time
from tokenizers import Tokenizer, Regex, decoders, models, pre_tokenizers, trainers
ROOT = '/opt/keyframe-v12-20261106/tok17'
R1 = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
R2 = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
      r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
      r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
SPECIALS = ['<|eot|>', '<|image|>', '<|audio|>', '<|video|>', '<|user|>', '<|assistant|>', '<|system|>', '<|think|>', '<|/think|>'] + [f'<|reserved_{i}|>' for i in range(23)]


def docs():
    for l in open(f'{ROOT}/sample/sample.jsonl'):
        yield json.loads(l)['t']


def train(vocab, rx):
    t = Tokenizer(models.BPE(byte_fallback=False))
    t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(R1 if rx == 'r1' else R2), 'isolated'),
                                               pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    t.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab, special_tokens=SPECIALS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                             show_progress=False, max_token_length=32)
    s = time.time(); t.train_from_iterator(docs(), tr); t.save(f'{ROOT}/bpe{vocab}_{rx}.json')
    print('TRAINED', vocab, rx, round(time.time() - s), 's', flush=True)


def evaluate():
    import collections
    held = [json.loads(l) for l in open(f'{ROOT}/sample/heldout.jsonl')]
    by = collections.defaultdict(list)
    for h in held: by[h['d']].append(h['t'])
    w = json.load(open(f'{ROOT}/sample/report.json')); w = {k: v['weight'] for k, v in w.items() if isinstance(v, dict)}
    cands = sorted(glob.glob(f'{ROOT}/bpe*.json')) + ['/opt/keyframe-v12-20261106/tok/bpe49152.json', '/opt/keyframe-v12-20261106/tok/bpe65536.json']
    res = {}
    for f in cands:
        t = Tokenizer.from_file(f); name = os.path.basename(f)[:-5] + ('_old' if '/tok/' in f else '')
        per = {}
        for d, xs in by.items():
            b = sum(len(x.encode()) for x in xs); n = sum(len(e.ids) for e in t.encode_batch(xs, add_special_tokens=False))
            per[d] = round(b / n, 3)
        tpb = sum(w.get(d, 0) / per[d] for d in per) / sum(w.get(d, 0) for d in per)
        res[name] = dict(vocab=t.get_vocab_size(), bytes_per_token=round(1 / tpb, 4), per_domain=per)
        print('EVAL', name, res[name]['vocab'], res[name]['bytes_per_token'], flush=True)
    json.dump(res, open(f'{ROOT}/eval17.json', 'w'), indent=1); print('EVAL_DONE')


if __name__ == '__main__':
    if sys.argv[1] == 'train': train(int(sys.argv[2]), sys.argv[3])
    else: evaluate()

