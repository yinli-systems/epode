#!/usr/bin/env python3
"""v12 tokenizer: sample the real training mix, train byte-level BPE, compare with cl100k. CPU only, writes only under --root."""
import argparse, glob, json, os, random, shutil, time
from concurrent.futures import ThreadPoolExecutor
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import pyarrow.parquet as pq

C = '/workspace/keyframe_data_quality/quality_v9_50b_20261106/candidates'
MIX = {  # domain: (glob, sample MB)
    'edu_en': (f'{C}/fineweb_edu_100bt/*.parquet', 900), 'wiki_en': (f'{C}/wikipedia_en/*.parquet', 250),
    'wiki_zh': (f'{C}/wikipedia_zh/*.parquet', 600), 'code_py': (f'{C}/python_l2/*.parquet', 500),
    'code_doc': (f'{C}/opencoder_documentation/*.parquet', 150), 'math': (f'{C}/finemath4/*.parquet', 450),
    'math_web': (f'{C}/infiwebmath4/*.parquet', 150)}
SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
SPECIALS = ['<|eot|>', '<|image|>', '<|audio|>', '<|video|>', '<|user|>', '<|assistant|>', '<|system|>', '<|think|>', '<|/think|>'] + [f'<|reserved_{i}|>' for i in range(23)]


def sample_domain(root, dom, pat, mb):
    """Whole-file copy first: /workspace reads sequentially at ~190 MB/s, but Parquet's random reads crawl at ~0.2 MB/s."""
    rng = random.Random(dom)
    files = sorted(glob.glob(pat)); rng.shuffle(files)
    spool = f'{root}/spool_{dom}.parquet'
    got, out, ho = 0, open(f'{root}/sample/{dom}.jsonl', 'w'), open(f'{root}/heldout/{dom}.jsonl', 'w')
    picked = files[:6]
    per = mb * 2**20 // max(1, len(picked)) + 1
    for f in picked:
        shutil.copyfile(f, spool)
        n = 0
        for b in pq.ParquetFile(spool).iter_batches(batch_size=256, columns=['text'], use_threads=False):
            for t in b.column(0).to_pylist():
                if not t: continue
                (ho if rng.random() < .01 else out).write(json.dumps(t, ensure_ascii=False) + '\n'); n += len(t.encode())
            if n >= per: break
        got += n
    os.remove(spool)
    print('SAMPLED', dom, got >> 20, 'MB', flush=True)


def sample(root):
    os.makedirs(f'{root}/sample', exist_ok=True); os.makedirs(f'{root}/heldout', exist_ok=True)
    with ThreadPoolExecutor(len(MIX)) as pool:
        for r in [pool.submit(sample_domain, root, d, p, m) for d, (p, m) in MIX.items()]:
            r.result()


def docs(root):
    for f in sorted(glob.glob(f'{root}/sample/*.jsonl')):
        for l in open(f): yield json.loads(l)


def train(root, vocab):
    from tokenizers import Tokenizer, Regex, decoders, models, pre_tokenizers, trainers
    t = Tokenizer(models.BPE(byte_fallback=False))
    t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(SPLIT), 'isolated'), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    t.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab, special_tokens=SPECIALS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False, max_token_length=32)
    s = time.time(); t.train_from_iterator(docs(root), tr); t.save(f'{root}/bpe{vocab}.json')
    print('TRAINED', vocab, round(time.time() - s), 's', flush=True)


def compare(root):
    import tiktoken
    from tokenizers import Tokenizer
    enc = {'cl100k': lambda xs: [len(e) for e in tiktoken.get_encoding('cl100k_base').encode_ordinary_batch(xs, num_threads=16)]}
    for f in sorted(glob.glob(f'{root}/bpe*.json')):
        t = Tokenizer.from_file(f); enc[os.path.basename(f)[:-5]] = (lambda xs, t=t: [len(e.ids) for e in t.encode_batch(xs, add_special_tokens=False)])
    res = {}
    for f in sorted(glob.glob(f'{root}/heldout/*.jsonl')):
        xs = [json.loads(l) for l in open(f)][:4000]; by = sum(len(x.encode()) for x in xs)
        res[os.path.basename(f)[:-6]] = {k: round(by / sum(v(xs)), 3) for k, v in enc.items()}
    json.dump(res, open(f'{root}/compare.json', 'w'), indent=1); print('BYTES_PER_TOKEN', json.dumps(res), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('step'); ap.add_argument('--root', required=True); ap.add_argument('--vocab', type=int, default=65536)
    a = ap.parse_args()
    {'sample': lambda: sample(a.root), 'train': lambda: train(a.root, a.vocab), 'compare': lambda: compare(a.root)}[a.step]()
