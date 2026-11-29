"""Tokenise the LM-proxy training stream (corpus/lm_train.jsonl, identical bytes for every tokenizer) and the held-out domains
for one tokenizer -> cache/lm/<name>/{train.u32, held.npz, meta.json}. Documents are separated by one separator id (the tokenizer's
EOT/EOS-like id), held-out documents are stored one by one with their byte counts, so bits-per-byte is exact.
usage: lm_tokenize.py <name>"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tok_registry as R

SEP = {'cl100k': 100257, 'o200k': 199999, 'qwen2.5': 151643, 'qwen3': 151643, 'deepseek_v3': 1, 'mistral_tekken': 2, 'xlmr_unigram': 2,
       'bloom': 2, 'qwen3.8_teacher': 248044, 'allam_sp': 2, 'falcon_h1': 11}


def main():
    name = sys.argv[1]; tok = R.all_toks()[name]()
    sep = SEP.get(name, 0)
    out = f'{R.ROOT}/cache/lm/{name}'; os.makedirs(out, exist_ok=True)
    docs = [json.loads(l)['t'] for l in open(f'{R.ROOT}/corpus/lm_train.jsonl')]
    nbytes = sum(len(d.encode()) for d in docs)
    arr = []
    for i in range(0, len(docs), 20000):
        for e in tok.encode_batch(docs[i:i + 20000]): arr.append(sep); arr.extend(e)
    np.asarray(arr, dtype=np.uint32).tofile(f'{out}/train.u32')
    held = {}
    for f in sorted(glob.glob(f'{R.ROOT}/corpus/heldout/*.jsonl')):
        d = os.path.basename(f)[:-6]; xs = [json.loads(l)['t'] for l in open(f)][:400]
        enc = tok.encode_batch(xs)
        held[d + '__ids'] = np.asarray([i for e in enc for i in e], dtype=np.uint32)
        held[d + '__lens'] = np.asarray([len(e) for e in enc], dtype=np.int64)
        held[d + '__bytes'] = np.asarray([len(x.encode()) for x in xs], dtype=np.int64)
    np.savez(f'{out}/held.npz', **held)
    json.dump(dict(name=name, vocab=tok.vocab, sep=sep, train_tokens=len(arr), train_bytes=nbytes), open(f'{out}/meta.json', 'w'))
    print('LMTOK', name, tok.vocab, len(arr), nbytes, round(nbytes / len(arr), 3), flush=True)


if __name__ == '__main__':
    main()
