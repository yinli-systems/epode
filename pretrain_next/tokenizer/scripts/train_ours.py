"""Train our byte-level BPE candidates (tok17 tooling family: HF tokenizers BpeTrainer, same 32 control tokens at ids 0-31,
single-digit numbers, max_token_length 32) on corpus/tok_train.jsonl (balanced en/zh/ar/code/maths/chat, NFC, deduplicated).
Variants of the pre-tokenizer regex:
  r1   = tok17 regex unchanged (Qwen2-style; \\p{L}+ letter runs -> combining marks such as Arabic harakat split words)
  r3   = r1 with combining marks kept inside letter runs ([\\p{L}\\p{M}]+), the fix for diacritised Arabic (and NFD/Indic text)
  r3d3 = r3 but numbers as 1-3 digit groups (only to measure what single digits cost)
Normaliser: NFC (no NFKC: it would fold full-width CJK punctuation, superscripts and maths letters).
usage: train_ours.py <vocab> <r1|r3|r3d3> [name]"""
import json, os, sys, time
from tokenizers import Tokenizer, Regex, decoders, models, normalizers, pre_tokenizers, trainers

ROOT = '/opt/pretrain_next/tokenizer'
R1 = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
R3 = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{M}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
R3D3 = R3.replace(r'|\p{N}|', r'|\p{N}{1,3}|')
REGEX = {'r1': R1, 'r3': R3, 'r3d3': R3D3}
SPECIALS = ['<|eot|>', '<|image|>', '<|audio|>', '<|video|>', '<|user|>', '<|assistant|>', '<|system|>', '<|think|>', '<|/think|>'] + [f'<|reserved_{i}|>' for i in range(23)]


def build(rx, nfc=True):
    t = Tokenizer(models.BPE(byte_fallback=False))
    if nfc: t.normalizer = normalizers.NFC()
    t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(REGEX[rx]), 'isolated'),
                                               pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    t.decoder = decoders.ByteLevel()
    return t


def docs():
    for l in open(f'{ROOT}/corpus/tok_train.jsonl'):
        yield json.loads(l)['t']


def main():
    vocab, rx = int(sys.argv[1]), sys.argv[2]
    name = sys.argv[3] if len(sys.argv) > 3 else f'ours_{rx}_{vocab // 1024}k'
    t = build(rx)
    tr = trainers.BpeTrainer(vocab_size=vocab, special_tokens=SPECIALS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                             show_progress=False, max_token_length=32)
    s = time.time(); t.train_from_iterator(docs(), tr)
    os.makedirs(f'{ROOT}/trained', exist_ok=True); t.save(f'{ROOT}/trained/{name}.json')
    ids = [t.token_to_id(x) for x in SPECIALS]
    assert ids == list(range(32)), ids
    print('TRAINED', name, t.get_vocab_size(), round(time.time() - s), 's', flush=True)


if __name__ == '__main__':
    main()
