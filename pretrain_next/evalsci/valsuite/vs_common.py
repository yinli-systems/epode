"""Shared helpers of the validation suite (evalsci/valsuite). CPU only, no model code here.

The 13-gram hash is a byte-for-byte copy of pretrain_next/code/build_reels_next.py (word_ids / hash_word / ngrams), so the
suite's blocklist (valsuite_13gram.npy) can be concatenated with the flagship builder's evaluation table and every suite
document is then excluded from the flagship training data by construction.
"""
import hashlib, json, os, re
import numpy as np

N = 13
WORD = re.compile(r'[㐀-鿿]|[^\W_]+', re.UNICODE)
POWERS = np.array([pow(0x9E3779B97F4A7C15, i, 1 << 64) for i in range(N)], dtype=np.uint64)
_CACHE = {}
CONTROL_STRINGS = ('<|eot|>', '<|user|>', '<|assistant|>', '<|system|>', '<|reserved_0|>', '<|end|>', '<|im_start|>',
                   '<|im_end|>', '<|endoftext|>', '<|think|>', '<|/think|>')


def hash_word(word):
    value = _CACHE.get(word)
    if value is None:
        value = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest(), 'little')
        if len(_CACHE) < 4_000_000:
            _CACHE[word] = value
    return value


def word_ids(text):
    words = WORD.findall(text.lower())
    if len(words) < N:
        return None
    return np.fromiter((hash_word(w) for w in words), dtype=np.uint64, count=len(words))


def ngrams(text):
    ids = word_ids(text)
    if ids is None:
        return np.empty(0, dtype=np.uint64)
    out = np.zeros(len(ids) - N + 1, dtype=np.uint64)
    with np.errstate(over='ignore'):
        for j in range(N):
            out += ids[j:j + len(out)] * POWERS[j]     # wraps modulo 2^64 by design (same as the builder)
    return out


def hits(table, text):
    """Number of distinct 13-gram windows of text that are in the sorted table."""
    g = np.unique(ngrams(text))
    if not len(g) or table is None or not len(table):
        return 0
    at = np.searchsorted(table, g)
    at[at == len(table)] = 0
    return int((table[at] == g).sum())


def doc_hash(text):
    return int.from_bytes(hashlib.blake2b(text.encode('utf-8', 'replace'), digest_size=8).digest(), 'little')


def strip_controls(text):
    for c in CONTROL_STRINGS:
        if c in text:
            text = text.replace(c, '')
    return text


def nbytes(s):
    return len(s.encode('utf-8'))


def cut_bytes(text, max_bytes, at_boundary=True):
    """Prefix of text with at most max_bytes UTF-8 bytes, cut at a paragraph / line / sentence boundary when possible."""
    b = text.encode('utf-8')
    if len(b) <= max_bytes:
        return text
    t = b[:max_bytes].decode('utf-8', 'ignore')
    if at_boundary:
        for sep in ('\n\n', '\n', '. ', '。'):
            k = t.rfind(sep)
            if k > 0.7 * len(t):
                return t[:k + len(sep)].rstrip()
    return t


def lang_of(text):
    zh = len(re.findall(r'[一-鿿]', text[:4000])); ar = len(re.findall(r'[؀-ۿ]', text[:4000]))
    n = max(1, len(text[:4000]))
    return 'zh' if zh / n > 0.2 else ('ar' if ar / n > 0.2 else 'en')


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()
