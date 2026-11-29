"""tok17 extended with Arabic merges (backwards-compatible candidate).
Continued BPE training: Arabic pre-tokens (from the ar_* part of corpus/tok_train.jsonl, r3 pre-tokenizer) are first segmented
by tok17 itself; then the most frequent adjacent pair is merged repeatedly and each merge is APPENDED after tok17's 65,504
merges (lowest priority). Ids 0-65535 and all original merges are unchanged, so any text whose pre-tokens contain no merge
pair stays byte-identical (checked by eval: en/zh/code/maths encodings vs tok17). Only pre-tokens containing Arabic-script
characters are used, so the new merges only involve Arabic pieces.
Writes trained/tok17ar_<V>k_<r1|r3>.json for every requested size (one run, truncated merge list).
Mode "arzh" (tok17x_*) also learns merges on Chinese (CJK) pre-tokens, because tok17 turned out to fragment Chinese
(only 1,961 single-character CJK tokens; 22% of its tokens on zh wiki are partial-UTF-8 byte pieces).
usage: extend_tok17.py <total_vocab>[,<total_vocab>...] [ar|arzh]"""
import collections, heapq, json, multiprocessing as mp, re, sys, time
from tokenizers import Tokenizer, Regex, pre_tokenizers

ROOT = '/opt/pretrain_next/tokenizer'
TOK17 = '/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json'
sys.path.insert(0, f'{ROOT}/scripts')
from train_ours import R1, R3
AR = re.compile('[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]')
ZH = re.compile('[\u3000-\u303F\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\uFF00-\uFFEF]')
MODE = sys.argv[2] if len(sys.argv) > 2 else 'ar'
SCRIPT = AR if MODE == 'ar' else re.compile('[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF\u3000-\u303F\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\uFF00-\uFFEF]')
_pt = None


def _init():
    global _pt
    _pt = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(R3), 'isolated'), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])


def _count(lines):
    c = collections.Counter()
    for l in lines:
        t = json.loads(l)['t']
        import unicodedata
        t = unicodedata.normalize('NFC', t)
        raw = pre_tokenizers.Split(Regex(R3), 'isolated').pre_tokenize_str(t)
        for piece, _ in raw:
            if SCRIPT.search(piece):
                c[''.join(_bl(piece))] += 1
    return c


_BL = None


def _bl(s):
    global _BL
    if _BL is None:
        bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
        cs = bs[:]; n = 0
        for b in range(256):
            if b not in bs: bs.append(b); cs.append(256 + n); n += 1
        _BL = {b: chr(c) for b, c in zip(bs, cs)}
    return [_BL[b] for b in s.encode()]


def main():
    sizes = sorted(int(x) for x in sys.argv[1].split(','))
    s0 = time.time()
    pref = ('{"d": "ar_',) if MODE == 'ar' else ('{"d": "ar_', '{"d": "zh_')
    lines = [l for l in open(f'{ROOT}/corpus/tok_train.jsonl') if l.startswith(pref)]
    chunks = [lines[i::128] for i in range(128)]
    with mp.Pool(96) as p:
        words = collections.Counter()
        for c in p.imap_unordered(_count, chunks): words.update(c)
    words = {w: f for w, f in words.items() if f >= 2}
    print('ARABIC_PRETOKENS', len(words), sum(words.values()), round(time.time() - s0), 's', flush=True)
    j = json.load(open(TOK17)); vocab = j['model']['vocab']; inv = {v: k for k, v in vocab.items()}
    base = Tokenizer.from_file(TOK17)
    W, F = [], []
    for w, f in words.items():
        W.append([t.id for t in base.model.tokenize(w)]); F.append(f)
    before = sum(len(x) * f for x, f in zip(W, F))
    pc, where = collections.Counter(), collections.defaultdict(set)
    for i, (x, f) in enumerate(zip(W, F)):
        for a, b in zip(x, x[1:]): pc[(a, b)] += f; where[(a, b)].add(i)
    heap = [(-c, p) for p, c in pc.items()]; heapq.heapify(heap)
    merges, nxt, target = [], 65536, sizes[-1]
    while nxt < target and heap:
        c, p = heapq.heappop(heap)
        if -c != pc.get(p, 0) or -c < 2:
            if pc.get(p, 0) >= 2 and -c != pc[p]: heapq.heappush(heap, (-pc[p], p))
            continue
        a, b = p; s = inv[a] + inv[b]
        if len(s) > 32: pc[p] = 0; continue
        if s in vocab: nid = vocab[s]
        else: nid = nxt; vocab[s] = nid; inv[nid] = s; nxt += 1
        merges.append((inv[a], inv[b], nid))
        changed = collections.Counter()
        for i in list(where[p]):
            x, f = W[i], F[i]
            for q in zip(x, x[1:]): changed[q] -= f
            y, k = [], 0
            while k < len(x):
                if k + 1 < len(x) and x[k] == a and x[k + 1] == b: y.append(nid); k += 2
                else: y.append(x[k]); k += 1
            W[i] = y
            for q in zip(y, y[1:]): changed[q] += f; where[q].add(i)
        for q, d in changed.items():
            if d:
                pc[q] += d
                if pc[q] >= 2: heapq.heappush(heap, (-pc[q], q))
        pc[p] = 0
        if len(merges) % 2000 == 0: print('MERGES', len(merges), 'vocab', nxt, round(time.time() - s0), 's', flush=True)
    after = sum(len(x) * f for x, f in zip(W, F))
    print('ARABIC_TOKENS_ON_TRAIN', before, '->', after, round(before / after, 3), 'x', flush=True)
    orig_merges = j['model']['merges']
    as_list = isinstance(orig_merges[0], list)
    for V in sizes:
        mm = []
        for a, b, nid in merges:
            if nid >= V: break
            mm.append([a, b] if as_list else f'{a} {b}')
        for rx, regex in (('r1', R1), ('r3', R3)):
            k = json.loads(json.dumps(j)); k['model']['vocab'] = {s: i for s, i in vocab.items() if i < V}
            k['model']['merges'] = orig_merges + mm
            k['pre_tokenizer']['pretokenizers'][0]['pattern']['Regex'] = regex
            k['normalizer'] = {'type': 'NFC'} if rx == 'r3' else None
            json.dump(k, open(f'{ROOT}/trained/{"tok17ar" if MODE == "ar" else "tok17x"}_{V // 1024}k_{rx}.json', 'w'), ensure_ascii=False)
            t = Tokenizer.from_file(f'{ROOT}/trained/{"tok17ar" if MODE == "ar" else "tok17x"}_{V // 1024}k_{rx}.json')
            print('WROTE', V, rx, t.get_vocab_size(), len(mm), 'appended merges', flush=True)
    print('EXTEND_DONE', round(time.time() - s0), 's')


if __name__ == '__main__':
    main()
