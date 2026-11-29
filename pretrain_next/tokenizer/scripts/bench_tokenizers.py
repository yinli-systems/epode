"""Benchmark tokenizers on the balanced held-out corpus (corpus/heldout/*.jsonl).
Per domain: bytes/token, chars/token, tokens/word, partial-character ("byte-fallback") token share, unk share, exact round-trip.
Global: vocab utilisation, Renyi efficiency (alpha 2.5), single-token coverage of the 3,000 most frequent Chinese characters and of
the 2,000 most frequent Arabic words, digit grouping, code indentation, encode speed, embedding/head cost at d=3072.
usage: bench_tokenizers.py <out.json> [name,name,...]"""
import collections, glob, json, math, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tok_registry as R

H = f'{R.ROOT}/corpus/heldout'
GROUPS = {'en': ['en_web', 'en_wiki', 'v12_wiki_en', 'v12_edu_en'], 'zh': ['zh_web', 'zh_wiki', 'v12_wiki_zh'],
          'ar': ['ar_web', 'ar_wiki', 'ar_books', 'ar_news'], 'code': None, 'math': ['math_arxiv', 'math_owm', 'math_fine', 'v12_math', 'v12_math_web'],
          'chat': ['chat_tulu', 'chat_aya'], 'num': ['num_gsm8k', 'num_web']}
MIX = {'en': .45, 'zh': .10, 'ar': .08, 'code': .15, 'math': .17, 'chat': .03, 'num': .02}   # assumed flagship byte mix for the aggregate
D, N_ACT_NONEMB = 3072, 2.91e9
CJK = re.compile('[一-鿿]'); ARW = re.compile('^[ء-يـً-ْٰ]+$')


def load():
    dom = {}
    for f in sorted(glob.glob(f'{H}/*.jsonl')):
        dom[os.path.basename(f)[:-6]] = [json.loads(l)['t'] for l in open(f)]
    GROUPS['code'] = [d for d in dom if d.startswith('code_') or d.startswith('v12_code')]
    return dom


def probes(dom):
    zc = collections.Counter(c for d in GROUPS['zh'] for t in dom[d] for c in CJK.findall(t))
    aw = collections.Counter(w for d in GROUPS['ar'] for t in dom[d] for w in t.split() if ARW.match(w))
    return [c for c, _ in zc.most_common(3000)], [w for w, _ in aw.most_common(2000)]


def bench(tok, dom, zh_chars, ar_words):
    res, use = {'per_domain': {}}, collections.Counter()
    for d, xs in dom.items():
        enc = tok.encode_batch(xs)
        nb = sum(len(x.encode()) for x in xs); nc = sum(len(x) for x in xs); nw = sum(len(x.split()) for x in xs)
        nt = sum(len(e) for e in enc)
        part = unk = 0
        for e in enc:
            use.update(e)
        for i, c in collections.Counter(i for e in enc for i in e).items():
            b = tok.token_bytes(i)
            if b is None:
                if i == tok.unk_id: unk += c
                continue
            try: b.decode('utf-8')
            except UnicodeDecodeError: part += c
        rt = sum(tok.decode(e) == x for e, x in zip(enc[:300], xs[:300])) / max(1, min(300, len(xs)))
        res['per_domain'][d] = dict(bytes_per_tok=round(nb / nt, 4), chars_per_tok=round(nc / nt, 4), tok_per_word=round(nt / max(1, nw), 4),
                                    partial_char_share=round(part / nt, 5), unk_share=round(unk / nt, 6), roundtrip=round(rt, 4), tokens=nt, bytes=nb)
    # aggregate
    g = {}
    for k, ds in GROUPS.items():
        ds = [d for d in ds if d in res['per_domain']]
        g[k] = sum(1 / res['per_domain'][d]['bytes_per_tok'] for d in ds) / len(ds)   # tokens per byte, mean over domains
    res['group_bytes_per_tok'] = {k: round(1 / v, 4) for k, v in g.items()}
    tpb = sum(MIX[k] * g[k] for k in MIX)
    res['mix_bytes_per_tok'] = round(1 / tpb, 4)
    # vocab use
    tot = sum(use.values()); V = tok.vocab
    res['vocab'] = V; res['vocab_used_share'] = round(sum(1 for i in use if tok.token_bytes(i) is not None) / V, 4)
    p = [c / tot for c in use.values()]; a = 2.5
    res['renyi_eff_2.5'] = round((1 / (1 - a)) * math.log(sum(x ** a for x in p)) / math.log(V), 4)
    srt = sorted(use.values()); res['tail_mass_rare_half'] = round(sum(srt[:len(srt) // 2]) / tot, 5)
    # coverage probes
    res['zh_top3000_single_token'] = round(sum(len(tok.encode(c)) == 1 for c in zh_chars) / len(zh_chars), 4)
    res['zh_top3000_bytes_fragmented'] = round(sum(len(tok.encode(c)) > 1 for c in zh_chars) / len(zh_chars), 4)
    res['ar_top2000_word_single_token'] = round(sum(len(tok.encode(' ' + w)) == 1 for w in ar_words) / len(ar_words), 4)
    res['ar_top2000_tok_per_word'] = round(sum(len(tok.encode(' ' + w)) for w in ar_words) / len(ar_words), 3)
    ar_diac = ' كَتَبَ الطَّالِبُ الدَّرْسَ فِي الْمَدْرَسَةِ'
    res['ar_diacritised_sentence_tokens'] = [len(tok.encode(ar_diac)), len(tok.encode(re.sub('[ً-ْ]', '', ar_diac)))]
    res['digits'] = {s: [tok.decode([i]) for i in tok.encode(s)] for s in ('1234567890', '3.14159', '2026-11-29', '1,234,567')}
    res['indent_tokens'] = {k: len(tok.encode('\n' + ' ' * k + 'return x')) for k in (4, 8, 12, 16, 24)}
    res['indent_tokens']['tab2'] = len(tok.encode('\n\t\treturn x'))
    # speed: single-thread encode loop over ~2 MB mixed text, and batch encode
    sample = [x for d in dom for x in dom[d][:25]]; mb = sum(len(x.encode()) for x in sample) / 1e6
    t0 = time.time()
    for x in sample: tok.encode(x)
    res['speed_1thread_MBps'] = round(mb / (time.time() - t0), 2)
    t0 = time.time(); tok.encode_batch(sample * 4); res['speed_batch_MBps'] = round(4 * mb / (time.time() - t0), 1)
    # model-side cost
    res['emb_params_M_tied'] = round(V * D / 1e6, 1); res['emb_head_params_M_untied'] = round(2 * V * D / 1e6, 1)
    res['train_GFLOP_per_byte'] = round(6 * (N_ACT_NONEMB + V * D) / res['mix_bytes_per_tok'] / 1e9, 4)
    res['head_share_of_flops'] = round(V * D / (N_ACT_NONEMB + V * D), 4)
    return res


def main():
    out = sys.argv[1]; names = sys.argv[2].split(',') if len(sys.argv) > 2 else None
    dom = load(); zh_chars, ar_words = probes(dom)
    allres = json.load(open(out)) if os.path.exists(out) else {}
    for n, mk in R.all_toks().items():
        if names and n not in names: continue
        try:
            t0 = time.time(); r = bench(mk(), dom, zh_chars, ar_words); allres[n] = r
            print('BENCH', n, r['vocab'], r['mix_bytes_per_tok'], json.dumps(r['group_bytes_per_tok']), round(time.time() - t0), 's', flush=True)
            json.dump(allres, open(out, 'w'), indent=1, ensure_ascii=False)
        except Exception as e:
            import traceback; traceback.print_exc(); print('BENCH_FAIL', n, e, flush=True)
    print('BENCH_DONE')


if __name__ == '__main__':
    main()
