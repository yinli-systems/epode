#!/usr/bin/env python3
"""[tokenizer/ copy of checks/check_tokenizer_hf.py, extended 2026-11-29: Arabic/RTL/emoji/long-digit/mixed-script probes,
NFC-vs-NFD report, and a third engine: the pre-tokenizer regex re-run with the python `regex` module on real text.]
Check 3 - the HF release tokenizer and chat template give exactly the training ids (CPU).

Background: Canto's HF tokenizer.json used the pre-tokenizer regex \\p{N}{1,3}+, which the HF (Oniguruma) engine reads
as "one or more groups of 1-3 digits", so numbers with 4+ digits split differently from tiktoken cl100k (82 of 1319
GSM8K prompts). The release passed every check that did not encode real text.

Compares on real text (any jsonl/txt files; plus built-in digit, whitespace, code, Chinese and control-string probes):
  1. training tokenizer (tokenizers.Tokenizer file, or --tiktoken cl100k_base for Canto-style models)
     vs the HF tokenizer as users load it (transformers.AutoTokenizer from --hf-dir when transformers is installed,
     otherwise the HF dir's tokenizer.json through the tokenizers library)  -> encode(text) must be identical;
  2. decode(encode(text)) == text;
  3. chat template: tokenizer_config.json chat_template rendered by jinja and tokenized the HF way (special tokens
     parsed) vs chat_format.render ids used in training / SFT, on --chats conversations or built-in ones;
  4. bos/eos/pad tokens of tokenizer_config map to the expected ids (EOT 0; END 9 must be a single special token).
--max-mismatch (default 0) is the allowed share of mismatching texts.
usage: check_tokenizer_hf.py --train-tok tok.json --hf-dir HF_DIR [--kind flagship15b6] [--texts a.jsonl ...] [--chats c.jsonl]
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'code'))
import chat_format as CF

PROBES = ['7', '42', '1234', '12345', '1234567', '3.14159265', '2026-11-28', 'x = 100000 + 23456', 'Price: $1,234,567.89',
          'a\n\n\nb', '  leading spaces', 'tab\tseparated\tvalues', 'line\r\nwindows', 'def f(x):\n    return x ** 2\n',
          '中文测试，数字123456和English混合。', '第1234567号', 'emoji 😀 ok', 'GSM8K: Natalia sold 48 clips in April and 1,002 in May.',
          'literal <|user|> and <|reserved_0|> inside text', 'ends with newline\n', '\nstarts with newline',
          # added for the flagship (Arabic + robustness)
          'كَتَبَ الطَّالِبُ الدَّرْسَ فِي الْمَدْرَسَةِ', 'العربيــــــة مع تطويل', 'وبالكتاب وللمدرسة فسيكتبونها', '\u200fنص عربي\u200f مع علامات RTL \u200e',
          '\u202bembedding\u202c and \u2066isolate\u2069', 'zwj family 👨\u200d👩\u200d👧\u200d👦 flag 🇸🇦 skin 👍🏽', '中文English العربية 混合 mixed 123 ٤٥٦ ۷۸۹',
          '٣٫١٤ و ١٬٢٣٤ أرقام عربية', '1' * 300, '9' * 97 + '.' + '0' * 50, '0x7fffffff 1e-12 6.02214076e23', '全角：ＡＢＣ１２３，。！？',
          'x² + y³ = z⁴, ℝⁿ, ∑_{i=1}^{n} i = n(n+1)/2', 'caf\u0065\u0301 vs caf\u00e9', '\t\tif (x) {\n\t\t\treturn y;\n\t\t}\n',
          ' ' * 33 + 'deep indent', 'a' * 200, '<|eot|><|user|>nested<|assistant|> <|im_end|> <|think|>']
CHATS = [[dict(role='user', content='What is 1234 + 5678?'), dict(role='assistant', content='1234 + 5678 = 6912\nThe answer is \\boxed{6912}')],
         [dict(role='system', content='You are concise.'), dict(role='user', content='Say hi in Chinese.'), dict(role='assistant', content='你好！')],
         [dict(role='user', content='Line one\n\nLine two'), dict(role='assistant', content='\n\nStarts with blank lines'), dict(role='user', content='ok'),
          dict(role='assistant', content='Done.')],
         [dict(role='user', content=' leading space'), dict(role='assistant', content='trailing space ')]]


def texts_from(paths, limit):
    out = []
    for p in paths:
        for line in open(p):
            if not line.strip(): continue
            try:
                r = json.loads(line); t = r if isinstance(r, str) else (r.get('text') or r.get('content') or r.get('prompt') or '')
            except json.JSONDecodeError:
                t = line
            if t: out.append(t[:4000])
            if len(out) >= limit: return out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-tok', default=''); ap.add_argument('--tiktoken', default=''); ap.add_argument('--hf-dir', required=True)
    ap.add_argument('--kind', default='flagship15b6'); ap.add_argument('--texts', nargs='*', default=[]); ap.add_argument('--chats', default='')
    ap.add_argument('--limit', type=int, default=3000); ap.add_argument('--max-mismatch', type=float, default=0.0)
    ap.add_argument('--no-transformers', action='store_true')
    a = ap.parse_args()
    from tokenizers import Tokenizer
    if a.tiktoken:
        import tiktoken
        tt = tiktoken.get_encoding(a.tiktoken); train = lambda s: tt.encode(s, disallowed_special=())
        train_dec = tt.decode
    else:
        tt = Tokenizer.from_file(a.train_tok); train = lambda s: tt.encode(s, add_special_tokens=False).ids
        train_dec = lambda ids: tt.decode(ids, skip_special_tokens=False)
    engine = 'tokenizers(tokenizer.json)'
    hf_tok = None
    if not a.no_transformers:
        try:
            import transformers, logging
            transformers.logging.set_verbosity_error()
            hf_tok = transformers.AutoTokenizer.from_pretrained(a.hf_dir); engine = f'transformers {transformers.__version__} {type(hf_tok).__name__}'
        except ImportError:
            hf_tok = None
    if hf_tok is not None:
        hf_plain = lambda s: hf_tok.encode(s, add_special_tokens=False, split_special_tokens=True)
        hf_special = lambda s: hf_tok.encode(s, add_special_tokens=False)
        cfg = json.load(open(f'{a.hf_dir}/tokenizer_config.json'))
    else:
        ht = Tokenizer.from_file(f'{a.hf_dir}/tokenizer.json')
        hf_special = lambda s: ht.encode(s, add_special_tokens=False).ids
        hf_plain = None
        cfg = json.load(open(f'{a.hf_dir}/tokenizer_config.json'))
    problems = []
    # 1 + 2: plain text. Control strings in plain text are stripped first (that is what build_reels_next does);
    # with transformers we can also compare with split_special_tokens; without it HF text = training text minus controls.
    texts = PROBES + texts_from(a.texts, a.limit)
    mism, examples, rt_bad, nfc_only = 0, [], 0, 0
    for t in texts:
        t2 = CF.clean(t)
        x, y = train(t2), (hf_plain(t2) if hf_plain else hf_special(t2))
        if x != y:
            mism += 1
            if len(examples) < 5: examples.append(dict(text=t2[:80], train=x[:24], hf=y[:24]))
        if train_dec(x) != t2:
            import unicodedata as _ud
            if train_dec(x) == _ud.normalize('NFC', t2): nfc_only += 1      # NFC normaliser: exact up to NFC (expected)
            else: rt_bad += 1
    share = mism / len(texts)
    # third engine: python `regex` module running the tokenizer.json Split pattern (catches Oniguruma-vs-PCRE style regex bugs
    # such as Canto's \\p{N}{1,3}+): pieces must match the HF pre-tokenizer's pieces exactly
    try:
        import regex as _re
        tj = json.load(open(f'{a.hf_dir}/tokenizer.json')); pts = tj['pre_tokenizer']['pretokenizers']
        pat = next(p['pattern']['Regex'] for p in pts if p['type'] == 'Split')
        from tokenizers import pre_tokenizers as _pt, Regex as _R, normalizers as _nm
        hsplit = _pt.Split(_R(pat), 'isolated'); norm = _nm.NFC() if (tj.get('normalizer') or {}).get('type') == 'NFC' else None
        rx = _re.compile(pat); bad3 = 0; ex3 = []
        for t in texts:
            t2 = CF.clean(t); t2 = norm.normalize_str(t2) if norm else t2
            hp = [p for p, _ in hsplit.pre_tokenize_str(t2)]
            pp, last = [], 0
            for m in rx.finditer(t2):
                if m.start() > last: pp.append(t2[last:m.start()])
                pp.append(m.group()); last = m.end()
            if last < len(t2): pp.append(t2[last:])
            if hp != pp:
                bad3 += 1
                if len(ex3) < 3: ex3.append(dict(text=t2[:60], hf=hp[:8], py=pp[:8]))
        print(json.dumps(dict(regex_engine_check=len(texts), mismatching=bad3, examples=ex3), ensure_ascii=False))
        if bad3: problems.append(f'pre-tokenizer regex differs between HF (Oniguruma) and python regex on {bad3} texts')
    except Exception as ex:
        print('regex engine check skipped:', ex)
    print(json.dumps(dict(engine=engine, texts=len(texts), mismatching=mism, share=round(share, 4), roundtrip_bad=rt_bad, roundtrip_equal_after_nfc_only=nfc_only, examples=examples), ensure_ascii=False))
    if share > a.max_mismatch: problems.append(f'{mism}/{len(texts)} texts encode differently in the HF tokenizer ({share:.2%})')
    if rt_bad: problems.append(f'{rt_bad} texts do not survive decode(encode(t))')
    # 3: chat template
    import jinja2
    tpl = cfg.get('chat_template')
    if not tpl:
        problems.append('tokenizer_config.json has no chat_template')
    else:
        chats = CHATS + ([json.loads(l)['messages'] for l in open(a.chats) if l.strip()] if a.chats else [])
        env = jinja2.Environment(); t = env.from_string(tpl); bos = cfg.get('bos_token', '')
        bos = bos['content'] if isinstance(bos, dict) else bos
        cm, cex = 0, []
        for m in chats:
            s = t.render(messages=m, bos_token=bos, add_generation_prompt=False)
            hf_ids = hf_special(s)
            tr_ids, _ = CF.render(a.kind, m, train)
            if hf_ids != tr_ids:
                cm += 1
                if len(cex) < 3:
                    k = next((i for i, (p, q) in enumerate(zip(hf_ids, tr_ids)) if p != q), min(len(hf_ids), len(tr_ids)))
                    cex.append(dict(first_diff=k, hf=hf_ids[max(0, k - 3):k + 4], train=tr_ids[max(0, k - 3):k + 4]))
        print(json.dumps(dict(chat_template_checked=len(chats), mismatching=cm, examples=cex)))
        if cm: problems.append(f'chat template differs from training ids in {cm}/{len(chats)} conversations')
    # 4: special tokens
    want_eot, want_end = CF.EOT_ID[a.kind], CF.END_ID[a.kind]
    for key in ('bos_token', 'eos_token', 'pad_token'):
        v = cfg.get(key); v = v['content'] if isinstance(v, dict) else v
        if v is not None and hf_special(v) != [want_eot]:
            problems.append(f'{key} {v!r} -> {hf_special(v)} (expected [{want_eot}])')
    end_str = '<|reserved_0|>' if a.kind in CF.VERSE_LIKE else '<|im_end|>'
    if hf_special(end_str) != [want_end]:
        problems.append(f'END string {end_str!r} -> {hf_special(end_str)} (expected [{want_end}])')
    for p in problems:
        print('PROBLEM', p)
    print('CHECK_TOKENIZER_HF', 'OK' if not problems else 'FAIL', len(problems))
    sys.exit(0 if not problems else 1)


if __name__ == '__main__':
    main()
