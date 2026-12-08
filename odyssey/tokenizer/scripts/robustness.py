"""Robustness of candidate tokenizers: build an HF release dir (tokenizer.json + the flagship tokenizer_config / chat template from
pretrain_next/ref/flagship15b6_hf_template, which /opt/pretrain_next/ref holds on the pod) and run check_tokenizer_hf_next.py on real
held-out text; plus targeted probes (literal control strings, long digit strings, emoji/RTL marks, mixed zh-en-ar, NFD input).
usage: robustness.py <name,...> [out_tag]"""
import json, os, shutil, subprocess, sys, unicodedata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tok_registry as R

TPL = '/opt/pretrain_next/ref/flagship15b6_hf_template'
H = f'{R.ROOT}/corpus/heldout'
PROBES = {
    'literal_controls': 'a <|eot|> b <|user|> c <|reserved_0|> d <|im_end|>',
    'digits_300': '1' * 300, 'digits_mixed': '٣٫١٤ ١٢٣٤٥ ۷۸۹ 12345 ①②③ ½',
    'emoji_zwj': '👨\u200d👩\u200d👧\u200d👦 🇸🇦 👍🏽', 'rtl_marks': '\u200fمرحبا\u200f \u200eabc\u200e \u202bx\u202c \u2067y\u2069',
    'mixed_zh_en_ar': '我们用 PyTorch 训练模型，العربية لغة جميلة，then evaluate on GSM8K 第3题。',
    'arabic_diacritics': 'وَقُلْ رَبِّ زِدْنِي عِلْمًا', 'arabic_tatweel': 'العـــــربية',
    'nfd_latin': unicodedata.normalize('NFD', 'café naïve résumé'), 'fullwidth': 'ＡＢＣ１２３，。！？：；',
    'code_tabs': '\tif x:\n\t\treturn [i ** 2 for i in range(10)]\n', 'latex': r'\frac{\partial^2 u}{\partial x^2} + \sum_{k=1}^{\infty} \frac{1}{k^2} = \frac{\pi^2}{6}',
}


def main():
    names = sys.argv[1].split(','); reg = R.all_toks(); out = {}
    texts = [f'{H}/{d}.jsonl' for d in ('ar_web', 'ar_books', 'zh_web', 'v12_wiki_zh', 'v12_code_py', 'code_cpp', 'math_arxiv', 'chat_tulu', 'chat_aya', 'num_gsm8k')]
    for n in names:
        tok = reg[n](); d = f'{R.ROOT}/hfdirs/{n}'; os.makedirs(d, exist_ok=True)
        shutil.copy(tok.path, f'{d}/tokenizer.json')
        for f in ('tokenizer_config.json', 'config.json', 'generation_config.json'): shutil.copy(f'{TPL}/{f}', f'{d}/{f}')
        cfg = json.load(open(f'{d}/config.json')); cfg['vocab_size'] = (tok.vocab + 127) // 128 * 128; json.dump(cfg, open(f'{d}/config.json', 'w'), indent=1)
        env = dict(os.environ, EPODE_TOKENIZER=tok.path)
        p = subprocess.run([sys.executable, f'{R.ROOT}/scripts/check_tokenizer_hf_next.py', '--train-tok', tok.path, '--hf-dir', d, '--limit', '4000', '--texts', *texts],
                           capture_output=True, text=True, env=env)
        r = dict(check_stdout=p.stdout[-4000:], check_rc=p.returncode, check_stderr=p.stderr[-1500:])
        pr = {}
        for k, s in PROBES.items():
            ids = tok.encode(s); dec = tok.decode(ids)
            pr[k] = dict(n_tokens=len(ids), control_ids=[i for i in ids if i < 32], roundtrip=dec == s, roundtrip_nfc=dec == unicodedata.normalize('NFC', s),
                         pieces=[tok.decode([i]) for i in ids][:24])
        r['probes'] = pr; out[n] = r
        print('ROBUST', n, 'rc', p.returncode, p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr[-300:], flush=True)
    tag = sys.argv[2] if len(sys.argv) > 2 else 'robustness'
    json.dump(out, open(f'{R.ROOT}/results/{tag}.json', 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
