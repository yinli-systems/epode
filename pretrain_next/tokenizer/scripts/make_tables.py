"""Turn results/*.json into the markdown tables of README_zh.md (run anywhere: python3 make_tables.py <results_dir>)."""
import glob, json, os, sys

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
bench = {}
for f in sorted(glob.glob(f'{R}/bench_*.json')):
    bench.update(json.load(open(f)))
lm = {}
for f in sorted(glob.glob(f'{R}/lm_proxy_*_s0.json')):
    x = json.load(open(f)); lm[x['name']] = x
G = ['en', 'zh', 'ar', 'code', 'math', 'chat', 'num']


def t1(names):
    print('| tokenizer | vocab | ' + ' | '.join(G) + ' | mix | GFLOP/byte | zh 1-token chars | ar 1-token words | partial-char zh/ar | used vocab |')
    print('|' + '---|' * (len(G) + 8))
    for n in names:
        if n not in bench: continue
        b = bench[n]; pd = b['per_domain']
        pz = max(pd[d]['partial_char_share'] for d in ('zh_web', 'zh_wiki', 'v12_wiki_zh'))
        pa = max(pd[d]['partial_char_share'] for d in ('ar_web', 'ar_wiki', 'ar_books', 'ar_news'))
        print(f"| {n} | {b['vocab']:,} | " + ' | '.join(f"{b['group_bytes_per_tok'][g]:.2f}" for g in G) +
              f" | **{b['mix_bytes_per_tok']:.3f}** | {b['train_GFLOP_per_byte']:.3f} | {b['zh_top3000_single_token']:.0%} | {b['ar_top2000_word_single_token']:.0%} | {pz:.1%} / {pa:.1%} | {b['vocab_used_share']:.0%} |")


def t2(names):
    if not lm: return
    groups = {'en': ['en_web', 'en_wiki', 'v12_wiki_en', 'v12_edu_en'], 'zh': ['zh_web', 'zh_wiki', 'v12_wiki_zh'], 'ar': ['ar_web', 'ar_wiki', 'ar_books', 'ar_news'],
              'code': None, 'math': ['math_arxiv', 'math_owm', 'math_fine', 'v12_math', 'v12_math_web'], 'chat': ['chat_tulu', 'chat_aya'], 'num': ['num_gsm8k', 'num_web']}
    mix = {'en': .45, 'zh': .10, 'ar': .08, 'code': .15, 'math': .17, 'chat': .03, 'num': .02}
    print('\n| tokenizer (LM proxy) | vocab | ' + ' | '.join(G) + ' | mix bpb | train tokens | final loss |')
    print('|' + '---|' * (len(G) + 5))
    for n in names:
        if n not in lm: continue
        x = lm[n]; b = x['bpb']; row = {}
        for g, ds in groups.items():
            ds = ds or [d for d in b if d.startswith('code_') or d.startswith('v12_code')]
            row[g] = sum(b[d] for d in ds) / len(ds)
        m = sum(mix[g] * row[g] for g in G)
        print(f"| {n} | {x['V']:,} | " + ' | '.join(f"{row[g]:.4f}" for g in G) + f" | **{m:.4f}** | {x['train_tokens']/1e6:.0f}M | {x['final_loss']} |")


order = ['tok17_65k', 'bpe49152', 'ours_r3_64k', 'ours_r3_96k', 'ours_r1_96k', 'ours_r3d3_96k', 'ours_r3_128k', 'tok17ar_72k_r1', 'tok17ar_80k_r1', 'tok17ar_96k_r1',
         'tok17ar_96k_r3', 'tok17x_96k_r1', 'tok17x_96k_r3', 'tok17x_128k_r1', 'tok17x_128k_r3', 'qwen3', 'qwen3.8_teacher', 'deepseek_v3', 'o200k', 'cl100k',
         'mistral_tekken', 'falcon_h1', 'bloom', 'xlmr_unigram', 'allam_sp']
order += [n for n in bench if n not in order]
t1(order); t2(order + [n for n in lm if n not in order])
