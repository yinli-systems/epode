#!/usr/bin/env python3
"""Builds inventory.csv + inventory_tables.json from the raw read-only scans in ../raw and the mix/report files in ../src.
Everything here is local (Mac) computation on files that earlier read-only ssh scans saved; nothing touches a pod.
Run:  python3 build_inventory.py
"""
import csv, json, os, re, collections, glob

HERE = os.path.dirname(os.path.abspath(__file__))
INV = os.path.normpath(HERE + '/..')
RAW, SRC = INV + '/raw/', INV + '/src/'
REC = '/path/to/Epode-Saga7B/'
V12 = REC + 'v12/reports/'

# ----------------------------------------------------------------------------------------------------------- mixes
def env_mix(path, var='KF_MIX'):
    t = open(path).read()
    return {k: float(v) for k, v in re.findall(r'([A-Za-z0-9_]+)=([0-9.]+)', re.search(var + r'="([^"]+)"', t).group(1))}

W12 = env_mix(SRC + 'mix7b65_v12.env')
W41 = env_mix(SRC + 'mix_mid41.env')
R11 = {d['domain']: d for d in json.load(open(SRC + 'mix_v11_report.json'))['domains']}
R41 = {d['domain']: d for d in json.load(open(SRC + 'mix_mid41_report.json'))['domains']}
INV26 = json.load(open(V12 + 'data26_record/inventory.json'))
MID39 = {s['name']: s for s in json.load(open(V12 + 'mid39_manifest.json'))['sets']}
RECIPE = json.load(open(REC + 'pretrain_next/recipe/recipe_flagship15b6.json'))
RW = {}                                    # recipe weights: domain -> {phase: group share * weight / sum}
for ph in ('s2_mid', 's3_anneal'):
    for g, (share, ws) in RECIPE['phases'][ph]['groups'].items():
        tot = sum(ws.values())
        for d, w in ws.items():
            RW.setdefault(d, {})[ph] = round(share * w / tot, 6)

# ----------------------------------------------------------------------------------- unique tokens per domain (65K)
def tokens65(d):
    """(tokens, method). One pod's (pod M) view = what the single-worker 7B continuation could read."""
    if d in R11 and R11[d].get('avail'):
        return R11[d]['avail'], 'mix_v11_report.json avail (bytes/2 of pod M reels, measured by mix_v11.py before deletion)'
    if d in R41:
        return R41[d]['tokens_m'] * 1e6, 'mix_mid41_report.json tokens_m (pod M, measured before deletion)'
    if d in MID39:
        t = sum(s['tokens'] for s in MID39[d]['shards'].values())
        return t, 'mid39_manifest.json: sum of w0+w1 shard tokens'
    return None, ''

# ------------------------------------------------------------------------------------------ descriptive metadata
def meta(d):
    """group, language, source dataset (from the builder scripts / reports)."""
    D = {
        'dclm16f_v7': ('web', 'en', 'DCLM-baseline-1.0, top half by DCLM fastText + junk-model filter (build_web16.py, suffix f), 13-gram decon'),
        'dclm13_v7': ('web', 'en', 'DCLM-Edu (smollm-corpus dclm-edu, fastText >= 2.75) (build_text13.py)'),
        'nemohq40': ('web', 'en', 'NVIDIA Nemotron-CC-v2.1 High-Quality organic web (data40, build_nemohq.py; NVIDIA Data Agreement)'),
        'cc_top_v7': ('web', 'en', 'Dolmino common_crawl-high-quality (build_text14.py)'),
        'life29': ('web', 'en', 'WebOrganizer Corpus-200B shards 0-11, everyday-life formats, DCLM-fastText >= topic p65 (build29)'),
        'cs15_howto': ('web', 'en', 'WikiHow articles (build_cs16/cs15), 13-gram decon'),
        'fwedu13_v7': ('edu', 'en', 'FineWeb-Edu-dedup (smollm-corpus) int_score >= 3.5 on every 5th file (build_text13.py)'),
        'fwedu4_27': ('edu', 'en', 'FineWeb-Edu-dedup int_score >= 4, files not used by fwedu13 (build27.py)'),
        'fwedu4b_28': ('edu', 'en', 'FineWeb-Edu-dedup int_score >= 4, second file set (build27.py edu, per pod)'),
        'wiki13_v7': ('ref', 'en', 'FineWiki enwiki (build_text13.py), _v8 = block-wise rebuild'),
        'wiki13_v8': ('ref', 'en', 'FineWiki enwiki'),
        'pes2o16_v7': ('ref', 'en', 'Dolmino peS2o scholarly papers (build_raw16.py)'),
        'sci_pdf_v7': ('ref', 'en', 'Dolmino olmocr_science_pdfs high-quality (build_text14.py) + finepdfs-edu eng (pdf13)'),
        'se16_v8': ('ref', 'en', 'Dolmino StackExchange Q+accepted/top answer, score >= 2 (build_raw16.py)'),
        'wikilead19': ('ref', 'en', 'English Wikipedia lead sections (build19.py)'),
        'wikisimple19': ('ref', 'en', 'Simple English Wikipedia (build19.py)'),
        'pg19_28': ('book', 'en', 'PG-19 whole books, cleaned (build28_pg19.py)'),
        'cosmo41': ('book', 'en', 'Cosmopedia stanford/khanacademy/openstax units (build41.py)'),
        'textbook19': ('book', 'en', 'textbook-style sets (build19.py; audit 11-11: extraction damage, share cut)'),
        'medtext19': ('book', 'en', 'medical textbook text (build19.py)'),
        'tbr19': ('book', 'en', 'textbook QA rewrites (build19.py; audit: wrong worked answers)'),
        'finemath13_v8': ('math', 'en', 'FineMath-4plus (HuggingFaceTB/finemath) (build_text13.py; _v8 build28)'),
        'infimath13_v7': ('math', 'en', 'InfiWebMath-4plus (build_text13.py)'),
        'nccmath16_v7': ('math', 'en', 'Nemotron-CC-Math-v1 4plus (build_raw16.py; v7 keeps first 4 files only)'),
        'crane_math_v7': ('math', 'en', 'Dolmino cranemath (build_text14.py)'),
        'swallow_math_qa_v8': ('math', 'en', 'SwallowMath (tokyotech-llm) QA-style rewrites'),
        'msol16_r1_v8': ('math', 'en', 'Nemotron post-training math, R1-0528 verified reasoning, boxed answer == reference (build_raw16.py)'),
        'tgsm41': ('math', 'en', 'Dolmino tinyGSM-MIND (build41.py)'), 'tulum41': ('math', 'en', 'Dolmino tulu_math (build41.py)'),
        'metam41': ('math', 'en', 'Dolmino metamath-owmfilter (build41.py)'), 'mc2m41': ('math', 'en', 'Dolmino mathcoder2-synthmath (build41.py)'),
        'gsmmeta19': ('math', 'en', 'GSM8K-style meta data (data19)'), 'mathshort19_plain': ('math', 'en', 'short math solutions (data19)'),
        'mathshort19_minerva': ('math', 'en', 'short math solutions, Minerva layout (data19)'),
        'omr_m39j': ('math', 'en', 'OpenMathReasoning judged subset (mid39)'), 'omr_m39j2': ('math', 'en', 'OpenMathReasoning judged subset 2 (mid39)'),
        'math_m39c': ('math', 'en', 'MATH-style verified (mid39)'), 'gsm8k_m39': ('math', 'en', 'GSM8K train rendered in lm-eval layout (mid39)'),
        'arith19': ('math', 'en', 'synthetic arithmetic (data19)'), 'aqua30_f36': ('math', 'en', 'AQuA-RAT verified rationales (reason30/fix36)'),
        'code_v7': ('code', 'code', 'python_l2 + code pool (build_reels_v12 SOURCES code), block rebuild'),
        'crane_code': ('code', 'code', 'Dolmino cranecode (build_text14.py)'),
        'swallow_code_v8': ('code', 'code', 'SwallowCode (tokyotech-llm) (reels/swallow_code)'),
        'stack_edu_top_v8': ('code', 'code', 'Dolmino stack_edu fim vigintile 19 (build_text14.py), FIM order'),
        'code_he': ('code', 'code', 'HumanEval-style function sets (data19/data15)'),
        'swe16_traj': ('code', 'code', 'SWE-smith / nebius SWE-agent trajectories (build_traj16.py)'),
        'swe16_agentless': ('code', 'code', 'Agentless SWE steps (build_swe16.py)'),
        'code_mbpp_orig_m39': ('code', 'code', 'MBPP original layout (mid39)'),
        'spec_unconditionalalgorithmic_m39c': ('code', 'code', 'synthetic algorithm problems + programs (mid39)'),
        'flan_v7': ('qa', 'en', 'Dolmino FLAN (flan_tulu) (build_text14.py)'),
        'wiki_rcqa_v7': ('qa', 'en', 'Dolmino wiki_to_rcqa reading comprehension (build_text14.py)'),
        'synth_qa_v7': ('qa', 'en', 'Dolmino nemotron-synth-qa (build_text14.py)'),
        'gen_reason_v8': ('qa', 'en', 'Dolmino general_reasoning_mix traces (build_text14.py)'),
        'rc_orca27': ('qa', 'en', 'SlimOrca passage items (build27.py)'), 'rc_narr27': ('qa', 'en', 'NarrativeQA train (build27.py)'),
        'rc_dream27': ('qa', 'en', 'DREAM dialogues (build27.py)'), 'rc_c327': ('qa', 'zh', 'C3 Chinese reading comprehension (build27.py)'),
        'tulu_sft_v7': ('chat', 'en', 'Dolmino tulu-3-sft as plain text, canned refusals removed (build_text14.py)'),
        'talk20': ('chat', 'en', 'NPR interview transcripts (MediaSum NPR) (build20_talk.py)'),
        'dialog20': ('chat', 'en', 'public dialogue corpora (build20)'),
        'zh_edu': ('zh', 'zh', 'opencsg Fineweb-Edu-Chinese-V2.1 score 3-5 bands (build_text14.py)'),
        'edu_zh': ('zh', 'zh', 'opencsg Fineweb-Edu-Chinese-V2.1 4_5 band (build_reels_v12.py)'),
        'zhwiki20': ('zh', 'zh', 'Chinese Wikipedia 2023-11, simplified (build20.py)'),
        'zhexam20': ('zh', 'zh', 'COIG exam questions in C-Eval/CMMLU layout (build20_zw.py)'),
        'zhclue20': ('zh', 'zh', 'CHID passages + CLUEWSC (build20)'),
        'mcq_zh_m39': ('fmt', 'zh', 'DeepSeek-generated CMMLU/C-Eval style MCQ (mid39)'),
        'long30': ('long', 'en', 'verified long rationales (reason30)'),
    }
    if d in D: return D[d]
    if d.startswith('tpl_') or d.endswith('_m39b') or d.endswith('_m39c'):
        return ('fmt', 'en', 'benchmark train-split in lm-eval layout, DeepSeek-blind-answer filtered (mid39 tpl39.py/b3_m39.py)')
    if d.startswith(('b17', 'b18')):
        return ('fmt', 'en', 'benchmark-format data rewritten from public train splits (build_bench17/17b/17c/18.py), decontaminated per item')
    if d in ('mcq_en_m39', 'mcq_pro_m39', 'dqa_nvagr_m39'):
        return ('fmt', 'en', 'mid39 gen39.py (DeepSeek MCQ) / Nemotron-CC-v2.1 DQA')
    if d in ('fc_mmlu_bal', 'sci_mmlu_bal'):
        return ('fmt', 'en', 'Dolmino reddit_to_flashcards / sci flashcards re-balanced MCQ (build_text14.py)')
    if d.endswith('_f36') or d.endswith('30') or d.endswith('29'):
        return ('fmt', 'en', 'verified-weakness sets (reason30 / fmt29 / fix36): law, rationales, etc.')
    if d.endswith('23') or d.endswith('22') or d.endswith('20') or d.endswith('19') or d.endswith('_v8') or d.endswith('_v7'):
        return ('fmt', 'en', 'small format / reasoning set built by data19/build2x scripts')
    if '_flagship' in d:
        return ('chat', 'en/zh', 'NEW domain in flagship recipe (not built yet)')
    return ('other', '?', '')

# ---------------------------------------------------------------- surviving physical copies (49K / 65K / raw text)
def load_podb():
    out = {}
    for r in csv.DictReader(open(INV + '/podB_manifest_domains.csv')):
        out[(r['backup_dir'], r['top'], r['domain'])] = (int(r['u16_files']), int(r['u16_bytes']))
    return out
PODB = load_podb()
PB = '/workspace/keyframe_v12_20261106/backup_podB/'

def podb(dd, top, dom):
    f, b = PODB[(dd, top, dom)]
    return dict(kind='tar49', loc=f'{PB}{dd}/chunk_*.tar  (member {top}/{dom}/)', files=f, bytes=b, tokens=b / 2, tokvar='bpe49152 (decode->re-encode possible)',
                note='inside tar backup of pod B /opt/%s (manifest.json lists members; tar not read)' % dd)

# old_ckpt snapshot of pod M /opt/keyframe-v12-20261106/reels (49K reels), sizes from the big-file listing
def load_ws():
    L = []
    for l in open(RAW + 'workspace_bigdata_files.tsv'):
        s, dte, p = l.rstrip('\n').split('\t'); L.append((int(s), p))
    return L
WS = load_ws()
def ws_sum(prefix, ext=None):
    n = b = 0
    for s, p in WS:
        if p.startswith(prefix) and (ext is None or p.endswith(ext)): n += 1; b += s
    return n, b
OC = '/workspace/saga_loop/old_ckpt/opt/keyframe-v12-20261106/reels/'
def oc(name):
    n, b = ws_sum(OC + name + '/', '.u16')
    return dict(kind='old_ckpt49', loc=OC + name, files=n, bytes=b, tokens=b / 2, tokvar='bpe49152 (reels/ dir is the input of rebuild17.py)', note='snapshot of pod M /opt taken 11-26 (saga_loop/old_ckpt)')

TREE = {}                       # dir -> (bytes, nfiles) from raw/tree_*.txt (all file sizes, incl. tiny MD5SUMS files)
for tf in glob.glob(RAW + 'tree_kf*.txt'):
    for l in open(tf):
        f = l.rstrip('\n').split('\t')
        if len(f) == 4 and f[0].isdigit(): TREE[f[3]] = (int(f[0]), int(f[1]))

def real65(path_prefix_list, label, note=''):
    n = b = 0
    for pre in path_prefix_list:
        t = TREE.get(pre.rstrip('/'))
        if t: nn, bb = t[1], t[0]
        else: nn, bb = ws_sum(pre, '.u16')
        n += nn; b += bb
    return dict(kind='real65', loc=label, files=n, bytes=b, tokens=b / 2, tokvar='bpe65536 (tok17) - usable as is', note=note)

K = '/workspace/'
SURV = {
    'dclm16f_v7': [podb('data16', 'reels', 'dclm16f'), podb('data16', 'reels', 'dclm16')],
    'dclm13_v7': [podb('data13', 'reels', 'dclm13')],
    'wiki13_v7': [podb('data13', 'reels', 'wiki13')], 'wiki13_v8': [podb('data13', 'reels', 'wiki13')],
    'fwedu13_v7': [podb('data13', 'reels', 'fwedu13')],
    'fwedu4b_28': [real65([K + 'kf_eval28/fwedu4b_w0/'], '/workspace/kf_eval28/fwedu4b_w0/*.u16', '20 files = the whole pod-M set (1.94B tokens)')],
    'crane_math_v7': [podb('data14', 'reels', 'crane_math')], 'crane_code': [podb('data14', 'reels', 'crane_code')],
    'pes2o16_v7': [podb('data16', 'reels', 'pes2o16')],
    'code_v7': [oc('code')], 'code_doc': [oc('code_doc')],
    'swallow_code_v8': [oc('swallow_code')],
    'swallow_math_qa_v8': [oc('swallow_math_qa'), oc('swallow_math_text')],
    'stack_edu_top_v8': [podb('data14', 'reels', 'stack_edu_top')],
    'finemath13_v8': [podb('data13', 'reels', 'finemath13')], 'infimath13_v7': [podb('data13', 'reels', 'infimath13')],
    'sci_pdf_v7': [podb('data14', 'reels', 'sci_pdf'), podb('data13', 'reels', 'pdf13'), oc('finepdfs_edu')],
    'wiki_rcqa_v7': [podb('data14', 'reels', 'wiki_rcqa')],
    'zh_edu': [podb('data14', 'reels', 'zh_edu')],
    'edu_zh': [oc('edu_zh')],
    'se16_v8': [podb('data16', 'reels', 'se16')], 'msol16_r1_v8': [podb('data16', 'reels', 'msol16_r1')],
    'nccmath16_v7': [podb('data16', 'reels', 'nccmath16')],
    'synth_qa_v7': [podb('data14', 'reels', 'synth_qa')], 'gen_reason_v8': [podb('data14', 'reels', 'gen_reason')],
    'tulu_sft_v7': [podb('data14', 'reels', 'tulu_sft')], 'flan_v7': [podb('data14', 'reels', 'flan')],
    'cc_top_v7': [podb('data14', 'reels', 'cc_top')],
    'swe16_traj': [podb('data16', 'reels', 'swe16_traj')], 'swe16_agentless': [podb('data16', 'reels', 'swe16_agentless')],
    'cs15_howto': [podb('data14', 'reels15', 'cs15_howto')],
    'fc_mmlu_bal': [podb('data14', 'reels', 'fc_mmlu')], 'sci_mmlu_bal': [podb('data14', 'reels', 'sci_mmlu')],
    'life29': [real65([K + 'kf_data30/w0/life29/', K + 'kf_data30/w1/life29/'], '/workspace/kf_data30/w{0,1}/life29/', 'both worker halves (pod M used only w1)')],
    'law29_f36': [real65([K + 'kf_data36/w0/law29_f36/', K + 'kf_data36/w1/law29_f36/'], '/workspace/kf_data36/w{0,1}/law29_f36 (= mid39 copy)')],
    'rev30_f36': [real65([K + 'kf_data36/w0/rev30_f36/', K + 'kf_data36/w1/rev30_f36/'], '/workspace/kf_data36/w{0,1}/rev30_f36')],
    'pg19_28': [real65([K + 'kf_data28/pg19_w0_1114/'], '/workspace/kf_data28/pg19_w0_1114', 'worker-0 half only')],
    'rc_orca27': [real65([K + 'kf_data27/w0/rc_orca27/'], '/workspace/kf_data27/w0/rc_orca27')],
    'rc_c327': [real65([K + 'kf_data27/w0/rc_c327/'], '/workspace/kf_data27/w0/rc_c327')],
    'rc_dream27': [real65([K + 'kf_data27/w0/rc_dream27/'], '/workspace/kf_data27/w0/rc_dream27')],
    'rc_narr27': [real65([K + 'kf_data27/w0/rc_narr27/'], '/workspace/kf_data27/w0/rc_narr27')],
    'med30': [real65([K + 'kf_data30/w0/med30/', K + 'kf_data30/w1/med30/'], '/workspace/kf_data30/w{0,1}/med30')],
    'long30': [real65([K + 'kf_data30/w0/long30/', K + 'kf_data30/w1/long30/'], '/workspace/kf_data30/w{0,1}/long30')],
    'moral30': [real65([K + 'kf_data30/w0/moral30/', K + 'kf_data30/w1/moral30/'], '/workspace/kf_data30/w{0,1}/moral30')],
    'yn30': [real65([K + 'kf_data30/w0/yn30/', K + 'kf_data30/w1/yn30/'], '/workspace/kf_data30/w{0,1}/yn30')],
    'var30': [real65([K + 'kf_data30/w0/var30/', K + 'kf_data30/w1/var30/'], '/workspace/kf_data30/w{0,1}/var30')],
    'aqua30_f36': [real65([K + 'kf_data36/w0/aqua30_f36/', K + 'kf_data36/w1/aqua30_f36/'], '/workspace/kf_data36/w{0,1}/aqua30_f36')],
    'dis36_f36': [real65([K + 'kf_data36/w0/dis36_f36/', K + 'kf_data36/w1/dis36_f36/'], '/workspace/kf_data36/w{0,1}/dis36_f36')],
}
for d, s in MID39.items():                      # every mid39 set that exists as real 65K shards
    if d in SURV or s['status'] != 'ACCEPTED': continue
    SURV[d] = [real65([K + 'kf_data39/mid39/w0/%s/' % d, K + 'kf_data39/mid39/w1/%s/' % d], '/workspace/kf_data39/mid39/w{0,1}/%s' % d, 'md5-verified copy; both worker halves')]
SURV['dqa_nvagr_m39'][0]['note'] = 'both halves on /workspace (mid39)'

RAWTEXT = {          # raw text (tokenizer-independent) that can regenerate the domain (not counted as tokens)
    'fwedu4_27': '/workspace/saga_foundation_100b_20261126/raw/HuggingFaceFW__fineweb-edu (267 GB parquet, 145 files, other shards) ; /workspace/saga_data_v2 none',
    'fwedu13_v7': '/workspace/saga_foundation_100b_20261126/raw/HuggingFaceFW__fineweb-edu',
    'finemath13_v8': '/workspace/saga_foundation_100b_20261126/raw/HuggingFaceTB__finemath (37.6 GB)',
    'infimath13_v7': '/workspace/saga_foundation_100b_20261126/candidates/infiwebmath4 (4.6 GB)',
    'pes2o16_v7': '/workspace/keyframe_v12_20261106/backup_podB/data16 rawlocal/pes2o (42 GB raw, inside tar); /workspace/saga_foundation_100b_20261126/raw/common-pile__peS2o_filtered',
    'se16_v8': '/workspace/keyframe_v12_20261106/backup_podB/data16 rawlocal/se (2.3 GB raw, inside tar)',
    'wiki13_v7': '/workspace/saga_loop/old_ckpt/opt/saga_loop/dl/wiki_en (11.6 GB parquet); /workspace/saga_foundation_100b_20261126/raw/wikimedia__wikipedia',
    'zh_edu': '/workspace/saga_loop/old_ckpt/opt/saga_loop/dl/zh_fineweb_edu (10.7 GB parquet) + kcpt2/zh_edu.jsonl (8.4 GB)',
    'edu_zh': '/workspace/saga_loop/old_ckpt/opt/saga_loop/dl/zh_fineweb_edu (10.7 GB parquet)',
    'cosmo41': '/workspace/kf_data41/raw/cosmopedia (3.7 GB parquet: stanford 13 files, openstax 2, khanacademy 1)',
    'tgsm41': '/workspace/kf_data41/raw/dolmino-mix-1124/data/math/tinyGSM-MIND (3.1 GB .gz)',
    'pg19_28': '/workspace/saga_loop/old_ckpt/opt/saga_loop/dl/pg19 (7.1 GB) + kcpt2/pg19.jsonl',
    'nccmath16_v7': 'inside podB data16 tar (reels only; raw parquet not kept)',
    'nemohq40': 'NONE on disk (raw parquet /opt/data40/nemo_hq deleted); saga_loop kcpt2/nemo_hq_med.jsonl (3.1 GB) is a different, small Nemotron-CC slice; re-download nvidia/Nemotron-CC-v2.1 High-Quality',
    'stack_edu_top_v8': '/workspace/saga_foundation_100b_20261126/raw/common-pile__stackv2_edu_filtered (83 GB) - different corpus (Stack v2 edu), not Dolmino stack_edu',
    'code_v7': '/workspace/saga_loop/old_ckpt/opt/saga_loop/dl/code/kodcode (KodCode, banned in recipe)',
}


# --------------------------------------------------------------------------- pools that are not (directly) mix domains
BPT = {'en': 4.4, 'fineweb_edu': 4.68, 'nemo': 5.1, 'wiki_en': 4.33, 'zh_edu': 4.0, 'wiki_zh': 3.0, 'arb': 2.17, 'rus': 3.39, 'deu': 2.87, 'zh': 3.5}
# bytes of text per bpe65536 token, measured on the first ~12 MB of the jsonl (raw/bytes_per_token_probe.tsv); others are generic guesses (+-30%)
GUESS_GROUP = {'cosmo13': 'book', 'megamath13': 'math', 'faq13': 'web', 'tutorial13': 'web', 'table13': 'web', 'mathsyn13': 'math', 'pdf13': 'ref', 'dclm16': 'web',
               'dmath16': 'math', 'mcq_flashcards': 'fmt', 'stem_crawl': 'web', 'mega_math': 'math', 'omr_reason': 'math', 'tiny_math': 'math', 'math_reason': 'math',
               'fc_mmlu_cf': 'fmt', 'sci_mmlu_cf': 'fmt', 'cs16_web': 'web', 'cs16_webf': 'web', 'sci15_sol': 'qa', 'math15_r1': 'math', 'math15_sol': 'math', 'code15_mbpp': 'code',
               'dclm_base': 'web', 'msol16_sol': 'math', 'swe16': 'code', 'code_doc': 'code', 'edu': 'edu', 'finepdfs_edu': 'ref', 'math': 'math', 'opc_anneal': 'code',
               'q20b_en': 'qa', 'wiki_en': 'ref', 'wiki_zh': 'zh', 'swallow_math_text': 'math'}
def extras(rows, mapped_podb):
    # (a) every remaining pod-B tar member domain with >= 50 MB of u16
    for (dd, top, dom), (nf, nb) in sorted(PODB.items()):
        if nb < 50e6: continue
        r = dict(domain=dom, group=GUESS_GROUP.get(dom, meta(dom)[0]), language='zh' if 'zh' in dom else 'en', source_dataset='(pool in pod-B backup tar; %s/%s)' % (top, dom),
                 pod='workspace(network disk, shared by pods)', location=f'{PB}{dd}/chunk_*.tar  (member {top}/{dom}/)', location_kind='tar49_pool' + ('' if (dd, top, dom) in mapped_podb else '_not_in_stable_mix'),
                 exists='yes', files=nf, bytes=nb, tokens=nb // 2, tokenizer='bpe49152', raw_text_available='tokens decode to text', status='B_pool',
                 note='tokens = bytes/2 (uint16); pre-dedup/pre-decontam; reels_cl* are cleaned variants (probable subsets of reels)')
        rows.append(r)
    # (b) old_ckpt snapshot of /opt/keyframe-v12-20261106/reels
    for n in ('code', 'code_doc', 'edu', 'edu_zh', 'finepdfs_edu', 'math', 'opc_anneal', 'q20b_en', 'swallow_code', 'swallow_math_qa', 'swallow_math_text', 'wiki_en', 'wiki_zh'):
        s = oc(n)
        rows.append(dict(domain='reels/' + n, group=GUESS_GROUP.get(n, 'other'), language='zh' if 'zh' in n else 'en', source_dataset='(old_ckpt snapshot of pod M keyframe reels)', pod='workspace(network disk, shared by pods)',
                         location=s['loc'], location_kind='old_ckpt49_pool', exists='yes', files=s['files'], bytes=s['bytes'], tokens=int(s['tokens']), tokenizer='bpe49152', raw_text_available='tokens decode to text',
                         status='B_pool', note='11-26 snapshot; q20b_en/opc_anneal origin not verified'))
    # (c) raw text pools: (domain, group, lang, location, bytes, files, kind, bpt key or fixed tokens, note)
    G = 1e9
    RT = [
     ('fineweb_edu raw (full CC dumps, partial)', 'edu', 'en', '/workspace/saga_foundation_100b_20261126/raw/HuggingFaceFW__fineweb-edu', 267.45 * G, 145, 'parquet', 9.68e9, 'tokens = content_tokens of 144 admitted shards (FOUNDATION_STATUS.json, live job, not final); raw before the quality gate is ~89M rows'),
     ('finemath-4plus raw', 'math', 'en', '/workspace/saga_foundation_100b_20261126/raw/HuggingFaceTB__finemath', 37.6 * G, 96, 'parquet', 1.18e9, 'admitted tokens of 9 shards so far (live job)'),
     ('stack-v2-edu (common-pile filtered) raw', 'code', 'code', '/workspace/saga_foundation_100b_20261126/raw/common-pile__stackv2_edu_filtered', 83.04 * G, 95, 'parquet', 1.17e9, '16 shards admitted so far (live job)'),
     ('peS2o (common-pile) raw', 'ref', 'en', '/workspace/saga_foundation_100b_20261126/raw/common-pile__peS2o_filtered', 2.0 * G, 3, 'parquet', 1.35e9, '3 shards admitted'),
     ('wikipedia en/zh raw (wikimedia)', 'ref', 'en+zh', '/workspace/saga_foundation_100b_20261126/raw/wikimedia__wikipedia', 2.23 * G, 10, 'parquet', 1.0e9, 'wiki_en 561M + wiki_zh 440M admitted tokens'),
     ('doab/libretexts/pressbooks raw (books)', 'book', 'en', '/workspace/saga_foundation_100b_20261126/raw/common-pile__{doab,libretexts,pressbooks}_filtered', 1.34 * G, 4, 'parquet', 0.81e9, 'doab 619M + libretexts 76M + pressbooks 117M admitted tokens'),
     ('infiwebmath-4plus candidates', 'math', 'en', '/workspace/saga_foundation_100b_20261126/candidates/infiwebmath4', 4.57 * G, 10, 'tokens.u16+jsonl.gz', 1.16e9, 'admitted tokens of 5 shards'),
     ('fineweb-2 arb_Arab (Arabic) raw parquet, 1 file', 'web', 'ar', '/workspace/saga_loop/old_ckpt/opt/saga_loop/dl/fw2_arb_Arab/data/arb_Arab/train/000_00000.parquet', 4.84 * G, 1, 'parquet', None, 'first shard only; tokens unknown (parquet compressed); the kcpt2 jsonl below is a 632 MB cut'),
     ('fineweb-2 arb_Arab kcpt2 jsonl (Arabic)', 'web', 'ar', '/workspace/saga_loop/old_ckpt/opt/saga_loop/data/kcpt2/fw2_arb_Arab.jsonl', 631859510, 1, 'jsonl', 631859510 / BPT['arb'], 'ONLY Arabic text found anywhere; tokenizer bpe65536 needs 2.17 B/token on it (poor efficiency)'),
     ('fineweb-2 other languages kcpt2 jsonl (deu fra hin ind ita jpn kor por rus spa tha tur vie)', 'web', 'multi', '/workspace/saga_loop/old_ckpt/opt/saga_loop/data/kcpt2/fw2_*.jsonl', 7.84 * G, 13, 'jsonl', 7.84e9 / 3.3, 'bytes/3.3 guess (rus 3.39, deu 2.87 measured)'),
     ('kcpt2 zh_edu.jsonl (opencsg Fineweb-Edu-Chinese)', 'zh', 'zh', '/workspace/saga_loop/old_ckpt/opt/saga_loop/data/kcpt2/zh_edu.jsonl', 8413463346, 1, 'jsonl', 8413463346 / BPT['zh_edu'], 'text; bytes/4.0 measured'),
     ('kcpt2 wiki_zh.jsonl', 'zh', 'zh', '/workspace/saga_loop/old_ckpt/opt/saga_loop/data/kcpt2/wiki_zh.jsonl', 2378951318, 1, 'jsonl', 2378951318 / BPT['wiki_zh'], 'bytes/3.0 measured'),
     ('kcpt2 wiki_en.jsonl', 'ref', 'en', '/workspace/saga_loop/old_ckpt/opt/saga_loop/data/kcpt2/wiki_en.jsonl', 9172482248, 1, 'jsonl', 9172482248 / BPT['wiki_en'], 'bytes/4.33 measured'),
     ('kcpt2 nemo_hq_med.jsonl', 'web', 'en', '/workspace/saga_loop/old_ckpt/opt/saga_loop/data/kcpt2/nemo_hq_med.jsonl', 3053200712, 1, 'jsonl', 3053200712 / BPT['nemo'], 'bytes/5.1 measured'),
     ('kcpt2 fineweb_edu.jsonl', 'edu', 'en', '/workspace/saga_loop/old_ckpt/opt/saga_loop/data/kcpt2/fineweb_edu.jsonl', 2532856135, 1, 'jsonl', 2532856135 / BPT['fineweb_edu'], 'bytes/4.68 measured'),
     ('kcpt2 pg19.jsonl (books)', 'book', 'en', '/workspace/saga_loop/old_ckpt/opt/saga_loop/data/kcpt2/pg19.jsonl', 1536342288, 1, 'jsonl', 1536342288 / BPT['en'], 'bytes/4.4 guess'),
     ('saga_loop cpt2 (long_web, short_web, books jsonl)', 'web', 'en', '/workspace/saga_loop/old_ckpt/opt/saga_loop/data/cpt2/', 5.81 * G + 18.39 * G, 44, 'jsonl', (5.81 + 18.39) * G / BPT['en'], 'Saga CPT texts (long_web = long-doc candidates); bytes/4.4 guess'),
     ('pg19 raw (books, whole)', 'book', 'en', '/workspace/saga_loop/old_ckpt/opt/saga_loop/dl/pg19/data', 7.05 * G, 24, 'parquet', None, 'PG-19 full (~11B words? not measured)'),
     ('wikipedia en 20231101 raw parquet', 'ref', 'en', '/workspace/saga_loop/old_ckpt/opt/saga_loop/dl/wiki_en/20231101.en', 11.63 * G, 41, 'parquet', None, 'full en wikipedia dump snapshot'),
     ('wikipedia zh 20231101 raw parquet', 'zh', 'zh', '/workspace/saga_loop/old_ckpt/opt/saga_loop/dl/wiki_zh/20231101.zh', 1.72 * G, 6, 'parquet', None, ''),
     ('opencsg Fineweb-Edu-Chinese raw parquet (zh_fineweb_edu)', 'zh', 'zh', '/workspace/saga_loop/old_ckpt/opt/saga_loop/dl/zh_fineweb_edu/data', 10.68 * G, 11, 'parquet', None, 'only 11 files of the dataset'),
     ('cosmopedia (HuggingFaceTB) raw parquet in k3', 'book', 'en', '/workspace/saga_loop/old_ckpt/opt/saga_loop/dl/k3/HuggingFaceTB__cosmopedia', 5.38 * G, 22, 'parquet', None, 'partial (stanford/web_samples?)'),
     ('cosmopedia raw (kf_data41)', 'book', 'en', '/workspace/kf_data41/raw/cosmopedia/data', 3.70 * G, 16, 'parquet', None, 'stanford 13 files + openstax 2 + khanacademy 1; source of cosmo41'),
     ('dolmino tinyGSM-MIND raw (kf_data41)', 'math', 'en', '/workspace/kf_data41/raw/dolmino-mix-1124/data/math/tinyGSM-MIND', 3.09 * G, 989, 'jsonl.gz', None, 'source of tgsm41 (4.25B tokens built)'),
     ('dolmino-mix-1124 partial in saga k3', 'qa', 'en', '/workspace/saga_loop/old_ckpt/opt/saga_loop/dl/k3/allenai__dolmino-mix-1124', 2.98 * G, 20, 'zst/jsonl', None, ''),
     ('COIG-CQIA + Zhihu-KOL (Chinese instruction/QA)', 'zh', 'zh', '/workspace/saga_loop/old_ckpt/opt/saga_loop/dl/k3/{m-a-p__COIG-CQIA,wangrui6__Zhihu-KOL}', 1.72 * G, 7, 'jsonl/parquet', None, 'instruction-like Chinese'),
     ('LongMagpie / LongAlign / LongWriter (long-doc SFT-type)', 'long', 'en/zh', '/workspace/saga_loop/old_ckpt/opt/saga_loop/dl/long/', 13.53 * G, 3, 'jsonl/parquet', None, 'long-context instruction data, not plain pretraining text'),
     ('saga_loop kshards3 jsonl (nemo_fact/gen/mc, fp_*, zh_cosmo)', 'web', 'en/zh', '/workspace/saga_loop/backup_1126/kshards3', 26.0 * G, 92, 'jsonl', 26.0e9 / BPT['en'], 'Nemotron-CC/FinePDF synthetic-style text; bytes/4.4 guess'),
     ('saga_loop reels_s5 + reels_s5c (65K u16 of kshards3)', 'web', 'en/zh', '/workspace/saga_loop/backup_1126/reels_s5 and reels_s5c', 10.5 * G, 184, 'u16', 5.2e9, 'ONLY PHYSICAL 65K reels of this size on disk; s5 and s5c are near copies (10.5 GB each) -> count once; tokens = bytes/2 of s5'),
     ('saga_data_v2 raw (dolmino_pes2o, doab, pressbooks, libretexts)', 'book', 'en', '/workspace/saga_data_v2_20261125/raw/', 7.9 * G, 8, 'jsonl/parquet', None, '+727M CPT tokens prepared (cpt_v1 reels deleted with the A-group)'),
     ('Epode pod /opt/data17/sub65 (proxy subsets, bpe65536)', 'mix', 'en', '/opt/data17/sub65 (Epode pod local disk)', 2.28 * G, 34, 'u16', 1.14e9, '34 domains x ~35-280 MB, hash-split proxy subsets'),
     ('/workspace/keyframe_v12_20261106/data17/sub65 + sub49', 'mix', 'en', '/workspace/keyframe_v12_20261106/data17/{sub65,sub49}', 4.7 * G, 51, 'u16', 2.35e9, 'same proxy subsets (65K and 49K)'),
     ('/workspace/keyframe_v12_20261106/reels14mid (extracted 49K mid reels)', 'qa', 'en', '/workspace/keyframe_v12_20261106/reels14mid/', 40.4 * G, 2942, 'u16', 20.2e9, 'fc_mmlu 8.4 GB, fc_mmlu_cf 4.3, flan 5.0, gen_reason 5.5, synth_qa 9.2, tulu 1.1, wiki_rcqa 3.0, tiny_math 1.1, ...; duplicates of data14 backup members'),
    ]
    for (name, grp, lang, loc, nb, nf, kind, tok, note) in RT:
        rows.append(dict(domain=name, group=grp, language=lang, source_dataset='(raw/other pool)', pod='workspace/other', location=loc, location_kind='raw_' + kind, exists='yes', files=nf,
                         bytes=int(nb), tokens=int(tok) if tok else '', tokenizer='n/a (text)' if kind not in ('u16',) else 'bpe65536', raw_text_available='yes' if kind != 'u16' else '(tokens)',
                         status='RAW_POOL', note=note + ('' if tok else '; tokens not estimated')))

def main():
    groups = collections.defaultdict(lambda: collections.defaultdict(float))
    rows = []
    # reel directory scans per pod
    SCAN = {}
    for pod in ('newpod', 'podm', 'epode'):
        for l in open(RAW + f'reels_scan_{pod}.tsv'):
            f = l.rstrip('\n').split('\t')
            SCAN[(pod, f[1], f[2])] = f
    KR = '/opt/keyframe-v12-20261106/'
    def scan_status(pod, rdir, d):
        f = SCAN.get((pod, KR + rdir, d))
        if f is None:
            f2 = SCAN.get((pod, KR + rdir, '-'))
            return ('MISSING_DIR' if f2 else 'not_in_dir', '', 0, 0, 0)
        kind = f[3]
        tgt = f[4].split('|')[0]
        fb = ''
        if '|firstbroken:' in f[4]: fb = f[4].split('|firstbroken:')[1]
        return (kind, tgt if kind.startswith('symlink') else fb, int(f[6]), int(f[7]), int(f[9]))

    domains = sorted(set(W12) | set(W41) | set(RW) | set(R41))
    summary = []
    for d in domains:
        g, lang, src = meta(d)
        tok, method = tokens65(d)
        w12, w41 = W12.get(d, 0), W41.get(d, 0)
        passes400 = (w12 * 400e9 / tok) if (w12 and tok) else None
        old_passes = R11[d]['total_passes'] if d in R11 else None
        mid_passes = R41[d]['passes'] if d in R41 else None
        surv = SURV.get(d, [])
        best65 = [s for s in surv if s['kind'] == 'real65']
        sv_tok = sum(s['tokens'] for s in best65)
        sv49 = [s for s in surv if s['kind'] in ('tar49', 'old_ckpt49')]
        raw = RAWTEXT.get(d, '')
        if d.endswith('_flagship'): status = 'N_new_domain_not_built_yet'
        elif best65 and tok and sv_tok >= 0.9 * tok: status = 'A_65K_tokens_survive'
        elif best65: status = 'A-_65K_partial_survives'
        elif sv49: status = 'B_only_49K_reels_survive_(decode->text->retokenise)'
        elif raw and not raw.startswith('NONE'): status = 'C_raw_text_only'
        else: status = 'D_no_copy_found(rebuild_from_public_source)'
        summary.append(dict(domain=d, group=g, lang=lang, source=src, tokens65=tok, token_method=method, w12=w12, w41=w41, passes400=passes400,
                            old_passes=old_passes, mid41_passes=mid_passes, recipe=RW.get(d, {}), status=status,
                            surv65_tokens=sv_tok if best65 else 0, surv49_tokens=(sv49[0]['tokens'] if sv49 else 0), rawtext=raw))
        base = dict(domain=d, group=g, language=lang, source_dataset=src, tokens_unique_65k_podM=int(tok) if tok else '', token_method=method,
                    weight_stable_v12=w12 or '', weight_mid41=w41 or '', recipe_s2=RW.get(d, {}).get('s2_mid', ''), recipe_s3=RW.get(d, {}).get('s3_anneal', ''),
                    passes_400B_stable=round(passes400, 2) if passes400 else '', passes_old7b_v11_report=old_passes if old_passes is not None else '',
                    passes_mid41=mid_passes if mid_passes is not None else '', status=status)
        # (1) the reels dirs where the domain is referenced, per pod
        refs = []
        if w12: refs.append('runs7b/stable3cfg/reels_v12')
        if w41: refs.append('runs7b/mid41cfg/reels_mid41')
        for rdir in refs:
            for pod in ('newpod', 'podm', 'epode'):
                kind, tgt, nf, nbroken, tk = scan_status(pod, rdir, d)
                ok = 'yes' if (kind in ('realdir', 'symlink->dir') and nf > 0) else 'no'
                rows.append(dict(base, pod=pod, location=KR + rdir + '/' + d, location_kind=kind, symlink_target_or_first_broken=tgt, exists=ok,
                                 files=nf, broken_links_inside=nbroken, bytes=tk * 2, tokens=tk, tokenizer='bpe65536', raw_text_available='', note=''))
        # (2) surviving copies
        for s in surv:
            rows.append(dict(base, pod='workspace(network disk, shared by pods)', location=s['loc'], location_kind=s['kind'], symlink_target_or_first_broken='',
                             exists='yes', files=s['files'], broken_links_inside=0, bytes=int(s['bytes']), tokens=int(s['tokens']), tokenizer=s['tokvar'],
                             raw_text_available='tokens decode to text' if s['kind'] in ('tar49', 'old_ckpt49') else '', note=s['note']))
        if raw:
            rows.append(dict(base, pod='workspace/other', location=raw, location_kind='rawtext', symlink_target_or_first_broken='', exists='yes' if not raw.startswith('NONE') else 'no',
                             files='', broken_links_inside='', bytes='', tokens='', tokenizer='n/a (text)', raw_text_available='yes' if not raw.startswith('NONE') else 'no', note=''))
        if not surv and not raw:
            rows.append(dict(base, pod='-', location='(none found)', location_kind='none', symlink_target_or_first_broken='', exists='no', files='', broken_links_inside='',
                             bytes='', tokens='', tokenizer='', raw_text_available='no', note='no token file or raw text for this domain was found on any pod/ws; see builder named in source_dataset'))

    mapped = {(('data16' if 'data16' in x['location'] else 'data14' if 'data14' in x['location'] else 'data13'), None, None) for x in rows}
    mp=set()
    for ds in SURV.values():
        for x in ds:
            if x['kind']=='tar49':
                m=re.search(r'/(data\d+)/chunk_\*\.tar  \(member (\S+)/(\S+)/\)',x['loc']); mp.add((m.group(1),m.group(2),m.group(3)))
    extras(rows, mp)
    # (3) every other reel dir that was scanned (superset dirs of the old runs + Saga CPT dirs)
    seen = {(r['location']) for r in rows}
    other = collections.defaultdict(lambda: collections.Counter())
    for (pod, rdir, d), f in sorted(SCAN.items()):
        if d == '-': continue
        rd = rdir.replace(KR, '')
        if rd in ('runs7b/stable3cfg/reels_v12', 'runs7b/mid41cfg/reels_mid41') and pod != 'x':
            pass
        loc = rdir + '/' + d
        if loc in seen: continue
        if pod == 'epode': continue
        kind = f[3]; nf = int(f[6]); nb = int(f[7]); tk = int(f[9])
        rows.append(dict(domain=d, group=meta(d)[0], language=meta(d)[1], source_dataset='(other reel dir)', pod=pod, location=loc, location_kind=kind,
                         symlink_target_or_first_broken=(f[4].split('|firstbroken:')[1] if '|firstbroken:' in f[4] else f[4].split('|')[0] if kind.startswith('symlink') else ''),
                         exists='yes' if nf > 0 else 'no', files=nf, broken_links_inside=nb, bytes=tk * 2, tokens=tk, tokenizer='bpe65536', status='', note='reel dir ' + rd))
        other[rd]['ok' if nf > 0 else 'dead'] += 1
        other[rd]['tokens'] += tk
    json.dump({k: dict(v) for k, v in other.items()}, open(INV + '/other_reel_dirs_summary.json', 'w'), indent=1)
    json.dump(summary, open(INV + '/domain_summary.json', 'w'), indent=1, default=str)
    cols = ['domain', 'group', 'language', 'source_dataset', 'pod', 'location', 'location_kind', 'symlink_target_or_first_broken', 'exists', 'files', 'broken_links_inside',
            'bytes', 'tokens', 'tokenizer', 'raw_text_available', 'tokens_unique_65k_podM', 'token_method', 'weight_stable_v12', 'weight_mid41', 'recipe_s2', 'recipe_s3',
            'passes_400B_stable', 'passes_old7b_v11_report', 'passes_mid41', 'status', 'note']
    with open(INV + '/inventory.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    print('rows', len(rows), 'domains', len(summary))

if __name__ == '__main__':
    main()
