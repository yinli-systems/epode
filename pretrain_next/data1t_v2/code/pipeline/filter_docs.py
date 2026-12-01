#!/usr/bin/env python3
"""filter_docs.py - per-document quality stage: norm/<group>/<source>/ -> clean/<group>/<source>/ (CPU, streaming, resumable).

Contract: DATA_SPEC.md (input = normlib shards part-*.jsonl.zst). Every input shard becomes one output shard of the same name
plus a `.fdone` marker and a per-shard stats file, so a restarted job skips finished shards. Output records are the input
record with `text` normalised and a `qf` dict added (signals for later stages: h64 exact hash, lid, flags, sizes).

Stages, in order (first failing rule names the drop reason):
  1 normalise   NFC, drop zero-width/BOM/soft-hyphen/C0-C1 controls (keep \\n \\t), trailing spaces, >2 blank lines -> 2,
                literal special-token strings (<|endoftext|>, <|im_start|>, <|eot|> ...) removed (counted)
  2 secrets     private keys / cloud keys / tokens in any text -> drop (`secret`); e-mail addresses -> email@example.com (prose)
  3 edges       up to 6 leading / 8 trailing boilerplate lines removed (share/subscribe/cookie/copyright/nav/"read more" in en/zh/ar)
  4 length      prose >= 200 chars (zh >= 120) and >= 40 words; code >= 80 chars; structured >= 20 chars; <= 3M chars
  5 encoding    mojibake (Ã©, â€™, 锟斤拷 ...), U+FFFD, Arabic presentation forms (PDF extraction), spaced-out OCR letters
  6 langid      fastText NLLB-218 LID on 2-3 windows; must match record lang (ar: arb + dialect labels, dialect flagged)
  7 symbols     prose: share of letters too low / symbols, digits, URLs too high ("data dump", link lists)
  8 boilerplate share of short non-sentence lines (navigation), boilerplate-phrase lines, template artefacts ({{ }}, lorem ipsum)
  9 spam        adult / gambling / pharma / SEO keyword lists (en/zh/ar), keyword stuffing (one content word dominates)
 10 mt          machine-translation markers (explicit "translated automatically" notices); weak, the classifier does the rest
 11 repetition  quality_next.repetition_reject (calibrated Gopher rules), Arabic on a diacritic-free copy, code: own loop rules
 12 code        minified / generated / data-file / base64-blob detection, max line length
 13 truncation  document must end naturally: prose ends with terminal punctuation (after trimming short trailing tag/date
                lines); 'read more' / '...' / 未完待续 / اقرأ المزيد endings; math: unbalanced $ / \\begin, ends on an operator;
                code: unbalanced brackets / open triple quote / odd ``` fences; structured: ends mid-word
 14 exact dup   blake2b-64 of a canonical form (NFKC, lower, whitespace collapsed) dropped inside the shard; cross-shard and
                cross-source exact + near dups are removed by neardup_join.py using qf.h64

usage:
  filter_docs.py --in /opt/pretrain_next/data500b/norm/zh/cci3_hq --out /opt/pretrain_next/data500b/clean/zh/cci3_hq \\
                 --audit /opt/pretrain_next/data500b/audit/zh/cci3_hq/filter [--mode auto] [--procs 24] [--max-shards N]
  filter_docs.py --selftest
  filter_docs.py --report OUT_DIR AUDIT_DIR       # rebuild FILTER_MANIFEST.json + audit samples from finished shards
Modes: auto (default: code group or lang code:* -> code; source name qa_*/lean_* or meta.problem/question -> structured;
       math group -> math; else prose), or force prose|math|code|structured.
Audit output: drops_<reason>.jsonl (<= 500 docs each: id, reason, detail, head 1500 chars, tail 400 chars), kept_sample.jsonl
(500), REVIEW.md (5 per reason, readable). FILTER_MANIFEST.json in --out: docs/bytes in and out, per-reason counts and bytes.
"""
import argparse, collections, glob, hashlib, io, json, math, multiprocessing as mp, os, random, re, sys, time, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'lib'))
import quality_next  # noqa: E402  (calibrated repetition rules, unchanged copy of pretrain_next/code/quality_next.py)

LID_PATH = os.path.join(HERE, 'models', 'lid218.bin')
VERSION = 'filter_docs v1.2 2026-11-29'
SAMPLE_PER_REASON = 500
SHARD_SAMPLE = 40            # per shard and reason; the report step reservoir-samples down to SAMPLE_PER_REASON

# ----------------------------------------------------------------------------------------------------------- thresholds
T = dict(
    min_chars=dict(prose=200, prose_zh=120, math=120, code=80, structured=20), min_words=dict(prose=40, math=15),
    max_chars=3_000_000,
    lid_min=dict(prose=0.65, math=0.30, structured=0.30), lid_min_zh=0.50, lid_min_ar=0.55,
    fffd_max=0.0005, mojibake_max=3, ar_presentation_max=0.02, spaced_letters_max=0.25,
    letter_share_min=dict(prose=0.55, math=0.30, structured=0.30), url_per_kchar_max=4.0, digit_share_max=dict(prose=0.25, math=0.40, structured=0.45),
    nav_char_share_max=0.40, nav_skip_above_chars=50000, boiler_line_share_max=0.25, template_hits_max=2,
    spam_distinct_max=2, spam_per_kchar_min=0.3, stuffing_top_word_max=0.16,
    long_doc_chars=20000, long_short_line_share_max=0.5,
    zh_han_share_min=0.55, zh_kana_hangul_max=0.03, trunc_min_words=8, trunc_min_chars_zh=20,
    code_max_line=2000, code_mean_line_max=120, code_alnum_min=0.25, code_b64_share_max=0.25, code_dup_line_max=0.55,
)
SPECIAL = re.compile(r'<\|[A-Za-z0-9_]{1,40}\|>|<\|endoftext\|>|<\uff5c[^\uff5c]{1,40}\uff5c>')
ZW = re.compile('[\u200b\u200e\u200f\u2028\u2029\u2060\ufeff\u00ad\u202a-\u202e\u2066-\u2069]')
CTRL = re.compile('[\x00-\x08\x0b-\x1f\x7f-\x9f]')
EMAIL = re.compile(r'\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,120}\.[A-Za-z]{2,10}\b')
SECRET = re.compile(r'-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----|\bAKIA[0-9A-Z]{16}\b|\bgh[pousr]_[A-Za-z0-9]{36}\b'
                    r'|\bsk-(?:proj-)?[A-Za-z0-9]{32,}\b|\bxox[baprs]-[A-Za-z0-9-]{10,}\b|\bAIza[0-9A-Za-z_-]{35}\b|\bhf_[A-Za-z]{34}\b')
MOJIBAKE = re.compile(r'Ã[\u0080-\u00bf]|â€[\u0080-\u00bf™œ]|Ã¢â|锟斤拷|ï¿½|Ð[\u0080-\u00bf]Ð|Ø[\u0080-\u00bf]Ø|Ù[\u0080-\u00bf]Ù')
AR_DIAC = re.compile('[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]')     # harakat, Quranic marks, tatweel
AR_PRES = re.compile('[\ufb50-\ufdff\ufe70-\ufeff]')
URL = re.compile(r'https?://\S+|www\.\S+')
TERMINAL = set('.!?。！？…"\'”’)）」』】》»؟۔!;；:：*`') | {'।'}
LINE_END_OK = re.compile(r'([.!?。！？…؟۔]["\'”’»)）」』】》]*|[)）\]】]|\$\$|\\\]|\\end\{[a-z*]+\}|```)\s*$')
READ_MORE_INLINE = re.compile(r'(…|\.\.\.)\s*(تابع قراءة|اقرأ المزيد|read more|continue reading|阅读全文|查看全文)', re.I)
AR_CONNECTOR_END = re.compile(r'(?:^|\s)(و|في|من|على|إلى|الى|عن|أن|ان|التي|الذي|الذين|مع|بين|أو|ثم|لكن|حتى|عند|بعد|قبل)$')
READ_MORE = re.compile(r'(read more|continue reading|click here to read|full story|\[\.\.\.\]|\[…\]|…\s*$|\.\.\.\s*$|'
                       r'阅读全文|展开全文|未完待续|查看更多|点击查看|更多内容|继续阅读|اقرأ المزيد|تابع القراءة|للمزيد|يتبع)\s*$', re.I)

BOILER = {
    'en': r'cookie|privacy policy|terms of (use|service)|all rights reserved|copyright ©|©\s*\d{4}|subscribe|newsletter|sign up|log ?in|'
          r'share (this|on)|follow us|click here|javascript|related (posts|articles)|leave a (comment|reply)|posted (by|in|on)|'
          r'tags?:|categories:|advertisement|skip to (main )?content|back to top|you may also like|powered by|previous (post|article)|next (post|article)',
    'zh': r'版权所有|免责声明|点击|登录|注册|上一篇|下一篇|扫一扫|微信|公众号|关注我们|阅读原文|责任编辑|来源[:：]|转载|分享到|相关阅读|相关文章|'
          r'返回顶部|广告|联系我们|首页|热门推荐|本文由|原标题|编辑[:：]|浏览次数|发布时间',
    'ar': r'جميع الحقوق محفوظة|سياسة الخصوصية|اشترك|تسجيل الدخول|شارك|تابعونا|اقرأ أيضا|اقرأ أيضاً|مواضيع ذات صلة|الرئيسية|'
          r'إعلان|اتصل بنا|المصدر[:：]|نشر في|التعليقات|أضف تعليق|كلمات مفتاحية|الوسوم|انسخ والصق|تابع قراءة|الووردبريس',
}
BOILER = {k: re.compile(v, re.I) for k, v in BOILER.items()}
SPAM = {
    'en': r'\b(casino|poker|roulette|slot machines?|betting|bookmaker|viagra|cialis|levitra|xanax|porn|xxx|escort|nude|sex cams?|'
          r'payday loans?|replica watches|cheap jerseys|essay writing service|buy followers|crypto signals|forex signals)\b',
    'zh': r'博彩|赌场|赌博|彩票|六合彩|百家乐|娱乐城|真人娱乐|老虎机|色情|成人视频|裸聊|约炮|代孕|办证|发票代开|刷单|私服|外挂|一夜情',
    'ar': r'(?<![\u0600-\u06ff])(?:كازينو|قمار|مراهنات|بوكر|سكس|إباحية?|اباحية?|فياجرا|قروض سريعة|روليت)(?![\u0600-\u06ff])',
}
SPAM = {k: re.compile(v, re.I) for k, v in SPAM.items()}
TEMPLATE = re.compile(r'\{\{[^{}\n]{0,60}\}\}|lorem ipsum|\bundefined\b undefined|%s %s|\[object Object\]|NaN NaN|'
                      r'\{%\s*\w+|<\?php|&nbsp;|&amp;amp;|\bnull null\b', re.I)
MT_MARK = re.compile(r'(this (article|page|text) (was|has been|is) (automatically|machine)[- ]translated|translated (automatically|by google)|'
                     r'本文由机器翻译|本文为机器翻译|机器翻译仅供参考|تمت الترجمة آليا|تمت ترجمة هذا المقال آليا|مترجم آليا)', re.I)
GEN_CODE = re.compile(r'(auto-?generated|autogenerated|do not edit|generated by (the )?(protoc|swagger|openapi|thrift|antlr|bison|yacc|sqlc|'
                      r'mockgen|jooq|django \d)|code generated .* do not edit|this file was generated)', re.I)
B64 = re.compile(r'[A-Za-z0-9+/=]{120,}')
STOP = set('the of and to in a is that for on with as by was are be it this from or at an which have has not but were their'
           ' can also its they more one all been will would there than other into these such some may who when about'.split())
AR_LABELS_MSA = {'arb_Arab'}
AR_LABELS_DIALECT = {'arz_Arab', 'ary_Arab', 'apc_Arab', 'ajp_Arab', 'acm_Arab', 'acq_Arab', 'aeb_Arab', 'ars_Arab', 'acw_Arab', 'ayp_Arab', 'aec_Arab', 'shu_Arab', 'apd_Arab'}
ZH_LABELS = {'zho_Hans', 'zho_Hant', 'yue_Hant'}
EN_LABELS = {'eng_Latn'}


# ------------------------------------------------------------------------------------------------------------ helpers
def normalise(text, code):
    n_special = len(SPECIAL.findall(text))
    if n_special:
        text = SPECIAL.sub('', text)
    text = unicodedata.normalize('NFC', text)
    text = ZW.sub('', CTRL.sub('', text.replace('\r\n', '\n').replace('\r', '\n')))
    lines = [l.rstrip() for l in text.split('\n')]
    if not code:
        lines = [l.replace('\u00a0', ' ').replace('\u3000\u3000', '\u3000') for l in lines]
    text = '\n'.join(lines)
    text = re.sub(r'\n{4,}', '\n\n\n', text) if code else re.sub(r'\n{3,}', '\n\n', text)
    return text.strip('\n').rstrip() if code else text.strip(), n_special


def lang_key(lang):
    return 'zh' if lang.startswith('zh') else 'ar' if lang.startswith('ar') else 'en'


def is_boiler_line(line, lk):
    s = line.strip()
    if not s:
        return False
    if len(s) <= 120 and (BOILER[lk].search(s) or BOILER['en'].search(s)):
        return True
    return False


def strip_edges(text, lk):
    lines = text.split('\n'); head = tail = 0
    while lines and head < 6 and (is_boiler_line(lines[0], lk) or not lines[0].strip()):
        head += bool(lines[0].strip()); lines.pop(0)
    while lines and tail < 8 and (is_boiler_line(lines[-1], lk) or not lines[-1].strip()):
        tail += bool(lines[-1].strip()); lines.pop()
    return '\n'.join(lines).strip(), head + tail


TAIL_HEADINGS = {x.lower() for x in """references|external links|see also|further reading|notes|bibliography|sources|citations|footnotes|notes and references|
works cited|literature|related articles|参考文献|參考文獻|参考资料|參考資料|外部链接|外部連結|外部連接|相关条目|相關條目|相关项目|相關項目|参见|參見|注释|註釋|
脚注|腳註|延伸阅读|延伸閱讀|参考|參考|来源|來源|مراجع|المراجع|مصادر|المصادر|وصلات خارجية|روابط خارجية|انظر أيضًا|انظر أيضا|ملاحظات|هوامش|
قراءات إضافية|المصادر والمراجع|مراجع ومصادر""".replace('\n', '').split('|')}
LIST_ITEM = re.compile(r'^\s*([-*\u2022\u00b7|>+]|\d{1,3}[.)\u3001]|\(\w{1,3}\)|[a-z][.)]\s)')


def strip_tail_sections(text):
    """Cut a trailing references / external links / see also / categories block (wiki-style tails), and a trailing run of short
    non-sentence lines (category lists, tag lists). Never removes more than half of the document. Returns (text, lines removed)."""
    lines = text.split('\n'); n0 = len(lines); total = len(text); acc = 0; cut = None
    for i, l in enumerate(lines):
        if acc > 0.3 * total and re.sub(r'^[#=*\s]+|[=*:：\s]+$', '', l).lower() in TAIL_HEADINGS:
            cut = i; break
        acc += len(l) + 1
    if cut is not None:
        lines = lines[:cut]
    k = len(lines)
    while k > 1 and (not lines[k - 1].strip() or (len(lines[k - 1].strip()) < 40 and not LINE_END_OK.search(lines[k - 1].strip()))):
        k -= 1
    if sum(len(l) + 1 for l in lines[:k]) >= 0.5 * total:
        lines = lines[:k]
    elif cut is not None and sum(len(l) + 1 for l in lines) < 0.5 * total:
        return text, 0
    return '\n'.join(lines).rstrip(), n0 - len(lines)


FENCE = re.compile(r'```[\s\S]*?(```|$)')


def prose_view(text):
    """Text without fenced / indented code blocks and LaTeX, for language-ID and layout statistics."""
    t = FENCE.sub('\n', text) if '```' in text else text
    if '\n    ' in t:
        t = '\n'.join(l for l in t.split('\n') if not l.startswith(('    ', '\t')))
    return t


_HAN = re.compile('[\u4e00-\u9fff\u3400-\u4dbf]'); _KANA = re.compile('[\u3040-\u30ff\uac00-\ud7af]'); _HAN1 = re.compile('[\u4e00-\u9fff]')


def han_share(text):                         # v1.2-fast: regex counts, identical results to the per-char generator version
    s = text[:20000]
    han = len(_HAN.findall(s))
    kana = len(_KANA.findall(s))
    letters = max(1, sum(map(str.isalpha, s)))
    return han / letters, kana / letters


def n_words(text, lk):
    if lk == 'zh':
        return len(_HAN1.findall(text)) // 2 + len(re.findall(r'[A-Za-z]+', text))
    return len(text.split())


def char_shares(text):
    s = text[:20000]; n = max(1, len(s))
    letters = sum(map(str.isalpha, s)); digits = sum(map(str.isdigit, s))
    return letters / n, digits / n


def windows(text, k=1200):
    if len(text) <= 2 * k:
        return [text]
    if len(text) > 30000:                       # books / papers: skip front matter and back matter
        return [text[int(len(text) * f):int(len(text) * f) + k] for f in (0.1, 0.3, 0.5, 0.7, 0.9)]
    m = len(text) // 2
    return [text[:k], text[m:m + k], text[-k:]]


LID_THP = os.environ.get('FD_LID_THP', '0') == '1'   # speedup 2026-12-01: back the 1.1 GB LID matrix with transparent huge pages (fewer
                                                     # TLB misses in the random embedding gathers; same arithmetic -> identical predictions)


def _anon_maps(min_bytes=64 << 20):
    out = set()
    try:
        for l in open('/proc/self/maps'):
            f = l.split()
            if len(f) < 6:
                a, b = (int(x, 16) for x in f[0].split('-'))
                if b - a >= min_bytes: out.add((a, b))
    except OSError:
        pass
    return out


def _hugepage(regions):
    try:
        import ctypes
        libc = ctypes.CDLL('libc.so.6', use_errno=True); libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        for a, b in regions:
            a2 = (a + (2 << 20) - 1) & ~((2 << 20) - 1); b2 = b & ~((2 << 20) - 1)
            if b2 > a2:
                libc.madvise(a2, b2 - a2, 14)                # MADV_HUGEPAGE (khugepaged/fault path; THP 'madvise' mode on both pods)
                libc.madvise(a2, b2 - a2, 25)                # MADV_COLLAPSE where supported (EINVAL otherwise; harmless)
    except Exception:
        pass


class LID:
    model = None

    @classmethod
    def load(cls):
        if cls.model is None:
            import fasttext
            fasttext.FastText.eprint = lambda *a, **k: None
            before = _anon_maps() if LID_THP else None
            cls.model = fasttext.load_model(LID_PATH)
            if LID_THP:
                _hugepage(_anon_maps() - before)
        return cls.model


    @classmethod
    def predict(cls, text):
        m = cls.load(); votes = collections.Counter(); probs = collections.defaultdict(float)
        if FAST_LID:                                    # v1.3-fast: one middle window, cleaned after cutting (trusted-LID sources)
            w = windows(text); w = w[len(w) // 2]
            ws = [re.sub(r'\s+', ' ', LATEXISH.sub(' ', AR_DIAC.sub('', w)))]
        else:
            ws = windows(re.sub(r'\s+', ' ', LATEXISH.sub(' ', AR_DIAC.sub('', text))))
        labs, ps = m.predict(ws, k=1)
        for l, p in zip(labs, ps):
            lab = l[0].replace('__label__', ''); votes[lab] += 1; probs[lab] += float(p[0])
        lab = votes.most_common(1)[0][0]
        return lab, probs[lab] / len(ws), votes[lab] / len(ws)


FAST_LID = os.environ.get('FD_FAST_LID', '0') == '1'
EARLY_TRUNC = os.environ.get('FD_EARLY_TRUNC', '0') == '1'   # speedup 2026-12-01 (main approved P3); default off = v1.2 order
LATEXISH = re.compile(r'\$[^$]{0,200}\$|\\[a-zA-Z]+|[{}^_]')


def lid_ok(lk, lab, p):
    if lk == 'en':
        return lab in EN_LABELS, ''
    if lk == 'zh':
        return lab in ZH_LABELS, ('zh_hant' if lab != 'zho_Hans' else '')
    if lk == 'ar':
        return lab in AR_LABELS_MSA or lab in AR_LABELS_DIALECT, ('ar_dialect' if lab in AR_LABELS_DIALECT else '')
    return True, ''


def keyword_stuffing(text, lk):
    if lk != 'en' and lk != 'ar':
        return 0.
    words = [w for w in re.findall(r'[^\W\d_]{4,}', text.lower()) if w not in STOP]
    if len(words) < 150:
        return 0.
    return collections.Counter(words).most_common(1)[0][1] / len(words)


def code_reject(text):
    lines = text.split('\n'); lens = [len(l) for l in lines]
    if max(lens) > T['code_max_line']:
        return 'code_long_line', max(lens)
    if sum(lens) / max(1, len(lines)) > T['code_mean_line_max']:
        return 'code_minified', round(sum(lens) / len(lines), 1)
    s = text[:50000]
    if sum(c.isalnum() for c in s) / max(1, len(s)) < T['code_alnum_min']:
        return 'code_low_alnum', ''
    if sum(len(m) for m in B64.findall(s)) / max(1, len(s)) > T['code_b64_share_max']:
        return 'code_blob', ''
    if GEN_CODE.search(text[:3000]):
        return 'code_generated', GEN_CODE.search(text[:3000]).group(0)[:40]
    nl = [l.strip() for l in lines if len(l.strip()) >= 20]
    if len(nl) >= 20:
        c = collections.Counter(nl); dup = sum(v - 1 for v in c.values() if v > 1) / len(nl)
        if dup > T['code_dup_line_max']:
            return 'repetition', f'code_dup_lines {dup:.2f}'
    digits = sum(ch.isdigit() for ch in s) / max(1, len(s))
    if digits > 0.45:
        return 'code_data_dump', round(digits, 2)
    return '', ''


STRS = re.compile(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|`(?:\\.|[^`\\])*`')
COMMENTS = re.compile(r'//[^\n]*|#[^\n]*|/\*[\s\S]*?\*/')


BRACKET_LANGS = ('python', 'c', 'cpp', 'c++', 'java', 'javascript', 'typescript', 'go', 'rust', 'c#', 'csharp', 'php', 'kotlin', 'swift',
                 'scala', 'dart', 'objective-c', 'cuda', 'r', 'julia', 'shell', 'bash', 'perl', 'lua')


def code_truncated(text, lang):
    lname = lang.split(':', 1)[-1].lower()
    if lname not in BRACKET_LANGS:
        return 'open_code_fence' if lname in ('markdown', 'md') and text.count('```') % 2 else ''
    if text.count('"""') % 2 or text.count("'''") % 2:
        return 'open_triple_quote'
    if text.count('```') % 2:
        return 'open_code_fence'
    body = COMMENTS.sub('', STRS.sub('""', text)) if 'python' not in lang else re.sub(r'#[^\n]*', '', STRS.sub('""', text))
    bal = sum(body.count(o) - body.count(c) for o, c in ('{}', '()', '[]'))
    if bal >= 2:            # one stray bracket inside a regex / heredoc is common; two or more open at EOF means cut
        return f'open_brackets_{bal}'
    last = text.rstrip().split('\n')[-1].rstrip()
    if last.endswith((',', '\\', '(', '[', '{', '=', '+', '&&', '||')) or ('python' in lang and last.endswith(':')):
        return 'ends_mid_statement'
    return ''


def prose_truncated(text, mode, lk):
    """'' = ends naturally, else reason. Evidence of a cut is a long final prose line that stops on a letter / comma / connector
    (list items, table rows, headings, references and other short final lines are not evidence)."""
    lines = [l for l in text.rstrip().split('\n') if l.strip()]
    last = lines[-1].strip()
    if READ_MORE.search(last):
        return 'read_more_ending'
    if mode == 'math':
        t = text[-20000:]
        if (t.count('$') - 2 * t.count('\\$')) % 2 or len(re.findall(r'\\begin\{', t)) > len(re.findall(r'\\end\{', t)):
            return 'math_unbalanced'
        if re.search(r'(=|\+|\\times|\\cdot|\\frac\{[^}]*|\\\\)\s*$', last):
            return 'math_ends_on_operator'
    if LIST_ITEM.match(lines[-1]) or URL.search(last[-80:]):
        return ''
    if LINE_END_OK.search(last) or last[-1] in TERMINAL:
        return ''
    long_line = (len(last) >= T['trunc_min_chars_zh']) if lk == 'zh' else (len(last.split()) >= T['trunc_min_words'])
    if not long_line:
        return ''
    ch = last[-1]
    if lk == 'en' and (ch.islower() or ch in ',;-\u2013(' ):
        return 'truncated_end'
    if lk == 'zh' and ('\u4e00' <= ch <= '\u9fff' or ch in '，、（(：；'):
        return 'truncated_end'
    if lk == 'ar' and (ch in '،,(:؛' or AR_CONNECTOR_END.search(last)):   # Arabic web often omits the final full stop
        return 'truncated_end'
    return ''


def canon_hash(text):
    c = re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text).lower()).strip()
    return int.from_bytes(hashlib.blake2b(c.encode('utf-8', 'replace'), digest_size=8).digest(), 'little')


def pick_mode(rec, forced, source):
    if forced != 'auto':
        return forced
    lang = rec.get('lang') or ''; group = rec.get('group') or ''; meta = rec.get('meta') if isinstance(rec.get('meta'), dict) else {}   # data1t_v2: other ingesters store meta as a string
    if lang.startswith('code'):
        return 'code'
    if source.startswith(('qa_', 'lean_', 'synv', 'sft_')) or any(k in meta for k in ('problem', 'question', 'solution', 'answer', 'patch')):
        return 'structured'
    if group == 'code':
        return 'code'
    if group == 'math' or meta.get('domain') == 'math':
        return 'math'
    return 'prose'


# ------------------------------------------------------------------------------------------------------------ the filter
def filter_one(rec, mode, seen):
    """Returns (reason, detail, new_text, qf). reason '' = keep."""
    lang = rec.get('lang') or 'en'; lk = lang_key(lang); code = mode == 'code'
    text, n_special = normalise(rec.get('text') or '', code)
    qf = dict(mode=mode, special_removed=n_special)
    if SECRET.search(text):
        return 'secret', SECRET.search(text).group(0)[:12] + '...', text, qf
    if not code:
        raw_lines = [l.strip() for l in text[-3000:].split('\n') if l.strip()]
        if raw_lines and READ_MORE_INLINE.search(raw_lines[-1]):
            return 'read_more_ending', raw_lines[-1][-60:], text, qf
        bare_ellipsis = bool(re.search(r'(…|\.\.\.)\s*$', raw_lines[-1])) if raw_lines else False
        rm = READ_MORE.search(raw_lines[-1]) if raw_lines else None
        if rm and bare_ellipsis and lk == 'zh' and not re.search(r'(阅读全文|展开全文|未完待续|查看更多|继续阅读)', raw_lines[-1]):
            rm = None                               # Chinese prose ends with a stylistic "……" often; not a teaser cut
        if raw_lines and rm and (len(raw_lines[-1]) > 25 or len(raw_lines) < 2 or not LINE_END_OK.search(raw_lines[-2])):
            return 'read_more_ending', raw_lines[-1][-60:], text, qf          # teaser cut: "... Read more" / "阅读全文"
        text, n_email = EMAIL.subn('email@example.com', text); qf['email_masked'] = n_email
        text, trimmed = strip_edges(text, lk); qf['edge_lines_removed'] = trimmed
        if mode in ('prose', 'math'):
            text, tl = strip_tail_sections(text)
            if tl: qf['tail_lines_removed'] = tl
        if len(text) > 20000:                       # running heads / page numbers of converted books: short lines repeated >= 5x
            cnt = collections.Counter(l.strip() for l in text.split('\n') if 0 < len(l.strip()) < 80)
            heads = {l for l, c in cnt.items() if c >= 5 and not LIST_ITEM.match(l) and len(l) > 3}
            if heads:
                text = '\n'.join(l for l in text.split('\n') if l.strip() not in heads); qf['running_heads_removed'] = len(heads)
    nchar = len(text); qf['n_chars'] = nchar
    # length
    if mode == 'prose':
        mn = T['min_chars']['prose_zh'] if lk == 'zh' else T['min_chars']['prose']
    else:
        mn = T['min_chars'][mode]
    if nchar < mn:
        return 'too_short', nchar, text, qf
    if mode in ('prose', 'math') and n_words(text, lk) < T['min_words'][mode]:
        return 'too_few_words', n_words(text, lk), text, qf
    if nchar > T['max_chars']:
        return 'too_long', nchar, text, qf
    if EARLY_TRUNC and not code and mode != 'structured':   # speedup 2026-12-01: same check as rule 13, run before the costly rules.
        r = prose_truncated(text, mode, lk)                  # Kept set + output bytes identical (it only reads text/mode/lk, never qf);
        if r:                                                # only the drop-reason attribution of multi-failure docs changes.
            return r, text.rstrip()[-60:], text, qf
    # encoding / OCR
    head = text[:200000]
    nf = head.count('\ufffd')
    if nf / max(1, len(head)) > T['fffd_max'] and nf >= 3:
        return 'encoding_fffd', nf, text, qf
    mj = len(MOJIBAKE.findall(head))
    if mj > T['mojibake_max']:
        return 'mojibake', mj, text, qf
    if lk == 'ar' and not code:
        pf = len(AR_PRES.findall(head)) / max(1, len(head))
        if pf > T['ar_presentation_max']:
            return 'ar_presentation_forms', round(pf, 3), text, qf
    if lk == 'en' and mode == 'prose':
        toks = head.split()
        if len(toks) >= 100:
            single = sum(len(t) == 1 and t.isalpha() and t not in ('a', 'A', 'I') for t in toks) / len(toks)
            if single > T['spaced_letters_max']:
                return 'ocr_spaced_letters', round(single, 2), text, qf
    # language
    pv = prose_view(text) if not code else text
    latex_dense = pv.count('$') + pv.count('\\') > 0.01 * len(pv)
    if not code and lk == 'zh':                    # NLLB LID gives unsegmented Chinese low probabilities: use the script instead
        hs, kana = han_share(pv); qf['han_share'] = round(hs, 3)
        lab, p, agree = LID.predict(pv); qf['lid'] = [lab, round(p, 3), round(agree, 2)]
        if lab == 'zho_Hant' or lab == 'yue_Hant':
            qf.setdefault('flags', []).append('zh_hant')
        if kana > T['zh_kana_hangul_max']:
            return 'lang_mismatch', f'kana/hangul {kana:.2f}', text, qf
        if hs < T['zh_han_share_min'] and mode == 'prose':
            return 'lang_low_conf', f'han {hs:.2f}', text, qf
    elif not code:
        lab, p, agree = LID.predict(pv); qf['lid'] = [lab, round(p, 3), round(agree, 2)]
        ok, flag = lid_ok(lk, lab, p)
        m2 = 'math' if (latex_dense and mode == 'prose') else mode
        thr = T['lid_min_ar'] if lk == 'ar' else T['lid_min'][m2]
        if m2 != 'prose':
            thr = min(thr, T['lid_min'][m2])
        if not ok and mode == 'prose':
            return 'lang_mismatch', lab, text, qf
        if not ok and mode != 'prose' and agree > 0.6 and p > 0.8 and lab not in EN_LABELS:
            return 'lang_mismatch', lab, text, qf      # maths / structured: English text in a zh/ar source is tolerated
        if ok and p < thr:
            return 'lang_low_conf', round(p, 2), text, qf
        if flag:
            qf.setdefault('flags', []).append(flag)
    # symbols / layout
    if not code:
        ls, ds = char_shares(AR_DIAC.sub('', pv if len(pv) > 200 else text) if lk == 'ar' else (pv if len(pv) > 200 else text))
        if ls < T['letter_share_min']['math' if (latex_dense and mode == 'prose') else mode]:
            return 'low_letter_share', round(ls, 2), text, qf
        if ds > T['digit_share_max']['math' if (latex_dense and mode == 'prose') else mode]:
            return 'digit_heavy', round(ds, 2), text, qf
        urls = len(URL.findall(head))
        if urls * 1000 / max(1, len(head)) > T['url_per_kchar_max']:
            return 'url_heavy', urls, text, qf
    if mode == 'prose':
        lines = [l.strip() for l in pv.split('\n') if l.strip()]
        if len(lines) >= 8 and len(text) < T['nav_skip_above_chars']:
            nav = sum(len(l) for l in lines if len(l) < 30 and not LINE_END_OK.search(l)) / max(1, sum(map(len, lines)))
            if nav > T['nav_char_share_max']:
                return 'nav_heavy', round(nav, 2), text, qf
        if len(lines) >= 8:
            bl = sum(is_boiler_line(l, lk) for l in lines) / len(lines)
            if bl > T['boiler_line_share_max']:
                return 'boilerplate', round(bl, 2), text, qf
        th = len(TEMPLATE.findall(head)) if not latex_dense else 0
        if th > T['template_hits_max']:
            return 'template_artifact', th, text, qf
        h20 = head[:20000]
        hits = SPAM[lk].findall(h20) + (SPAM['en'].findall(h20) if lk != 'en' else [])
        spam = {m.lower() if isinstance(m, str) else m[0].lower() for m in hits}
        if len(spam) > T['spam_distinct_max'] and len(hits) * 1000 / max(1, len(h20)) >= T['spam_per_kchar_min']:
            return 'spam_keywords', ','.join(sorted(spam))[:60], text, qf
        ks = keyword_stuffing(head, lk)
        if ks > T['stuffing_top_word_max']:
            return 'keyword_stuffing', round(ks, 3), text, qf
        if MT_MARK.search(head):
            return 'machine_translation_marker', MT_MARK.search(head).group(0)[:40], text, qf
    # repetition
    if code:
        r, d = code_reject(text)
        if r:
            return r, d, text, qf
    else:
        rep_text = AR_DIAC.sub('', text) if lk == 'ar' else text
        long_doc = len(rep_text) > T['long_doc_chars']
        if long_doc and mode == 'prose':           # converted books / PDFs: broken layout = mostly tiny lines
            ls_ = [l.strip() for l in rep_text.split('\n') if l.strip()]
            sh = sum(len(l) < 20 for l in ls_) / max(1, len(ls_))
            if sh > T['long_short_line_share_max'] and len(ls_) > 200:
                return 'pdf_layout_garbage', round(sh, 2), text, qf
        chunks = [rep_text] if len(rep_text) <= 150000 else [rep_text[:50000], rep_text[len(rep_text) // 2:len(rep_text) // 2 + 50000], rep_text[-50000:]]
        rmode = 'math' if (mode in ('math', 'structured') or long_doc) else 'prose'   # long docs: line / paragraph loops only
        for ch in chunks:
            r = quality_next.repetition_reject(ch, mode=rmode)
            if r:
                return 'repetition', r, text, qf
    # truncation
    if code:
        r = code_truncated(text, lang)
        if r:
            return 'truncated_code', r, text, qf
    elif mode == 'structured':
        if re.search(r'[A-Za-z]{2,}-$|[,(=+]\s*$', text.rstrip()):
            return 'truncated_end', 'structured', text, qf
    elif not EARLY_TRUNC:                                  # (EARLY_TRUNC already ran this exact check above)
        r = prose_truncated(text, mode, lk)
        if r:
            return r, text.rstrip()[-60:], text, qf
    h = canon_hash(text); qf['h64'] = f'{h:016x}'
    if h in seen:
        return 'exact_dup_in_shard', '', text, qf
    seen.add(h)
    qf['n_chars'] = len(text); qf['n_bytes'] = len(text.encode('utf-8'))
    return '', '', text, qf


# ------------------------------------------------------------------------------------------------------------ driver
def read_lines(path):
    import zstandard as zstd
    with open(path, 'rb') as fh:
        yield from io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding='utf-8', errors='replace')


def sample_view(rec, reason, detail, text):
    return dict(id=rec.get('id'), reason=reason, detail=str(detail), lang=rec.get('lang'), n_chars=len(text),
                head=text[:1500], tail=text[-400:] if len(text) > 1900 else '')


def run_shard(args):
    path, out_dir, audit_dir, mode, source = args
    import zstandard as zstd
    name = os.path.basename(path)
    out = os.path.join(out_dir, name); done = out + '.fdone'
    if os.path.exists(done):
        return name, 'skip'
    st = dict(shard=name, docs_in=0, bytes_in=0, docs_out=0, bytes_out=0, chars_out=0, reasons={}, reason_bytes={}, flags={}, modes={},
              special_removed=0, email_masked=0, edge_lines_removed=0, tail_trimmed_docs=0, version=VERSION)
    samples = collections.defaultdict(list); kept_s = []; seen = set(); rng = random.Random(hash(name) & 0xffff)
    fh = open(out + '.tmp', 'wb'); zw = zstd.ZstdCompressor(level=6, threads=1).stream_writer(fh)
    for line in read_lines(path):
        try:
            rec = json.loads(line)
        except Exception:
            st['reasons']['bad_json'] = st['reasons'].get('bad_json', 0) + 1; continue
        raw = rec.get('text') or ''; nb = len(raw.encode('utf-8', 'replace'))
        st['docs_in'] += 1; st['bytes_in'] += nb
        m = pick_mode(rec, mode, source); st['modes'][m] = st['modes'].get(m, 0) + 1
        try:
            reason, detail, text, qf = filter_one(rec, m, seen)
        except Exception as e:                       # never crash a shard on one odd document
            reason, detail, text, qf = 'filter_error', type(e).__name__, raw, {}
        for k in ('special_removed', 'email_masked', 'edge_lines_removed'):
            st[k] += qf.get(k, 0) or 0
        for f in qf.get('flags', []):
            st['flags'][f] = st['flags'].get(f, 0) + 1
        if reason:
            st['reasons'][reason] = st['reasons'].get(reason, 0) + 1
            st['reason_bytes'][reason] = st['reason_bytes'].get(reason, 0) + nb
            s = samples[reason]
            if len(s) < SHARD_SAMPLE:
                s.append(sample_view(rec, reason, detail, text))
            elif rng.random() < SHARD_SAMPLE / st['reasons'][reason]:
                s[rng.randrange(SHARD_SAMPLE)] = sample_view(rec, reason, detail, text)
            continue
        st['tail_trimmed_docs'] += 'tail_lines_removed' in qf
        rec['text'] = text; rec['qf'] = qf
        zw.write((json.dumps(rec, ensure_ascii=False) + '\n').encode('utf-8'))
        st['docs_out'] += 1; st['bytes_out'] += qf.get('n_bytes', len(text.encode())); st['chars_out'] += len(text)
        if len(kept_s) < SHARD_SAMPLE:
            kept_s.append(sample_view(rec, 'kept', '', text))
        elif rng.random() < SHARD_SAMPLE / st['docs_out']:
            kept_s[rng.randrange(SHARD_SAMPLE)] = sample_view(rec, 'kept', '', text)
    zw.close(); fh.close(); os.replace(out + '.tmp', out)
    os.makedirs(os.path.join(audit_dir, 'shards'), exist_ok=True)
    with open(os.path.join(audit_dir, 'shards', name + '.samples.json'), 'w') as f:
        json.dump(dict(drops=samples, kept=kept_s), f, ensure_ascii=False)
    json.dump(st, open(out + '.stats.json', 'w'), ensure_ascii=False)
    open(done, 'w').write('ok\n')
    return name, f"{st['docs_out']}/{st['docs_in']}"


def report(out_dir, audit_dir):
    stats = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(out_dir, '*.stats.json')))]
    tot = dict(shards=len(stats), docs_in=0, bytes_in=0, docs_out=0, bytes_out=0, chars_out=0, special_removed=0, email_masked=0,
               edge_lines_removed=0, tail_trimmed_docs=0)
    reasons = collections.Counter(); rbytes = collections.Counter(); flags = collections.Counter(); modes = collections.Counter()
    for s in stats:
        for k in tot:
            if k != 'shards': tot[k] += s.get(k, 0)
        reasons.update(s['reasons']); rbytes.update(s['reason_bytes']); flags.update(s['flags']); modes.update(s['modes'])
    man = dict(version=VERSION, thresholds=T, totals=tot, keep_docs=round(tot['docs_out'] / max(1, tot['docs_in']), 4),
               keep_bytes=round(tot['bytes_out'] / max(1, tot['bytes_in']), 4), modes=dict(modes), flags=dict(flags),
               drop_reasons={r: dict(docs=c, share_docs=round(c / max(1, tot['docs_in']), 4), bytes=rbytes[r]) for r, c in reasons.most_common()},
               updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    json.dump(man, open(os.path.join(out_dir, 'FILTER_MANIFEST.json'), 'w'), ensure_ascii=False, indent=1)
    rng = random.Random(7); drops = collections.defaultdict(list); kept = []
    for p in sorted(glob.glob(os.path.join(audit_dir, 'shards', '*.samples.json'))):
        d = json.load(open(p))
        for r, v in d['drops'].items(): drops[r] += v
        kept += d['kept']
    os.makedirs(audit_dir, exist_ok=True)
    for r, v in drops.items():
        rng.shuffle(v)
        with open(os.path.join(audit_dir, f'drops_{r}.jsonl'), 'w') as f:
            for x in v[:SAMPLE_PER_REASON]: f.write(json.dumps(x, ensure_ascii=False) + '\n')
    rng.shuffle(kept)
    with open(os.path.join(audit_dir, 'kept_sample.jsonl'), 'w') as f:
        for x in kept[:SAMPLE_PER_REASON]: f.write(json.dumps(x, ensure_ascii=False) + '\n')
    with open(os.path.join(audit_dir, 'REVIEW.md'), 'w') as f:
        f.write(f'# filter_docs review: {out_dir}\n\nkeep docs {man["keep_docs"]:.1%}, bytes {man["keep_bytes"]:.1%}; docs in {tot["docs_in"]}\n\n')
        f.write('| reason | docs | share |\n|---|---|---|\n')
        for r, v in man['drop_reasons'].items(): f.write(f'| {r} | {v["docs"]} | {v["share_docs"]:.2%} |\n')
        for r, v in list(drops.items()) + [('KEPT', kept)]:
            f.write(f'\n## {r}\n')
            for x in v[:5]:
                f.write(f'\n**{x["id"]}** ({x["detail"]}, {x["n_chars"]} chars)\n```\n{x["head"][:700]}\n...\n{x["tail"][-250:] if x["tail"] else ""}\n```\n')
    return man


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--in', dest='inp'); ap.add_argument('--out'); ap.add_argument('--audit')
    ap.add_argument('--mode', default='auto', choices=['auto', 'prose', 'math', 'code', 'structured'])
    ap.add_argument('--procs', type=int, default=24); ap.add_argument('--max-shards', type=int, default=0)
    ap.add_argument('--source', default=''); ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--report', nargs=2, metavar=('OUT_DIR', 'AUDIT_DIR'))
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.report:
        print(json.dumps(report(*a.report)['totals'])); return
    files = sorted(glob.glob(os.path.join(a.inp, 'part-*.jsonl.zst')))
    if a.max_shards:
        files = files[:a.max_shards]
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.audit, exist_ok=True)
    source = a.source or os.path.basename(a.inp.rstrip('/'))
    LID.load()                                         # loaded once in the parent; forked workers share the pages
    jobs = [(f, a.out, a.audit, a.mode, source) for f in files]
    t0 = time.time(); n = 0
    ctx = mp.get_context('fork')
    with ctx.Pool(min(a.procs, max(1, len(jobs)))) as pool:
        for name, res in pool.imap_unordered(run_shard, jobs):
            n += 1; print(f'[{time.strftime("%H:%M:%S")}] {n}/{len(jobs)} {name} {res} {time.time() - t0:.0f}s', flush=True)
    man = report(a.out, a.audit)
    print('FILTER_DONE', json.dumps(dict(keep_docs=man['keep_docs'], keep_bytes=man['keep_bytes'], **man['totals'])), flush=True)


def selftest():
    good = ('The mitochondrion is the site of oxidative phosphorylation in eukaryotic cells. Its inner membrane carries the electron '
            'transport chain, which pumps protons into the intermembrane space. The resulting gradient drives ATP synthase. Cells with '
            'high energy demand, such as muscle fibres and neurons, contain many mitochondria, and defects in mitochondrial DNA cause a '
            'family of inherited disorders that affect these tissues first.\n\nMitochondria also take part in calcium signalling and in '
            'programmed cell death, which makes them central to cell biology.')
    cases = [
        ('keep', dict(text=good + '\n\nShare this:\nTwitter\nFacebook', lang='en')),
        ('truncated_end', dict(text=good + ' The second major function of the organelle is the regulation of', lang='en')),
        ('read_more_ending', dict(text=good + '\nThe organelle also regulates the levels of calcium in the cytoplasm and\u2026 Read more', lang='en')),
        ('keep', dict(text=good + '\nRead more', lang='en')),
        ('repetition', dict(text='I think that is a good idea and we should go there now. ' * 40, lang='en')),
        ('lang_mismatch', dict(text=good, lang='zh')),
        ('spam_keywords', dict(text=good + ' Best online casino and poker, cheap viagra, payday loans today.', lang='en')),
        ('secret', dict(text=good + ' key AKIAABCDEFGHIJKLMNOP', lang='en')),
        ('mojibake', dict(text=good.replace('e', 'Ã©', 8).replace('the', 'â€™the', 3), lang='en')),
        ('too_short', dict(text='Short text.', lang='en')),
        ('keep', dict(text='线粒体是真核细胞进行氧化磷酸化的场所。它的内膜上有电子传递链，把质子泵到膜间隙，形成的浓度差驱动三磷酸腺苷合酶。'
                           '肌肉和神经元这类耗能多的细胞含有大量线粒体。线粒体脱氧核糖核酸的缺陷会引起一组遗传病，首先影响这些组织。'
                           '线粒体还参与钙信号传递和细胞程序性死亡，是细胞代谢的中心。', lang='zh')),
        ('read_more_ending', dict(text='线粒体是真核细胞进行氧化磷酸化的场所。它的内膜上有电子传递链，把质子泵到膜间隙，形成的浓度差驱动三磷酸腺苷合酶。'
                                       '肌肉和神经元这类耗能多的细胞含有大量线粒体。线粒体脱氧核糖核酸的缺陷会引起一组遗传病，首先影响这些组织。'
                                       '线粒体还参与钙信号传递和细胞程序性死亡，是细胞代谢的\n阅读全文', lang='zh')),
        ('keep', dict(text='الميتوكوندريا هي العضيات التي تنتج معظم الطاقة في الخلية حقيقية النواة، إذ تحتوي غشاؤها الداخلي على سلسلة نقل الإلكترونات '
                           'التي تضخ البروتونات إلى الحيز بين الغشائين. ويؤدي هذا التدرج إلى تشغيل إنزيم تخليق الأدينوسين ثلاثي الفوسفات. '
                           'وتحتوي الخلايا ذات الاستهلاك العالي للطاقة، مثل الألياف العضلية والخلايا العصبية، على عدد كبير من الميتوكوندريا. '
                           'كما تشارك الميتوكوندريا في إشارات الكالسيوم وفي موت الخلية المبرمج.', lang='ar')),
        ('keep', dict(text='def add(a, b):\n    """Return a + b."""\n    return a + b\n\n\nclass Counter:\n    def __init__(self):\n        self.n = 0\n\n'
                           '    def inc(self):\n        self.n += 1\n        return self.n\n', lang='code:python')),
        ('truncated_code', dict(text='def add(a, b):\n    """Return a + b."""\n    return a + b\n\n\ndef run(items):\n    total = 0\n    for x in items:\n'
                                     '        total = add(total,\n', lang='code:python')),
        ('code_minified', dict(text='var a=' + ';'.join(f'b{i}=function(c){{return c*{i}}}' for i in range(200)), lang='code:javascript')),
    ]
    LID.load(); bad = 0
    for want, rec in cases:
        mode = pick_mode(rec, 'auto', 'test')
        got = filter_one(rec, mode, set())[0] or 'keep'
        alt = {'mojibake': ('encoding_fffd',), 'repetition': ('keyword_stuffing',), 'code_minified': ('code_long_line',), 'read_more_ending': ('lang_low_conf',), 'lang_mismatch': ('lang_low_conf',)}
        ok = got == want or got in alt.get(want, ())
        bad += not ok
        print(('OK  ' if ok else 'FAIL'), f'want={want:18s} got={got:18s} mode={mode}')
    print('filter_docs selftest', 'OK' if not bad else f'{bad} FAILED')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
