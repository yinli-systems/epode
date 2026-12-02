"""fastpre.py - literal pre-filters in front of the hottest filter_docs regexes.
Every patched pattern is an alternation whose every branch contains a fixed literal. If none of those literals occurs in the
input, the regex cannot match, so search() -> None, findall() -> [], subn() -> (text, 0) without running the regex engine;
otherwise the ORIGINAL compiled regex runs. Output is therefore identical by construction.
re.IGNORECASE subtlety: Python's re treats U+0130 (I-dot), U+0131 (dotless i), U+017F (long s) and U+212A (Kelvin) as case
variants of ASCII i/s/k, which str.lower() does not reproduce; any input containing one of them always uses the regex.
Enable: FD_FAST_PRE=1 (filter_docs.py calls patch() at import)."""
_CI_ESC = ('İ', 'ı', 'ſ', 'K')


class Pre:
    def __init__(self, pat, lits, ci):
        self.p, self.lits, self.ci = pat, tuple(lits), ci

    def _maybe(self, s):
        if self.ci:
            if any(c in s for c in _CI_ESC): return True
            s = s.lower()
        return any(l in s for l in self.lits)

    def search(self, s, *a): return self.p.search(s, *a) if self._maybe(s) else None
    def findall(self, s, *a): return self.p.findall(s, *a) if self._maybe(s) else []
    def subn(self, repl, s, *a): return self.p.subn(repl, s, *a) if self._maybe(s) else (s, 0)
    def sub(self, repl, s, *a): return self.p.sub(repl, s, *a) if self._maybe(s) else s
    def __getattr__(self, k): return getattr(self.p, k)


LITS = dict(
    SECRET=(('-----BEGIN ', 'AKIA', 'ghp_', 'gho_', 'ghu_', 'ghs_', 'ghr_', 'sk-', 'xox', 'AIza', 'hf_'), False),
    EMAIL=(('@',), False),
    TEMPLATE=(('{{', 'lorem ipsum', 'undefined undefined', '%s %s', '[object object]', 'nan nan', '{%', '<?php', '&nbsp;',
               '&amp;amp;', 'null null'), True),
    MT_MARK=(('translat', '机器翻译', 'آليا'), True),
)
SPAM_LITS = dict(
    en=(('casino', 'poker', 'roulette', 'slot machine', 'betting', 'bookmaker', 'viagra', 'cialis', 'levitra', 'xanax', 'porn',
         'xxx', 'escort', 'nude', 'sex cam', 'payday loan', 'replica watches', 'cheap jerseys', 'essay writing service',
         'buy followers', 'crypto signals', 'forex signals'), True),
    zh=(('博彩', '赌场', '赌博', '彩票', '六合彩', '百家乐', '娱乐城', '真人娱乐', '老虎机', '色情', '成人视频', '裸聊', '约炮', '代孕', '办证',
         '发票代开', '刷单', '私服', '外挂', '一夜情'), True),
)


def patch(g):
    for name, (lits, ci) in LITS.items():
        g[name] = Pre(g[name], lits, ci)
    g['SPAM'] = dict(g['SPAM'])
    for k, (lits, ci) in SPAM_LITS.items():
        g['SPAM'][k] = Pre(g['SPAM'][k], lits, ci)
