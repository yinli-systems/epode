"""en_clean_v1.py ( 2026-12-06): English "nothing bad" layer for the FineWeb own-filter pilot.
 strict at the bottom, lenient at the top.
repair(t): strip literal control / role strings and boilerplate lines (cookie banners, share buttons, copyright footers).
verdict(t): (keep, reason) — drops gambling/casino promo, porn, pharma/essay-mill/crypto-pump spam, astrology & psychic services,
  pseudo-medicine sales, broken text (stripped-link holes, as found in Common Pile wiki dumps), keyword stuffing.
Rules need >= 2 distinct hits or a density, and a debunking/news context keeps the doc (same lesson as zh_clean_v3: substrings mislead)."""
import re
CTRL = re.compile(r"<\|[a-z_/]+\|>|<end>|</?s>|\[br\]|_nl_")
ROLE = re.compile(r"(?m)^\s*(user|assistant|system|human|AI)\s*:\s", re.I)
BOILER = re.compile(r"(?im)^.{0,120}(cookie(s)? (policy|settings|consent)|we use cookies|accept all cookies|all rights reserved|share (this|on) (facebook|twitter)|"
                    r"subscribe to our newsletter|click here to (subscribe|download)|sign up for our newsletter|follow us on|skip to (main )?content|"
                    r"posted in uncategorized|leave a (reply|comment)|your email address will not be published).{0,120}$\n?")
GAMBLE = re.compile(r"\b(online casino|casino bonus|free spins|slot machines? (online|games)|sports ?betting tips|betting odds|no deposit bonus|poker room|"
                    r"bet365|1xbet|baccarat online|togel|judi online|slot gacor)\b", re.I)
ADULT = re.compile(r"\b(porn|xxx|escort service|camgirl|sex chat|nude (pics|videos)|adult dating|hookup site)\b", re.I)
SPAM = re.compile(r"\b(buy (viagra|cialis|tramadol|xanax)|cheap (viagra|cialis)|essay writing service|write my essay|buy essays?|pay someone to (write|do my)|"
                  r"payday loans? (online|fast)|crypto (signals|pump)|guaranteed (returns|profit)|make money fast|work from home and earn|"
                  r"replica (watches|handbags)|weight loss pills?)\b", re.I)
OCCULT = re.compile(r"\b(horoscope|psychic reading|tarot reading|love spell|spell caster|numerology reading|astrology reading|"
                    r"your zodiac sign (today|this week)|manifest(ing)? money|law of attraction)\b", re.I)
PSEUDO = re.compile(r"\b(detox (tea|cleanse|your body)|cures? cancer naturally|miracle cure|big pharma doesn'?t want|alkaline water cures?|"
                    r"vaccines? cause autism|colloidal silver cures?|ionic foot detox)\b", re.I)
CTX = re.compile(r"\b(study|studies|researchers?|according to|scientists?|evidence|debunk|myth|scam|fraud|regulat|court|arrested|law|report(ed)?)\b", re.I)
HOLE = re.compile(r"\b(?:the|a|an)\s+(?:of|in|on|at|for|and|is|was)\b|\b(?:the|a|an|of|in|at|by|from|with|on|to)\s*[,.;:](?!\d)|,\s*,|\(\s*\)", re.I)

def repair(t):
    t = CTRL.sub("", t); t = BOILER.sub("", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()

def verdict(t):
    n = max(1.0, len(t) / 1000.0)
    if ROLE.search(t): return False, "role_marker"
    if ADULT.search(t): return False, "adult"
    if len(GAMBLE.findall(t)) >= 2: return False, "gambling"
    if len(SPAM.findall(t)) >= 2 or (SPAM.search(t) and n < 1.5): return False, "spam"
    ctx = len(CTX.findall(t))
    if len(OCCULT.findall(t)) >= 2 and ctx < 3: return False, "occult"
    if len(PSEUDO.findall(t)) >= 1 and ctx < 3: return False, "pseudo_health"
    if len(HOLE.findall(t)) / n >= 1.5: return False, "broken_text"
    w = re.findall(r"[a-z]+", t.lower())
    if len(w) > 200:
        import collections
        top = max((c for x, c in collections.Counter(w).items() if len(x) > 4), default=0)
        if top / len(w) > 0.10 and len(set(w)) / len(w) < 0.25: return False, "keyword_stuffing"   # v1.1: 4% cut topical articles (toilet, HTML email)
    return True, ""
