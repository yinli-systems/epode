"""text_clean.py - document cleanup applied in build_reels before rules / tokenisation (, 2026-11-30 14:50 UTC).

1. collapse_dups(text, group): prose groups only (en_web, zh, en_ref). Removes a line or paragraph that is an exact repeat of the
   previous non-empty one (extraction artefact: "Title / Title / body", repeated question headers). The document is kept.
   rules_v2._antirep_reason then only drops documents that are still repetitive after this repair.
2. scrub_pii(text, group): replaces personal data (filter_docs already maps e-mails to email@example.com):
   - Chinese mainland mobile numbers 1[3-9]xxxxxxxxx (not inside a longer digit run)          -> [PHONE]
   - Chinese resident ID numbers (18 digits, valid ISO 7064 checksum)                          -> [ID_NUMBER]
   - North-American style phone numbers (xxx) xxx-xxxx / xxx-xxx-xxxx / +1 xxx xxx xxxx         -> [PHONE]
   - bank card numbers 16-19 digits passing the Luhn check (optionally grouped by 4)          -> [CARD_NUMBER]
   - public IPv4 addresses (private, loopback, link-local, documentation ranges kept)          -> [IP_ADDRESS]
   Code and math groups: only ID / card numbers (phone- and IP-like strings are often data there).
3. ParaDedup: cross-document paragraph dedup per group with a shared memory-mapped Bloom filter (2^36 bits = 8 GiB per group,
   k=4, ~0.2% false positives at 4e9 paragraphs). A paragraph (>= 60 chars after whitespace/case folding) seen before in the group
   is removed (boilerplate: cookie notices, footers, "about the author", license blurbs repeated across sites). A document losing
   more than half its characters this way is dropped ("para_dup"). Prose groups only. Concurrent writers can miss a few marks
   (benign: a repeat may survive), never drop unique text except Bloom false positives.
"""
import hashlib, os, re
import numpy as np

PROSE = {"en_web", "zh", "en_ref"}

# --- 1. consecutive duplicate lines / paragraphs -------------------------------------------------------------------------
def collapse_dups(text, group):
    if group not in PROSE or "\n" not in text:
        return text
    out, prev = [], None
    for ln in text.split("\n"):
        key = ln.strip()
        if key and len(key) >= 8 and key == prev:
            # drop the repeat and the blank line that separated it from the original, if any
            while out and not out[-1].strip():
                out.pop()
            continue
        out.append(ln)
        if key:
            prev = key
    return "\n".join(out)

# --- 2. PII -------------------------------------------------------------------------------------------------------------
CN_MOBILE = re.compile(r"(?<![0-9])(?:\+?86[- ]?)?1[3-9][0-9]{9}(?![0-9])")
CN_ID = re.compile(r"(?<![0-9])[1-9][0-9]{5}(?:18|19|20)[0-9]{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12][0-9]|3[01])[0-9]{3}[0-9Xx](?![0-9])")
US_PHONE = re.compile(r"(?<![0-9])(?:\+1[ .-]?)?(?:\([2-9][0-9]{2}\)\s?|[2-9][0-9]{2}[ .-])[2-9][0-9]{2}[ .-][0-9]{4}(?![0-9])")
CARD = re.compile(r"(?<![0-9])(?:[0-9]{4}[ -]){3,4}[0-9]{1,4}(?![0-9])|(?<![0-9])[0-9]{16,19}(?![0-9])")
IPV4 = re.compile(r"(?<![0-9.])((?:25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])(?:\.(?:25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])){3})(?![0-9.])")
_W = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2]; _C = "10X98765432"


def _cn_id_ok(s):
    s = s.upper()
    return _C[sum(int(a) * b for a, b in zip(s[:17], _W)) % 11] == s[17]


def _luhn_ok(digits):
    t, alt = 0, False
    for ch in reversed(digits):
        d = ord(ch) - 48
        if alt:
            d *= 2
            if d > 9: d -= 9
        t += d; alt = not alt
    return t % 10 == 0


def _ip_private(ip):
    a, b = (int(x) for x in ip.split(".")[:2])
    return (a in (0, 10, 127) or a >= 224 or (a == 169 and b == 254) or (a == 172 and 16 <= b <= 31) or (a == 192 and b == 168)
            or ip.startswith(("192.0.2.", "198.51.100.", "203.0.113.", "255.")) or (a == 100 and 64 <= b <= 127))


def scrub_pii(text, group):
    if not any(c.isdigit() for c in text[:200000]):
        return text
    text = CN_ID.sub(lambda m: "[ID_NUMBER]" if _cn_id_ok(m.group(0)) else m.group(0), text)
    text = CARD.sub(lambda m: "[CARD_NUMBER]" if (lambda d: 16 <= len(d) <= 19 and _luhn_ok(d))(re.sub(r"[ -]", "", m.group(0))) else m.group(0), text)
    if group in ("code", "math", "chat"):
        return text
    text = CN_MOBILE.sub("[PHONE]", text)
    text = US_PHONE.sub("[PHONE]", text)
    text = IPV4.sub(lambda m: m.group(0) if _ip_private(m.group(1)) else "[IP_ADDRESS]", text)
    return text

# --- 2b. no long chain-of-thought -------------------------------------------------------
CONCISE_SRC = ("numinamath15", "omr_concise", "bench_train", "swallow_math_v2_qa", "swallow_math_v2_textbook", "mathcode_pile")
COT_MARK = re.compile(r"<think>|</think>|<\|begin_of_thought\|>|<\|end_of_thought\|>|\bWait,\s+(?:let me|actually)\b.*\bWait,\s+(?:let me|actually)\b", re.S)


def long_cot(text, source):
    """True -> drop: reasoning traces anywhere; worked solutions longer than 3500 chars in solution-style sources."""
    if "<think>" in text or "</think>" in text or "<|begin_of_thought|>" in text:
        return True
    if source.startswith(CONCISE_SRC) and len(text) > 3500:
        return True
    return bool(COT_MARK.search(text[:20000])) if "Wait," in text else False


# --- 3. cross-document paragraph dedup (Bloom) ---------------------------------------------------------------------------
_WS = re.compile(r"\s+")


class ParaDedup:
    BITS = 1 << 36; K = 4

    def __init__(self, path):
        nbytes = self.BITS // 8
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.truncate(nbytes)
        self.m = np.memmap(path, dtype=np.uint8, mode="r+", shape=(nbytes,))

    def _idx(self, key):
        d = hashlib.blake2b(key.encode("utf-8"), digest_size=16).digest()
        h1 = int.from_bytes(d[:8], "little"); h2 = int.from_bytes(d[8:], "little") | 1
        return [(h1 + i * h2) % self.BITS for i in range(self.K)]

    def seen_then_add(self, key):
        m = self.m; seen = True
        for ix in self._idx(key):
            byte, bit = ix >> 3, 1 << (ix & 7)
            v = m[byte]
            if not (v & bit):
                seen = False
                m[byte] = v | bit
        return seen

    def apply(self, text):
        """returns (new_text, removed_chars)"""
        paras = text.split("\n")
        out, removed = [], 0
        for p in paras:
            k = _WS.sub(" ", p.strip().lower())
            if len(k) >= 60 and self.seen_then_add(k):
                removed += len(p); continue
            out.append(p)
        return "\n".join(out), removed


_PD = {}


def para_dedup(text, group, root=None):
    root = root or os.environ.get("FD1T_PARA_ROOT", "/opt/fd1t/dedup_para")
    if group not in PROSE:
        return text, 0
    pd = _PD.get(group)
    if pd is None:
        pd = _PD[group] = ParaDedup(f"{root}/{group}.bloom")
    return pd.apply(text)


if __name__ == "__main__":
    t = "Title of Paper\n\nTitle of Paper\n\nBody text here.\n" + "call 13812345678 or (415) 555-2671, id 11010519491231002X, ip ${POD_IP} and 192.168.1.1"
    print(collapse_dups(t, "en_ref")); print(scrub_pii(t, "en_web"))
