import re, hashlib
_NON = re.compile(r"[^a-z0-9]+")
def stmt_fp(t, n=240):
    """fingerprint of a problem statement: sha1 of first n alphanumeric chars (lower-cased) after skipping nothing; '' if too short."""
    s = _NON.sub("", (t or "").lower())
    if len(s) < 60: return ""
    return hashlib.sha1(s[:n].encode()).hexdigest()[:16]
def stmt_fp_tail(t, n=240):
    s = _NON.sub("", (t or "").lower())
    if len(s) < 120: return ""
    return hashlib.sha1(s[-n:].encode()).hexdigest()[:16]
