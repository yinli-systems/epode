"""Trivial source-level rejects for web pages (comment threads, revision-diff pages, UI boilerplate, stripped formulas)."""
import re
_COMMENT = re.compile(r"Leave a (?:Reply|comment)|Post a [Cc]omment|Your email address will not be published|(?:One|\d+) (?:responses?|comments?|thoughts?) (?:on|to)|Reply to this discussion|"
                      r"Comment #\d+|Welcome guest|You're not logged in|This is machine translation|Akismet|Notify me of (?:new|follow)|Like Loading|Comments? \(\d+\)|Add a comment|Post as a guest")
_SAYS = re.compile(r"\b(?:says|wrote|writes):|(?m:^\d{1,3}\.\s+[A-Z][A-Za-z .]{2,30}\s+(?:\w+ \d{1,2}, \d{4}|\d{1,2} \w+ \d{4}))|(?m:^\d{1,3}\. .{0,60}\d{1,2}:\d{2}\s*[ap]m)", re.I)
_FORUM = re.compile(r"Posts: \d+|Joined: |\bsaid\.\.\.|Anonymous said|\d+ (?:months?|years?|weeks?|days?|hours?),? (?:\d+ \w+ )?ago|Skip Navigation|left parenthesis|start fraction|Syllabus|Office [Hh]ours")
_GAPS = re.compile(r"\b(?:and|if|of|for|let|then|where|is|are|be|that|by|with|in|to|on|at)\s+[.,;:]|\b(?:Let|Suppose|Then|Assume|Choose)\s+(?:and\s+)?(?:be|is|are|has|have|denote|satisfy|satisfies|such)\b")
_EQNUM = re.compile(r"(?m)^\s*\(\d+\)\s*$")
def web_reject(url, text):
    if url and ("diff=" in url or "oldid=" in url or "action=history" in url): return "revision_page"
    if _COMMENT.search(text): return "comment_or_ui"
    if len(_SAYS.findall(text)) >= 2: return "comment_thread"
    if len(_EQNUM.findall(text)) >= 3: return "stripped_formulas"
    if _FORUM.search(text): return "forum_or_ui"
    if len(_GAPS.findall(text)) >= 3: return "stripped_formulas_gaps"
    return None
