#!/usr/bin/env python3
"""verify_format_data.py ROWS_U16 [N]. Independent check of the packed format data: splits the
token stream back into documents (EOT-separated), decodes N random ones (default 6,000) and verifies, per document:
  chat   : starts with <|user|>, has exactly one <|assistant|>, ends with END
  format : when the instruction names a format, the answer follows it exactly -
           "label only" -> one label; "Answer: X" default; "The answer is (X)." ; JSON {"answer": "X"}; "答案：X"; "full text of the
           correct option" -> the reply equals one listed option; "####" -> ends with "#### N"; \\boxed{} -> contains \\boxed{N}
  labels : every label the answer cites exists among the listed options
  open   : a reply to a question WITHOUT options never answers with a label or lists options
Prints VERIFY {...} with counts per check and up to 3 examples per failure kind."""
import json, random, re, sys, collections
import numpy as np
from tokenizers import Tokenizer
rows = np.fromfile(sys.argv[1], dtype=np.uint16); N = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json")
EOT, USER, ASSIST, END = 0, 4, 5, 9
starts = np.flatnonzero(rows == EOT); rng = random.Random(7)
pick = sorted(rng.sample(range(len(starts) - 1), min(N, len(starts) - 1)))
C = collections.Counter(); EX = collections.defaultdict(list)
def fail(kind, text):
    C["FAIL_" + kind] += 1
    if len(EX[kind]) < 3: EX[kind].append(text[-500:])
LAB = re.compile(r"(?m)^(?:\(?([A-Za-z]|\d{1,2})[.):]|\[([A-Z])\]|Option (\d{1,2}):)\s+(.*)$")
def options(text):
    """the option block = the LAST run of consecutive labelled lines starting at A / a / 1 (numbered paragraphs inside a passage, like
    "(4). Who am I?", are not options)"""
    found = [((m.group(1) or m.group(2) or m.group(3)), m.group(4).strip()) for m in LAB.finditer(text)]
    seq = lambda l: ord(l) if l.isalpha() else int(l)
    best = {}
    i = 0
    while i < len(found):
        if found[i][0] in ("A", "a", "1"):
            j = i
            while j + 1 < len(found) and seq(found[j + 1][0]) == seq(found[j][0]) + 1 and found[j + 1][0].isalpha() == found[j][0].isalpha(): j += 1
            if j > i: best = dict(found[i:j + 1])
            i = j + 1
        else:
            i += 1
    return best
for i in pick:
    ids = rows[starts[i]:starts[i + 1]].tolist()
    if len(ids) < 4: continue
    C["docs"] += 1
    if ids[1] == USER:
        C["chat"] += 1
        if ids.count(ASSIST) != 1 or ids[-1] != END: fail("chat_structure", tok.decode(ids)); continue
        a = ids.index(ASSIST); prompt = tok.decode(ids[2:a]); reply = tok.decode(ids[a + 1:-1]).strip()
    else:
        txt = tok.decode(ids[1:])
        if END in ids or USER in ids: fail("text_has_chat_tokens", txt); continue
        C["text"] += 1
        m = re.search(r"\n(Answer with the [^\n]*|Respond in JSON[^\n]*|End your answer with[^\n]*|Give the option[^\n]*|Reply with the full text[^\n]*|"
                      r"请选出正确答案[^\n]*|Which option is correct\?|Choose the best answer\.|Choose the correct option\.|Solve the problem, then choose[^\n]*)\n", txt)
        if not m: continue                    # plain exam text, GSM/MATH text or open text: format implicit
        prompt, reply = txt[:m.end()], txt[m.end():].strip()
    opts = options(prompt); has_opts = len(opts) >= 2
    if not has_opts:
        C["open_or_math"] += 1
        if re.search(r"(?m)^\s*\(?[A-E][.):]\s|\b[Tt]he (correct|most sensible) (answer|option) is [A-E]\b|^\(?[A-E]\)?\.?$", reply): fail("open_reply_has_label", prompt[-200:] + " => " + reply)
        if "####" in prompt and not re.search(r"#### -?\d+$", reply): fail("gsm_hash", reply)
        if "\\boxed{}" in prompt and "\\boxed{" not in reply: fail("boxed", reply)
        if "The answer is N." in prompt and not re.search(r"The answer is -?\d+\.$", reply): fail("answer_is_N", reply)
        if "答案：" in prompt and not re.search(r"答案：-?\d+$", reply): fail("zh_answer_N", reply)
        continue
    C["mc"] += 1; labels = set(opts)
    cited = re.findall(r"^\(?([A-Za-z]|\d{1,2})\)?$|^Answer: \(?([A-Za-z]|\d{1,2})\)?$|The answer is \(([A-Za-z]|\d{1,2})\)\.|\"answer\": \"([A-Za-z]|\d{1,2})\"|"
                       r"答案：([A-Za-z]|\d{1,2})$|^([A-Za-z]|\d{1,2})\. |The correct option is ([A-Za-z]|\d{1,2}):|the answer is ([A-Za-z]|\d{1,2})[.:]|^\[([A-Z])\]", reply, re.M)
    cited = {x for t in cited for x in t if x}
    if "label only" in prompt or "letter of the correct option only" in prompt or "number of the correct option only" in prompt:
        if not re.fullmatch(r"\(?([A-Za-z]|\d{1,2})\)?", reply): fail("label_only_violated", prompt[-160:] + " => " + reply)
    if "Respond in JSON" in prompt:
        try:
            j = json.loads(reply); assert set(j) == {"answer"} and str(j["answer"]) in labels
        except Exception: fail("json_violated", reply)
    if "The answer is (X)" in prompt and not re.search(r"The answer is \((?:[A-Za-z]|\d{1,2})\)\.$", reply): fail("answer_is_X_violated", reply)
    if "请选出正确答案" in prompt and not re.fullmatch(r"答案：([A-Za-z]|\d{1,2})", reply): fail("zh_label_violated", reply)
    if "full text of the correct option" in prompt:
        if reply not in opts.values(): fail("full_text_not_an_option", reply)
        continue
    if not cited: fail("no_label_found", prompt[-200:] + " => " + reply)
    elif not cited <= labels: fail("label_not_in_options", prompt[-300:] + " => " + reply)
print("VERIFY", json.dumps(dict(counts=dict(C), examples=dict(EX)), ensure_ascii=False)[:6000])
