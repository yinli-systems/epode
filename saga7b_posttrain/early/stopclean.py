"""Natural-stopping helpers. clean(text): strips boilerplate sign-offs at the end of a reply (en/zh), e.g. "Let me know if you
need anything else!", "希望对你有帮助！", "如果你还有其他问题，随时问我". stop_stats(reply): signoff / trailing-question / abrupt flags."""
import re
SIGNOFF = re.compile(r'(\n|^|(?<=[.!?。！？]))\s*(let me know if[^\n]*|feel free to (ask|reach out)[^\n]*|hope (this|that) helps[^\n]*|i hope this helps[^\n]*|happy to help[^\n]*|'
                     r'is there anything else[^\n]*|if you have any (other |more |further )?questions[^\n]*|'
                     r'希望(这|以上|我的回答)?(对你|能)?(有所|有|能有所)?帮助[^\n]*|如果你?还有(其他|任何|别的)?(问题|疑问)[^\n]*|随时(问我|告诉我|找我)[^\n]*|有(任何|其他)问题[^\n]*欢迎[^\n]*|祝你[^\n]{0,20}[！!。]?)\s*$', re.I)
def clean(t):
    prev = None
    while prev != t:
        prev = t; t = SIGNOFF.sub('', t.rstrip()).rstrip()
    return t
def stop_stats(t):
    s = t.strip(); last = s.split('\n')[-1] if s else ''
    return dict(signoff=bool(SIGNOFF.search(s)), ends_question=last.endswith(('?', '？')),
                abrupt=bool(s) and not re.search(r'[.!?。！？）)\]】"”`*~:：…」』>]$|\d$', s))
if __name__ == '__main__':
    for x in ["Here is the plan.\n\nLet me know if you need anything else!", "这是答案。希望对你有帮助！", "好的，计划如下。\n如果你还有其他问题，随时问我。"]: print(repr(clean(x)), stop_stats(x))
