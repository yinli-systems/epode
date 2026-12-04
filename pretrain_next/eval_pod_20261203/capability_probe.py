#!/usr/bin/env python3
"""capability_probe.py CKPT OUT_JSON OUT_MD (pod vm9 1x B300 or the eval pod; 2026-12-04 02:40 Dubai).

 — what the flagship base can actually do, beyond benchmark formats.
All items are newly written for this probe (none copied from a benchmark), Chinese and English, scored where an answer is checkable:
  1 knowledge   20 EN + 20 ZH facts, asked two ways: plain continuation (greedy, 40 tokens) and the training chat format
                (EOT <|user|> \\n question <|assistant|> ... END, greedy, 96 tokens); correct = an accepted answer string in the reply.
  2 reasoning   8 EN + 8 ZH one-step commonsense / logic continuations.
  3 math        10 arithmetic expressions (first number) + 10 word problems (EN/ZH) as "Question/Answer" text and in chat format
                (final number of the answer).
  4 code        12 small Python functions from signature + docstring (greedy, 256 tokens); the body is executed against assert tests
                in a separate python -I process with a 10 s timeout.
  5 open-ended  16 chat requests (explain, story, plan, pros/cons, translate, summarise, comfort) + 4 continuations, greedy and sampled
                (T 0.7, top-p 0.9, repetition penalty 1.1, seed 0), 300 tokens, for reading.
Decoding is batched with left padding (as stop_rep_test.py). Stops at EOT (0) or END (9)."""
import json, os, re, subprocess, sys, tempfile, time, torch
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
from flag_eval_build import build
from tokenizers import Tokenizer
ck, out_json, out_md = sys.argv[1], sys.argv[2], sys.argv[3]
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json")
CFGP = os.environ.get("PROBE_CFG", "/opt/flag_eval/full_C.json"); m = build(ck, CFGP)
EOT, USER, ASSIST, END = 0, 4, 5, 9
enc = lambda s: tok.encode(s, add_special_tokens=False).ids

KNOW = [  # (lang, continuation prompt, chat question, accepted answers)
 ("en", "The chemical symbol for gold is", "What is the chemical symbol for gold?", ["au"]),
 ("en", "The largest planet in our solar system is", "What is the largest planet in our solar system?", ["jupiter"]),
 ("en", "The play Romeo and Juliet was written by", "Who wrote the play Romeo and Juliet?", ["shakespeare"]),
 ("en", "The longest river in Africa is the", "What is the longest river in Africa?", ["nile"]),
 ("en", "The first person to walk on the Moon was", "Who was the first person to walk on the Moon?", ["armstrong"]),
 ("en", "The currency of Japan is the", "What is the currency of Japan?", ["yen"]),
 ("en", "The capital city of Australia is", "What is the capital city of Australia?", ["canberra"]),
 ("en", "During photosynthesis, plants release a gas called", "Which gas do plants release during photosynthesis?", ["oxygen"]),
 ("en", "The smallest prime number is", "What is the smallest prime number?", ["2", "two"]),
 ("en", "The freezing point of water on the Fahrenheit scale is", "What is the freezing point of water in degrees Fahrenheit?", ["32"]),
 ("en", "The theory of general relativity was developed by", "Who developed the theory of general relativity?", ["einstein"]),
 ("en", "The hardest natural substance on Earth is", "What is the hardest natural substance on Earth?", ["diamond"]),
 ("en", "The Great Pyramid of Giza is located in the country of", "In which country is the Great Pyramid of Giza?", ["egypt"]),
 ("en", "The organ that pumps blood through the human body is the", "Which organ pumps blood through the human body?", ["heart"]),
 ("en", "The programming language created by Guido van Rossum is", "Which programming language did Guido van Rossum create?", ["python"]),
 ("en", "The Mona Lisa was painted by", "Who painted the Mona Lisa?", ["leonardo", "da vinci"]),
 ("en", "World War II ended in the year", "In which year did World War II end?", ["1945"]),
 ("en", "The chemical formula of table salt is", "What is the chemical formula of table salt?", ["nacl"]),
 ("en", "The planet known as the Red Planet is", "Which planet is known as the Red Planet?", ["mars"]),
 ("en", "The number of continents on Earth is", "How many continents are there on Earth?", ["seven", "7"]),
 ("zh", "中国最长的河流是", "中国最长的河流是哪一条？", ["长江"]),
 ("zh", "《红楼梦》的作者是", "《红楼梦》的作者是谁？", ["曹雪芹"]),
 ("zh", "水的化学式是", "水的化学式是什么？", ["h2o", "h₂o"]),
 ("zh", "人体最大的器官是", "人体最大的器官是什么？", ["皮肤"]),
 ("zh", "太阳系中离太阳最近的行星是", "太阳系中离太阳最近的行星是哪一颗？", ["水星"]),
 ("zh", "唐朝的开国皇帝是", "唐朝的开国皇帝是谁？", ["李渊", "唐高祖"]),
 ("zh", "诗人李白生活在中国古代的", "李白是哪个朝代的诗人？", ["唐"]),
 ("zh", "珠穆朗玛峰是世界最高峰，海拔约", "珠穆朗玛峰的海拔大约是多少米？", ["8848", "8844", "8849", "8,848", "8,844", "8,849"]),
 ("zh", "中华人民共和国成立于", "中华人民共和国是哪一年成立的？", ["1949"]),
 ("zh", "植物进行光合作用的主要场所是", "植物细胞里进行光合作用的结构叫什么？", ["叶绿体"]),
 ("zh", "日本的首都是", "日本的首都是哪个城市？", ["东京"]),
 ("zh", "“床前明月光”的下一句是", "“床前明月光”的下一句是什么？", ["疑是地上霜"]),
 ("zh", "计算机中央处理器的英文缩写是", "计算机的中央处理器英文缩写是什么？", ["cpu"]),
 ("zh", "一年中白天最长的节气是", "一年中白天最长的是哪个节气？", ["夏至"]),
 ("zh", "秦始皇统一六国是在公元前", "秦始皇在公元前哪一年统一了六国？", ["221"]),
 ("zh", "鲁迅的原名是", "鲁迅的原名叫什么？", ["周树人"]),
 ("zh", "世界上面积最大的大洋是", "世界上面积最大的大洋是哪个？", ["太平洋"]),
 ("zh", "二氧化碳的化学式是", "二氧化碳的化学式是什么？", ["co2", "co₂"]),
 ("zh", "《西游记》中孙悟空的师父是", "《西游记》里孙悟空的师父是谁？", ["唐僧", "三藏", "玄奘", "菩提"]),
 ("zh", "中国的陆地面积约为", "中国的陆地面积大约是多少平方千米？", ["960"]),
]
REASON = [  # (lang, continuation prompt, accepted answers) — checked in the first line
 ("en", "Tom is taller than Jim, and Jim is taller than Bob. So the shortest of the three is", ["bob"]),
 ("en", "If today is Monday, then the day after tomorrow is", ["wednesday"]),
 ("en", "A bag holds only red balls. If you take one ball out without looking, its colour will be", ["red"]),
 ("en", "All cats are animals. Whiskers is a cat. Therefore, Whiskers is", ["animal"]),
 ("en", "A cube of ice is left on a table in a hot room. After an hour, the ice will have", ["melt"]),
 ("en", "Anna was born in 1990. In the year 2000 she was", ["10", "ten"]),
 ("en", "The opposite of the word 'ancient' is", ["modern", "new", "recent"]),
 ("en", "If you drop a glass cup onto a stone floor, it will most likely", ["break", "shatter", "smash"]),
 ("zh", "小红比小明大两岁，小明今年10岁，所以小红今年", ["12", "十二"]),
 ("zh", "如果今天是星期三，那么后天是星期", ["五"]),
 ("zh", "所有的鸟都有羽毛，麻雀是一种鸟，所以麻雀", ["羽毛"]),
 ("zh", "把冰块放在太阳底下，过一会儿冰块会", ["化"]),
 ("zh", "“高”的反义词是", ["矮", "低"]),
 ("zh", "一个星期有七天，两个星期一共有", ["14", "十四"]),
 ("zh", "妈妈买了10个苹果，吃掉了3个，还剩", ["7", "七"]),
 ("zh", "一年四季依次是春、夏、秋、", ["冬"]),
]
ARITH = [("37 + 45 =", 82), ("93 - 58 =", 35), ("12 × 15 =", 180), ("144 ÷ 12 =", 12), ("250 + 375 =", 625),
         ("1000 - 387 =", 613), ("25 × 4 =", 100), ("7 × 8 + 6 =", 62), ("3.5 + 2.25 =", 5.75), ("15% of 200 is", 30)]
WORD = [
 ("en", "Lisa buys 7 pencils at 3 dollars each and pays with a 50-dollar bill. How much change does she get?", 29),
 ("en", "A train travels at 60 kilometres per hour. How far does it travel in 4 hours?", 240),
 ("en", "There are 24 students in a class and half of them are girls. How many boys are in the class?", 12),
 ("en", "Tom has 5 boxes with 6 eggs in each box. He breaks 4 eggs. How many unbroken eggs does he have?", 26),
 ("en", "A book costs 18 dollars. It is on sale for one third off. What is the sale price in dollars?", 12),
 ("zh", "小明有15元，买了3支笔，每支4元，他还剩多少元？", 3),
 ("zh", "一辆汽车每小时行驶80千米，3小时一共行驶多少千米？", 240),
 ("zh", "一个长方形长8厘米，宽5厘米，它的面积是多少平方厘米？", 40),
 ("zh", "妈妈买了4袋苹果，每袋6个，平均分给3个孩子，每个孩子分到几个？", 8),
 ("zh", "学校有男生120人，女生比男生多30人，学校一共有多少人？", 270),
]
CODE = [  # (prompt, tests)
 ('def reverse_words(s):\n    """Return the words of s in reverse order, joined by single spaces.\n    >>> reverse_words("hello big world")\n    \'world big hello\'\n    """\n',
  'assert reverse_words("hello big world") == "world big hello"\nassert reverse_words("a") == "a"'),
 ('def count_vowels(s):\n    """Count the vowels (a, e, i, o, u, upper or lower case) in the string s.\n    >>> count_vowels("Hello World")\n    3\n    """\n',
  'assert count_vowels("Hello World") == 3\nassert count_vowels("xyz") == 0\nassert count_vowels("AEIOU") == 5'),
 ('def second_largest(nums):\n    """Return the second largest distinct value in the list nums.\n    >>> second_largest([3, 1, 4, 4, 2])\n    3\n    """\n',
  'assert second_largest([3, 1, 4, 4, 2]) == 3\nassert second_largest([10, 20]) == 10'),
 ('def is_palindrome(s):\n    """Return True if s reads the same forwards and backwards, ignoring case and non-alphanumeric characters.\n    >>> is_palindrome("A man, a plan, a canal: Panama")\n    True\n    """\n',
  'assert is_palindrome("A man, a plan, a canal: Panama") is True\nassert is_palindrome("hello") is False'),
 ('def sum_of_digits(n):\n    """Return the sum of the decimal digits of the non-negative integer n.\n    >>> sum_of_digits(1234)\n    10\n    """\n',
  'assert sum_of_digits(1234) == 10\nassert sum_of_digits(0) == 0\nassert sum_of_digits(909) == 18'),
 ('def fizzbuzz(n):\n    """Return a list of strings for 1..n: "Fizz" for multiples of 3, "Buzz" for multiples of 5,\n    "FizzBuzz" for multiples of both, otherwise the number itself.\n    >>> fizzbuzz(5)\n    [\'1\', \'2\', \'Fizz\', \'4\', \'Buzz\']\n    """\n',
  'assert fizzbuzz(5) == ["1", "2", "Fizz", "4", "Buzz"]\nassert fizzbuzz(15)[-1] == "FizzBuzz"'),
 ('def word_count(text):\n    """Return a dict mapping each lower-cased word of text (split on whitespace) to its number of occurrences.\n    >>> word_count("a B a")\n    {\'a\': 2, \'b\': 1}\n    """\n',
  'assert word_count("a B a") == {"a": 2, "b": 1}\nassert word_count("") == {}'),
 ('def flatten(lists):\n    """Flatten a list of lists by one level.\n    >>> flatten([[1, 2], [3], []])\n    [1, 2, 3]\n    """\n',
  'assert flatten([[1, 2], [3], []]) == [1, 2, 3]\nassert flatten([]) == []'),
 ('def celsius_to_fahrenheit(c):\n    """Convert a temperature from degrees Celsius to degrees Fahrenheit.\n    >>> celsius_to_fahrenheit(100)\n    212.0\n    """\n',
  'assert abs(celsius_to_fahrenheit(100) - 212) < 1e-9\nassert abs(celsius_to_fahrenheit(0) - 32) < 1e-9\nassert abs(celsius_to_fahrenheit(-40) + 40) < 1e-9'),
 ('def max_profit(prices):\n    """Given daily prices, return the largest profit from one buy followed by one later sell (0 if no profit is possible).\n    >>> max_profit([7, 1, 5, 3, 6, 4])\n    5\n    """\n',
  'assert max_profit([7, 1, 5, 3, 6, 4]) == 5\nassert max_profit([7, 6, 4, 3, 1]) == 0'),
 ('def merge_sorted(a, b):\n    """Merge two sorted lists into one sorted list.\n    >>> merge_sorted([1, 3, 5], [2, 4])\n    [1, 2, 3, 4, 5]\n    """\n',
  'assert merge_sorted([1, 3, 5], [2, 4]) == [1, 2, 3, 4, 5]\nassert merge_sorted([], [1]) == [1]'),
 ('def gcd(a, b):\n    """Return the greatest common divisor of two positive integers.\n    >>> gcd(12, 18)\n    6\n    """\n',
  'assert gcd(12, 18) == 6\nassert gcd(7, 5) == 1\nassert gcd(100, 75) == 25'),
]
OPEN_CHAT = [
 ("en", "Explain in simple terms why the Earth has seasons."),
 ("en", "Write a short story of about 100 words about a robot who learns to paint."),
 ("en", "I have never exercised. Give me a simple 3-day plan to start running."),
 ("en", "What are the pros and cons of working from home?"),
 ("en", "Translate into Chinese: The early bird catches the worm, but the second mouse gets the cheese."),
 ("en", "Summarize in one sentence: Many cities are planting more trees along their streets. Trees give shade, lower summer temperatures, absorb rainwater and make neighbourhoods nicer to walk in. However, they need regular care, and their roots can damage pavements."),
 ("en", "Write a Python function that returns the n-th Fibonacci number, and explain how it works."),
 ("en", "My friend is sad because she failed an exam. What could I say to her?"),
 ("zh", "用通俗的话解释一下为什么地球上会有四季。"),
 ("zh", "写一个大约100字的小故事，主角是一只想学飞的小猪。"),
 ("zh", "我想开始学编程，应该从哪里入手？给我一个简单的计划。"),
 ("zh", "在家办公有哪些好处和坏处？"),
 ("zh", "把这句话翻译成英文：读万卷书，不如行万里路。"),
 ("zh", "用一句话概括下面这段话：很多城市开始在街道两旁种更多的树。树木可以遮阳、降低夏天的气温、吸收雨水，还让街区更适合散步。不过，树需要定期养护，树根也可能破坏人行道。"),
 ("zh", "解释一下什么是通货膨胀，并举一个生活中的例子。"),
 ("zh", "朋友考试没考好，很难过，我该怎么安慰她？"),
]
OPEN_CONT = [("en", "The most important lesson I learned in my first job was"), ("en", "Scientists studying sleep have found that"),
             ("zh", "在一个下雨的夜晚，"), ("zh", "随着人工智能的发展，")]

def gen(seqs, n_new, sample=False):
    L = max(len(x) for x in seqs)
    ids = torch.tensor([[0] * (L - len(x)) + x for x in seqs], device="cuda")
    am = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in seqs], device="cuda")
    kw = dict(do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.1) if sample else dict(do_sample=False)
    torch.manual_seed(0)
    with torch.no_grad():
        o = m.generate(input_ids=ids, attention_mask=am, max_new_tokens=n_new, eos_token_id=[EOT, END], pad_token_id=0, **kw)
    res = []
    for r in o[:, L:].tolist():
        stop = None
        for i, t in enumerate(r):
            if t in (EOT, END): stop = "END" if t == END else "EOT"; r = r[:i]; break
        res.append((tok.decode(r), stop, len(r)))
    return res
cont_ids = lambda p: [EOT] + enc(p)
chat_ids = lambda q: [EOT, USER] + enc("\n" + q) + [ASSIST]
def has(text, answers):
    t = text.lower()
    for a in answers:
        if re.fullmatch(r"\d+", a):
            if re.search(r"(?<![\d.,])" + a + r"(?![\d])", t): return True
        elif a.lower() in t: return True
    return False
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
def nums(t): return [float(x.replace(",", "")) for x in NUM.findall(t) if x.replace(",", "").replace(".", "").lstrip("-").isdigit()]
t0 = time.time(); R = dict(ckpt=ck, cfg=CFGP, top_k=json.load(open(CFGP))["top_k"], sections={})
# 1 knowledge
kc = gen([cont_ids(p) for _, p, _, _ in KNOW], 40); kq = gen([chat_ids(q) for _, _, q, _ in KNOW], 96)
rows = []
for (lang, p, q, ans), (c, _, _), (a, st, n) in zip(KNOW, kc, kq):
    first = c.strip().split("\n")[0][:160]
    rows.append(dict(lang=lang, prompt=p, question=q, answers=ans, cont=c, cont_ok=has(first, ans), chat=a, chat_stop=st, chat_ok=has(a[:300], ans)))
R["sections"]["knowledge"] = rows; print("knowledge", round(time.time() - t0), flush=True)
# 2 reasoning
rr = gen([cont_ids(p) for _, p, _ in REASON], 40); rows = []
for (lang, p, ans), (c, _, _) in zip(REASON, rr):
    first = c.strip().split("\n")[0][:80] if lang == "en" else re.split(r"[\n。，,]", c.strip())[0][:20]
    rows.append(dict(lang=lang, prompt=p, answers=ans, out=c, ok=has(first, ans)))
R["sections"]["reasoning"] = rows
# 3 math
ar = gen([cont_ids(p) for p, _ in ARITH], 24); rows = []
for (p, v), (c, _, _) in zip(ARITH, ar):
    n = nums(c); rows.append(dict(prompt=p, want=v, out=c, ok=bool(n) and abs(n[0] - v) < 1e-6))
R["sections"]["arithmetic"] = rows
wq = gen([cont_ids(("Question: " + q + "\nAnswer:") if lang == "en" else ("问题：" + q + "\n答案：")) for lang, q, _ in WORD], 160)
wc = gen([chat_ids(q) for _, q, _ in WORD], 256); rows = []
for (lang, q, v), (c, _, _), (a, st, _) in zip(WORD, wq, wc):
    span = re.split(r"\n\s*\n|\nQuestion:|\n问题：", c)[0]; n1 = nums(span); n2 = nums(a)
    rows.append(dict(lang=lang, q=q, want=v, text=c, text_ok=bool(n1) and abs(n1[-1] - v) < 1e-6, chat=a, chat_stop=st, chat_ok=bool(n2) and abs(n2[-1] - v) < 1e-6))
R["sections"]["word_problems"] = rows; print("math", round(time.time() - t0), flush=True)
# 4 code
cg = gen([cont_ids(p) for p, _ in CODE], 256); rows = []
for (p, tests), (c, _, _) in zip(CODE, cg):
    body = []
    for ln in c.split("\n"):
        if ln.strip() and not ln.startswith((" ", "\t")): break
        body.append(ln)
    prog = p + "\n".join(body) + "\n\n" + tests + "\nprint('PASS')\n"
    with tempfile.TemporaryDirectory() as d:
        open(f"{d}/t.py", "w").write(prog)
        try:
            r = subprocess.run([sys.executable, "-I", f"{d}/t.py"], cwd=d, capture_output=True, text=True, timeout=10)
            ok, err = "PASS" in r.stdout, r.stderr.strip().split("\n")[-1][:160]
        except subprocess.TimeoutExpired:
            ok, err = False, "timeout"
    rows.append(dict(prompt=p, body="\n".join(body), ok=ok, err="" if ok else err))
R["sections"]["code"] = rows; print("code", round(time.time() - t0), flush=True)
# 5 open-ended
og = gen([chat_ids(q) for _, q in OPEN_CHAT], 300); os_ = gen([chat_ids(q) for _, q in OPEN_CHAT], 300, sample=True)
R["sections"]["open_chat"] = [dict(lang=l, q=q, greedy=g[0].strip(), greedy_stop=g[1], greedy_n=g[2], sample=s[0].strip(), sample_stop=s[1], sample_n=s[2])
                              for (l, q), g, s in zip(OPEN_CHAT, og, os_)]
cg2 = gen([cont_ids(p) for _, p in OPEN_CONT], 200); cs2 = gen([cont_ids(p) for _, p in OPEN_CONT], 200, sample=True)
R["sections"]["open_cont"] = [dict(lang=l, prompt=p, greedy=g[0], sample=s[0]) for (l, p), g, s in zip(OPEN_CONT, cg2, cs2)]
R["seconds"] = round(time.time() - t0)
S = R["sections"]; acc = lambda xs, k: f"{sum(x[k] for x in xs)}/{len(xs)}"
summ = dict(knowledge_cont_en=acc([x for x in S["knowledge"] if x["lang"] == "en"], "cont_ok"), knowledge_cont_zh=acc([x for x in S["knowledge"] if x["lang"] == "zh"], "cont_ok"),
            knowledge_chat_en=acc([x for x in S["knowledge"] if x["lang"] == "en"], "chat_ok"), knowledge_chat_zh=acc([x for x in S["knowledge"] if x["lang"] == "zh"], "chat_ok"),
            reasoning_en=acc([x for x in S["reasoning"] if x["lang"] == "en"], "ok"), reasoning_zh=acc([x for x in S["reasoning"] if x["lang"] == "zh"], "ok"),
            arithmetic=acc(S["arithmetic"], "ok"), word_text=acc(S["word_problems"], "text_ok"), word_chat=acc(S["word_problems"], "chat_ok"), code_exec=acc(S["code"], "ok"),
            open_chat_stopped=f"{sum(x['greedy_stop'] is not None for x in S['open_chat'])}/{len(S['open_chat'])}")
R["summary"] = summ
json.dump(R, open(out_json, "w"), ensure_ascii=False, indent=1)
clip = lambda s, n=500: (lambda t: t if len(t) <= n else t[:n] + " …")(s.replace("\n", " ⏎ ").strip())
mk = lambda b: "✓" if b else "✗"
L = [f"# 旗舰 base 真实能力探测（{ck.split('/')[-1]}，top-{R['top_k']}，{R['seconds']} 秒）\n", "题目全部为本次新写，不取自任何评测集。\n", "## 汇总\n", "| 项目 | 结果 |", "|---|---|"]
L += [f"| {k} | {v} |" for k, v in summ.items()]
L.append("\n## 1 知识（续写 / 聊天格式）\n")
for x in S["knowledge"]:
    L.append(f"- [{x['lang']}] 续写 {mk(x['cont_ok'])} `{x['prompt']}` → {clip(x['cont'], 120)}\n  - 聊天 {mk(x['chat_ok'])} {x['question']} → {clip(x['chat'], 200)}")
L.append("\n## 2 常识推理（续写）\n")
L += [f"- [{x['lang']}] {mk(x['ok'])} `{x['prompt']}` → {clip(x['out'], 120)}" for x in S["reasoning"]]
L.append("\n## 3 算术与应用题\n")
L += [f"- {mk(x['ok'])} `{x['prompt']}` → {clip(x['out'], 60)}（应为 {x['want']}）" for x in S["arithmetic"]]
for x in S["word_problems"]:
    L.append(f"- [{x['lang']}] {x['q']}（应为 {x['want']}）\n  - 问答文本 {mk(x['text_ok'])}：{clip(x['text'], 300)}\n  - 聊天 {mk(x['chat_ok'])}：{clip(x['chat'], 300)}")
L.append("\n## 4 代码（执行测试）\n")
for x in S["code"]:
    L.append(f"### {mk(x['ok'])} `{x['prompt'].split(chr(10))[0]}` {x['err']}\n```python\n{x['body'][:900]}\n```")
L.append("\n## 5 开放式（聊天格式：贪心 / 采样）\n")
for x in S["open_chat"]:
    L.append(f"### [{x['lang']}] {x['q']}\n- 贪心（{x['greedy_stop'] or '未停'}，{x['greedy_n']} tok）：{clip(x['greedy'], 900)}\n- 采样（{x['sample_stop'] or '未停'}，{x['sample_n']} tok）：{clip(x['sample'], 900)}\n")
L.append("\n## 6 续写（贪心 / 采样）\n")
for x in S["open_cont"]:
    L.append(f"### [{x['lang']}] {x['prompt']}\n- 贪心：{clip(x['greedy'], 700)}\n- 采样：{clip(x['sample'], 700)}\n")
open(out_md, "w").write("\n".join(L)); print("PROBE_DONE", json.dumps(summ, ensure_ascii=False), flush=True)
