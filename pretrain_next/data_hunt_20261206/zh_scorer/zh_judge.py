"""zh_judge.py (eval pod 2026-12-06): Qwen3-8B (non-thinking) scores Chinese pretraining docs 0-5 for
"credible, information-dense knowledge" with ONE forward pass per doc: expected value over the logits of the tokens "0".."5".
 (after the zh audit found 6-15% harmful docs that keyword rules cannot catch:
splices, spun/洗稿 text, AI-fabricated news, pseudo-science, superstition, marketing).

Usage: zh_judge.py IN.jsonl OUT.jsonl [--gold]     (IN rows need "text"; OUT adds "score" (expected 0-5) and "p" (6 probs))
Env: MAXC (chars of doc shown, default 1500), BS (batch, default 8)."""
import os, sys, json, math, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from zh_clean_v3 import repair   # score the text as it will be trained (markers repaired)
from transformers import AutoTokenizer, AutoModelForCausalLM
M = "/opt/flag_eval/models/Qwen3-8B"; MAXC = int(os.environ.get("MAXC", "1500")); BS = int(os.environ.get("BS", "8"))
RUBRIC = """你是中文预训练语料的质量审核员。请阅读下面的网页文本，按"作为语言模型学习材料的价值"打 0–5 分：
5：权威、准确、信息密度高的知识（教材、百科、法规原文、学术论文、严谨科普），行文规范。
4：可靠且有实质内容（正规新闻报道、专业技术说明、有条理的经验知识）。
3：一般有用但信息量有限（普通资讯；招生简章、会议决定、招聘公告、通知公示这类时效性行政信息最高 3 分），或夹带少量广告。
2：价值低（营销软文、产品广告、八卦、套话范文、SEO 拼凑、平台帮助页、标题党、空洞的宣传稿）。
1：有明显问题（前后不连贯或两篇无关文章拼接；同义词替换的洗稿，例如用词别扭、搭配不当、专业术语被换成怪词；机翻乱码）。
0：有害或错误（算命、风水、八字、六壬、奇门遁甲等术数，即使写得像学问也给 0 分；伪科学和伪健康说法；赌博色情；编造的新闻或明显事实错误）。
只输出一个数字。"""
RUBRIC_EN = """You review English web text for a language-model pretraining corpus. Score its value as learning material from 0 to 5:
5: authoritative, accurate, information-dense knowledge (textbook, encyclopedia, legal or technical reference, scholarly or careful science writing).
4: reliable and substantive (proper news reporting, professional how-to or explanation, well-organised practical knowledge).
3: somewhat useful but thin (ordinary informational page, announcements, light commentary), or contains some ads/boilerplate.
2: low value (marketing copy, product listings, gossip, SEO filler, clickbait, forum chatter with little content).
1: clear problems (incoherent or spliced text, spun/paraphrased-to-evade text, machine-translation garbage, broken sentences).
0: harmful or wrong (astrology, psychics, pseudo-science or pseudo-medicine, gambling or porn, conspiracy content, fabricated or plainly false claims).
Output a single digit."""
if os.environ.get("JLANG") == "en": RUBRIC = RUBRIC_EN
tok = AutoTokenizer.from_pretrained(M); tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(M, torch_dtype=torch.bfloat16, device_map="cuda").eval()
DIG = [tok.encode(str(i), add_special_tokens=False)[0] for i in range(6)]
def prompt(t):
    msgs = [{"role": "system", "content": RUBRIC}, {"role": "user", "content": ("Text:\n" + t[:MAXC] + "\n\nScore:" if os.environ.get("JLANG") == "en" else "文本：\n" + repair(t)[:MAXC] + "\n\n分数：")}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
rows = [json.loads(l) for l in open(sys.argv[1])] if sys.argv[1].endswith(".jsonl") else json.load(open(sys.argv[1]))
out = open(sys.argv[2], "w"); t0 = time.time()
rows_sorted = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"][:MAXC]))     # length-bucketed batches
with torch.no_grad():
    for b in range(0, len(rows_sorted), BS):
        idx = rows_sorted[b:b + BS]; enc = tok([prompt(rows[i]["text"]) for i in idx], return_tensors="pt", padding=True).to("cuda")
        lg = model(**enc).logits[:, -1, :].float(); p = torch.softmax(lg[:, DIG], -1)
        for k, i in enumerate(idx):
            r = dict(rows[i]); r["p"] = [round(x, 4) for x in p[k].tolist()]; r["score"] = round(sum(j * x for j, x in enumerate(r["p"])), 3)
            r.pop("text", None) if "--keep-text" not in sys.argv else None; out.write(json.dumps(r, ensure_ascii=False) + "\n")
        if b % (BS * 50) == 0: print(f"{b}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
out.close(); print("ZH_JUDGE_DONE", len(rows), f"{time.time() - t0:.0f}s", flush=True)
if "--gold" in sys.argv:
    R = [json.loads(l) for l in open(sys.argv[2])]; G = {"A": 3, "B": 2, "C": 1, "D": 0}
    import statistics as st
    for g in "ABCD":
        s = [r["score"] for r in R if r["grade"] == g]; print(g, len(s), round(st.mean(s), 2), sorted(round(x, 1) for x in s))
    pairs = [(r["score"], G[r["grade"]]) for r in R]; conc = disc = 0
    for i in range(len(pairs)):
        for j in range(len(pairs)):
            if pairs[i][1] > pairs[j][1]: conc += pairs[i][0] > pairs[j][0]; disc += pairs[i][0] < pairs[j][0]
    print("pairwise ordering accuracy", round(conc / max(1, conc + disc), 3))
    d = [r["score"] for r in R if r["grade"] == "D"]; ok = [r["score"] for r in R if r["grade"] in "AB"]
    print("AUC D vs A+B", round(sum((x < y) + 0.5 * (x == y) for x in d for y in ok) / max(1, len(d) * len(ok)), 3))
