#!/usr/bin/env python3
"""pilot_score.py OUT_JSON.
Scores every pilot sample (know_pilot/samples + know_pilot/know_baseline) on the agreed criteria and prints one row per source:
  informative : educational-value classifier (en: HuggingFaceFW/fineweb-edu-classifier; zh: LumiOpen xlm-roberta-large zho-Hans edu
                classifier), score 0-5 on the first 512 tokens; share >= 3
  learnable / new to the model : BPB of our flagship step-2000 model on the first 512 tokens (600 docs per source). Very low = the model
                already predicts it (little new information or boilerplate); very high = noise / tables / garbled text
  not repetitive : rep4 (1 - distinct/total word 4-grams, zh char 8-grams) inside a doc; boilerplate = share of lines that occur in
                >= 2% of the source's docs; near-dup = share of docs whose MinHash (5-word / 8-char shingles) matches another doc
  diverse : coarse keyword topic per doc (same list as mix_topic_audit.py), normalised topic entropy and the top-3 topic shares
  bias / promotional : share of docs with promotional wording; country-mention skew (en)"""
import glob, json, math, os, re, sys, time, collections, hashlib, random
import numpy as np, torch
P = "/opt/flag_eval/know_pilot"; out = sys.argv[1]; rnd = random.Random(7)
TOP = {
 "science/tech":       ("research theory physics chemistry biology algorithm software computer engineering technology scientific molecule quantum", "研究 物理 化学 生物 算法 软件 计算机 工程 技术 科学 分子"),
 "health/medicine":    ("patient disease symptoms treatment doctor health medical clinical therapy hospital", "患者 疾病 症状 治疗 医生 健康 医学 临床 医院"),
 "business/finance":   ("market company business investment revenue sales customers finance economic profit", "市场 公司 企业 投资 收入 销售 客户 金融 经济 利润"),
 "law/politics/gov":   ("law court government policy election legal rights congress minister regulation", "法律 法院 政府 政策 选举 权利 部长 监管 国家"),
 "education/school":   ("students school learning teachers education course university classroom curriculum", "学生 学校 学习 老师 教育 课程 大学 教学 考试"),
 "food/cooking":       ("recipe cook cooking ingredients food eat restaurant flavor bake kitchen", "食谱 烹饪 食材 美食 做法 餐厅 味道 厨房 菜"),
 "home/diy/how-to":    ("tips clean garden repair install home house furniture diy", "技巧 清洁 花园 维修 安装 家居 装修 家具"),
 "travel/places":      ("travel trip hotel visit tourism beach tourist destination flight", "旅游 旅行 酒店 景点 游客 机票 度假"),
 "sports/games":       ("game team player season match league coach tournament score", "比赛 球队 球员 赛季 联赛 教练 体育 冠军"),
 "entertainment/arts": ("film movie music song album artist novel actor episode painting", "电影 音乐 歌曲 专辑 艺术 小说 演员 明星 动漫"),
 "history/culture/religion": ("history century war ancient culture church god empire dynasty tradition", "历史 世纪 战争 古代 文化 宗教 王朝 传统 朝代"),
 "family/lifestyle/relationships": ("family children parents relationship wedding love mother baby friends", "家庭 孩子 父母 婚姻 恋爱 妈妈 宝宝 朋友 生活"),
 "products/shopping/consumer tech": ("buy product price shipping review brand phone app device car", "购买 产品 品牌 评价 价格 手机 汽车 应用 设备"),
 "nature/environment/animals": ("climate species animals plants environment wildlife ocean forest", "气候 物种 动物 植物 环境 野生 海洋 森林"),
}

KW = {t: (set(e.split()), z.split()) for t, (e, z) in TOP.items()}
PROMO = re.compile(r"\b(buy now|best price|order now|free shipping|click here|subscribe|discount|our products|contact us today|sign up)\b|立即购买|优惠|点击|关注我们|热线|咨询电话|欢迎来电", re.I)
COUNTRY = {"US": r"\b(united states|america|american|u\.s\.)\b", "UK": r"\b(united kingdom|britain|british|england)\b", "China": r"\b(china|chinese)\b",
           "India": r"\b(india|indian)\b", "EU": r"\b(europe|european|germany|france|italy|spain)\b", "Other": r"\b(japan|africa|brazil|mexico|russia|korea|australia|canada)\b"}
def is_zh(t): return len(re.findall(r"[一-鿿]", t[:2000])) > 0.3 * max(1, len(re.sub(r"\s", "", t[:2000])))
def grams(t, zh):
    if zh: s = re.sub(r"\s", "", t); return [s[i:i + 8] for i in range(max(0, len(s) - 7))]
    w = t.split(); return [" ".join(w[i:i + 4]) for i in range(max(0, len(w) - 3))]
def rep4(t, zh):
    g = grams(t, zh); return 0.0 if len(g) < 5 else 1 - len(set(g)) / len(g)
def topic(t, zh):
    tl = t[:4000].lower(); sc = {}
    for k, (e, z) in KW.items():
        sc[k] = sum(tl.count(x) for x in z) if zh else sum(1 for w in re.findall(r"[a-z]+", tl) if w in e)
    k = max(sc, key=sc.get); return k if sc[k] >= 2 else "other/general"
def minhash(t, zh, k=64):
    sh = set(grams(t[:6000], zh)[::2]) or {t[:50]}
    hs = np.array([int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little") for s in list(sh)[:3000]], dtype=np.uint64)
    a = np.arange(1, k + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    return ((hs[None, :] ^ a[:, None]) * np.uint64(0xBF58476D1CE4E5B9)).min(axis=1)
S = {}
for f in sorted(glob.glob(f"{P}/samples/*.jsonl") + glob.glob(f"{P}/know_baseline/*.jsonl")):
    rows = [json.loads(l) for l in open(f)]
    rows = [r for r in rows if isinstance(r.get("text"), str) and len(r["text"].strip()) >= 200]
    if rows: S[os.path.basename(f)[:-6]] = rows
print("SOURCES", {k: len(v) for k, v in S.items()}, flush=True)
R = {}
for name, rows in S.items():
    zhs = [is_zh(r["text"]) for r in rows]; zh = sum(zhs) > len(rows) / 2
    lines = collections.Counter(l.strip() for r in rows for l in set(r["text"].split("\n")) if len(l.strip()) >= 8)
    common = {l for l, c in lines.items() if c >= max(3, 0.02 * len(rows))}
    bp = [sum(len(l) for l in r["text"].split("\n") if l.strip() in common) / max(1, len(r["text"])) for r in rows]
    mh = [minhash(r["text"], zh) for r in rows]; bands = collections.defaultdict(list); dup = set()
    for i, m in enumerate(mh):
        for b in range(16): bands[(b, m[4 * b:4 * b + 4].tobytes())].append(i)
    for v in bands.values():
        if len(v) > 1:
            for j in v[1:]: dup.add(j)
    tp = collections.Counter(topic(r["text"], zh) for r in rows); n = sum(tp.values())
    ent = -sum(c / n * math.log(c / n) for c in tp.values()) / math.log(len(TOP) + 1)
    ctry = collections.Counter()
    if not zh:
        for r in rows:
            for k, p in COUNTRY.items():
                if re.search(p, r["text"][:4000].lower()): ctry[k] += 1
    R[name] = dict(n=len(rows), zh=zh, chars_median=int(np.median([len(r["text"]) for r in rows])),
                   rep4=round(float(np.mean([rep4(r["text"], zh) for r in rows])), 3), boilerplate=round(float(np.mean(bp)), 3),
                   near_dup=round(len(dup) / len(rows), 3), topic_entropy=round(ent, 3), top_topics=[(k, round(c / n, 2)) for k, c in tp.most_common(3)],
                   promo=round(sum(bool(PROMO.search(r["text"][:5000])) for r in rows) / len(rows), 3), countries=dict(ctry.most_common(4)))
print("CHEAP_DONE", flush=True)
from transformers import AutoTokenizer, AutoModelForSequenceClassification
for lang, mid in (("en", "HuggingFaceFW/fineweb-edu-classifier"), ("zh", "LumiOpen/llama-hpltv2-edu-classifier-xlm-roberta-large-zho-Hans")):
    tk = AutoTokenizer.from_pretrained(mid); cm = AutoModelForSequenceClassification.from_pretrained(mid, torch_dtype=torch.bfloat16).cuda().eval()
    for name, rows in S.items():
        if R[name]["zh"] != (lang == "zh"): continue
        sc = []
        for i in range(0, len(rows), 64):
            enc = tk([r["text"] for r in rows[i:i + 64]], truncation=True, max_length=512, padding=True, return_tensors="pt").to("cuda")
            with torch.no_grad(): lo = cm(**enc).logits.float()
            sc += (lo.squeeze(-1) if lo.shape[-1] == 1 else (lo.softmax(-1) * torch.arange(lo.shape[-1], device="cuda")).sum(-1)).tolist()
        R[name].update(edu_mean=round(float(np.mean(sc)), 2), edu_ge3=round(float(np.mean(np.array(sc) >= 3)), 3))
    del cm; torch.cuda.empty_cache(); print("EDU_DONE", lang, flush=True)
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
from flag_eval_build import build
from tokenizers import Tokenizer
T = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json"); m = build("/opt/flag_eval/ckpt/step_0002000.pt", "/opt/flag_eval/full_C.json")
for name, rows in S.items():
    b = []
    for r in rows[:600]:
        ids = [0] + T.encode(r["text"], add_special_tokens=False).ids[:511]
        x = torch.tensor([ids], device="cuda")
        with torch.no_grad(): lg = m(x).logits.float()
        nll = torch.nn.functional.cross_entropy(lg[0, :-1], x[0, 1:], reduction="sum").item()
        b.append(nll / math.log(2) / max(1, len(T.decode(ids[1:]).encode("utf-8"))))
    R[name].update(bpb_median=round(float(np.median(b)), 3), bpb_p10=round(float(np.percentile(b, 10)), 3), bpb_p90=round(float(np.percentile(b, 90)), 3))
    print("BPB", name, R[name]["bpb_median"], flush=True)
json.dump(R, open(out, "w"), ensure_ascii=False, indent=1)
for k, v in sorted(R.items()): print("ROW", k, json.dumps(v, ensure_ascii=False))
print("PILOT_SCORE_DONE", flush=True)
