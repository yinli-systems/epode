#!/usr/bin/env python3
"""mix_topic_audit.py: sample ~4000 docs from the frozen launch mix in
proportion to the MIX weights (chunk=share), tag each prose doc with a coarse topic by keyword counts (EN + ZH lists; multi-hit, argmax),
and count simple bias indicators (country mentions, he/she pronoun ratio). Code / maths domains are counted as such without tagging.
Coarse on purpose: proportions, not a classifier. Output: JSON + printed table."""
import glob, json, random, re, collections, numpy as np
from tokenizers import Tokenizer
R = "/opt/fd1t/reels_s1"; T = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json"); rnd = random.Random(7)
mix = dict(kv.split("=") for kv in open("/opt/pretrain_next/checks/MIX_LAUNCH.txt").read().strip().split(","))
mix = {c: float(w) for c, w in mix.items()}; tot = sum(mix.values())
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
EVERYDAY = {"food/cooking", "home/diy/how-to", "travel/places", "sports/games", "entertainment/arts", "family/lifestyle/relationships", "products/shopping/consumer tech", "health/medicine"}
COUNTRY = {"US": r"\b(united states|america|american|u\.s\.)\b", "UK": r"\b(united kingdom|britain|british|england)\b", "China": r"\b(china|chinese)\b",
           "India": r"\b(india|indian)\b", "Japan": r"\b(japan|japanese)\b", "Africa": r"\b(africa|african|nigeria|kenya)\b", "EU": r"\b(europe|european|germany|france)\b",
           "LatAm": r"\b(mexico|brazil|argentina|latin america)\b"}
def dom(c): return re.sub(r"_c\d+$", "", c)
def sample(c, n):
    parts = sorted(glob.glob(f"{R}/{c}/part-*.u16")); out = []
    for _ in range(n * 4):
        if len(out) >= n or not parts: break
        a = np.memmap(rnd.choice(parts), dtype=np.uint16, mode="r")
        if len(a) < 100000: continue
        s = rnd.randrange(0, len(a) - 60000); w = np.asarray(a[s:s + 60000]); z = np.flatnonzero(w == 0)
        if len(z) >= 2: out.append(T.decode(w[z[0] + 1:z[1]].tolist())[:6000])
    return out
N = 4000; topic = collections.Counter(); bydom = collections.defaultdict(collections.Counter); ctry = collections.Counter(); he = she = ta_m = ta_f = 0; n_en = n_zh = 0
for c, w in mix.items():
    k = max(0, round(N * w / tot)); d = dom(c)
    if k == 0: continue
    if d.startswith("code"): topic["(code)"] += k; continue
    if d.startswith("math") or d == "synth_misc": topic["(maths)"] += k; continue
    for t in sample(c, k):
        zh = len(re.findall(r"[一-鿿]", t)) > 0.2 * max(1, len(t)); lw = t.lower(); words = re.findall(r"[a-z']+", lw)
        sc = {tp: (sum(x in ks for x in words) if not zh else sum(t.count(x) for x in kz)) for tp, (ks, kz) in KW.items()}
        best = max(sc, key=sc.get); lab = best if sc[best] >= 2 else "(other/general)"
        topic[lab] += 1; bydom["zh" if zh else "en"][lab] += 1
        if zh:
            n_zh += 1; ta_m += t.count("他"); ta_f += t.count("她")
        else:
            n_en += 1; he += sum(x in ("he", "him", "his") for x in words); she += sum(x in ("she", "her", "hers") for x in words)
            for cc, rx in COUNTRY.items():
                if re.search(rx, lw): ctry[cc] += 1
n = sum(topic.values()); ev = sum(v for k, v in topic.items() if k in EVERYDAY)
res = dict(n=n, topics={k: round(100 * v / n, 1) for k, v in topic.most_common()}, everyday_share=round(100 * ev / n, 1),
           en_docs=n_en, zh_docs=n_zh, en_topics={k: round(100 * v / max(1, n_en), 1) for k, v in bydom["en"].most_common()},
           zh_topics={k: round(100 * v / max(1, n_zh), 1) for k, v in bydom["zh"].most_common()},
           country_mention_share_en={k: round(100 * v / max(1, n_en), 1) for k, v in ctry.most_common()},
           pronoun_male_to_female_en=round(he / max(1, she), 2), pronoun_male_to_female_zh=round(ta_m / max(1, ta_f), 2))
json.dump(res, open("/opt/pretrain_next/checks/mix_topic_audit.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False))
