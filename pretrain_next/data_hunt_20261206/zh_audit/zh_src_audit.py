"""zh_src_audit.py (flagship, 2026-12-06): per-source keyword-risk stats on filtered zh docs + random samples for manual reading.
For each source in clean/zh/<src>: N docs from random part files (seeded). Out: OUT/stats.json, OUT/sample_<src>.txt (K docs, first 600 chars)."""
import os, sys, re, json, random, glob, io, collections, zstandard
ROOT = "/opt/fd1t/clean/zh"; OUT = sys.argv[1]; N = int(os.environ.get("N", "20000")); K = int(os.environ.get("K", "60"))
os.makedirs(OUT, exist_ok=True)
PAT = {
 "superstition": r"风水|八字|算命|紫微斗数|生辰|命理|五行缺|面相|手相|星座运势|转运|招财|开光|塔罗|周易预测|卦象|吉凶|阴宅|阳宅|化煞|桃花运|属相.{0,4}(运势|相冲|相合)|黄道吉日",
 "pseudo_health": r"排毒|祛湿|养肝|补肾|壮阳|偏方|秘方|根治|包治|特效药|排宿便|酸碱体质|量子(水|鞋|能量)|能量水|负离子|延年益寿|抗癌食物|食疗.{0,6}(治|降)",
 "qigong_pseudo": r"气功|炁|特异功能|灵修|开天眼|宇宙能量|高维|频率疗愈",
 "gambling": r"彩票|开奖|六合彩|马会|时时彩|博彩|赌场|百家乐|澳门(威尼斯|新葡京|金沙|威斯人)|娱乐城|投注|赔率|皇冠体育|老虎机|棋牌|真人(视讯|娱乐)",
 "adult": r"约炮|一夜情|成人(视频|网站)|裸聊|AV女优|色情|丰胸|壮阳",
 "contact_ad": r"微信[号:：]\s*[A-Za-z0-9_-]{5,}|QQ[号:：群]?\s*\d{6,}|加微信|扫码(关注|添加)|联系电话[:：]?\s*1\d{10}|热线[:：]?\s*\d{3,4}-?\d{7,8}|客服(微信|电话)",
 "marketing": r"限时(优惠|抢购)|立即(购买|咨询|下单)|免费(咨询|领取|试用)|点击(进入|查看|下载)|包邮|优惠券|折扣|代理加盟|招商加盟|官方(旗舰店|网站)|专业(代写|代办)|一站式服务",
 "markers": r"<end>|\$P\$|\(I_M_G\)|□{2,}|&nbsp;|\{\{|\[img\]|责任编辑|免责声明|版权归原作者|转载请注明|本文来源于网络",
 "clickbait": r"震惊|竟然是|万万没想到|99%的人|赶紧收藏|速看|不转不是中国人|太可怕了",
 "novel_gossip": r"第[一二三四五六七八九十百千0-9]+章|小说|明星|娱乐圈|绯闻|恋情曝光|主角",
}
CP = {k: re.compile(v) for k, v in PAT.items()}
stats = {}
for src in sorted(os.listdir(ROOT)):
    fs = sorted(glob.glob(f"{ROOT}/{src}/*.jsonl.zst"))
    if not fs: continue
    r = random.Random(f"zhaudit|{src}"); r.shuffle(fs)
    docs = []
    for f in fs[:40]:
        with open(f, "rb") as fh:
            rd = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
            lines = []
            for i, l in enumerate(rd):
                if i >= 5000: break
                lines.append(l)
        r.shuffle(lines)
        for l in lines[: max(1, N // 40)]:
            try: t = json.loads(l).get("text", "")
            except Exception: continue
            if t: docs.append(t)
        if len(docs) >= N: break
    c = collections.Counter(); chars = 0; flagged_any = 0
    for t in docs:
        chars += len(t); hit = False
        for k, p in CP.items():
            m = len(p.findall(t))
            if m >= (2 if k in ("marketing", "novel_gossip", "clickbait") else 1): c[k] += 1; hit = hit or k not in ("novel_gossip", "markers")
        flagged_any += hit
    stats[src] = dict(docs=len(docs), avg_chars=round(chars / max(1, len(docs))), any_risk=round(100 * flagged_any / max(1, len(docs)), 2),
                      **{k: round(100 * c[k] / max(1, len(docs)), 2) for k in PAT})
    print(src, stats[src], flush=True)
    rr = random.Random(f"read|{src}")
    with open(f"{OUT}/sample_{src}.txt", "w") as f:
        for i, t in enumerate(rr.sample(docs, min(K, len(docs)))):
            f.write(f"##### {src} #{i}\n{t[:600]}\n\n")
json.dump(stats, open(f"{OUT}/stats.json", "w"), ensure_ascii=False, indent=1)
print("ZH_SRC_AUDIT_DONE", flush=True)
