#!/usr/bin/env python3
"""Writes ../INVENTORY_zh.md from domain_summary.json / inventory.csv / raw scans (all local files). Numbers are computed, text is static."""
import json, csv, collections, os, re
HERE = os.path.dirname(os.path.abspath(__file__)); INV = os.path.normpath(HERE + '/..')
S = [s for s in json.load(open(INV + '/domain_summary.json')) if not s['domain'].endswith('_flagship')]
ROWS = list(csv.DictReader(open(INV + '/inventory.csv')))
ST = [s for s in S if s['w12']]
B = lambda x: f'{x / 1e9:.2f}B'
M = lambda x: f'{x / 1e6:,.0f}'

def prim(s):
    if s['status'].startswith('A'): return s['surv65_tokens']
    if s['status'].startswith('B'): return s['surv49_tokens']
    return 0

STAT_ZH = {'A': 'A 65K token 仍在', 'B': 'B 仅 49K reel（可解码重分词）', 'C': 'C 仅原始文本', 'D': 'D 无副本（需重建）'}
def stz(s): return STAT_ZH[s['status'][0]]

# ---- group totals
grp_order = ['web', 'edu', 'ref', 'book', 'math', 'code', 'qa', 'fmt', 'zh', 'chat', 'long', 'other']
GZ = {'web': 'web 网页', 'edu': 'edu 教育网页', 'ref': 'wiki/论文/百科/SE', 'book': 'books 书/教材', 'math': 'maths 数学', 'code': 'code 代码', 'qa': 'QA/推理/阅读',
      'fmt': 'eval-format 评测格式', 'zh': 'zh 中文', 'chat': 'chat 对话', 'long': 'long-docs 长文', 'other': '其他'}
byg = collections.OrderedDict((g, [0, 0, 0, 0, 0.0]) for g in grp_order)
for s in ST:
    x = byg[s['group']]; x[0] += 1; x[1] += s['tokens65'] or 0; x[2] += prim(s); x[3] += 0 if s['status'][0] in 'AB' else 1; x[4] += s['w12']
tot_built = sum(x[1] for x in byg.values()); tot_surv = sum(x[2] for x in byg.values())
lang = collections.defaultdict(lambda: [0, 0])
for s in ST:
    l = {'code': 'code', 'zh': 'zh'}.get(s['lang'], 'en'); lang[l][0] += s['tokens65'] or 0; lang[l][1] += prim(s)
# passes
def share_over(t): return sum(s['w12'] for s in ST if (s['passes400'] or 0) > t), sum(1 for s in ST if (s['passes400'] or 0) > t)

out = []
w = out.append
w('# 现有预训练数据盘点（只读）  2026-11-29')
w('')
w('范围：三台机器（新 pod、Epode pod = pod K、pod M）加共享网络盘 `/workspace` 上所有现存的预训练数据。**全程只读**，没有在任何 pod 上创建 / 修改 / 删除文件；'
  '脚本都通过 ssh stdin 运行，结果存在本地 `data500b/inventory/raw/`。逐行明细见 `inventory.csv`（每个域 × 每个位置一行，共 %d 行），脚本在 `scripts/`。' % len(ROWS))
w('')
w('## 0. 结论（先看这里）')
w('')
w('1. **旧 7B 用的 tok17（65K 词表）token 文件，现在在三台机器上都已经不存在。** `runs7b/stable3cfg/reels_v12` 的 154 个域里 153 个是断符号链接（第 154 个 nemohq40 目录里的 8 个链接也断了），'
  '`reels_mid41` 73 个域全部拿不到文件，`reels_7b65`（229 个）、`reels_1b/7b/mid/mid15/q/final/13` 也全是断链。原因（据文档推断，没有逐项核实）：链接目标 `/opt/data13…data41` 在两个旧训练 pod 上，'
  '这两个 pod 现在不在这三台机器里；pod M 上的 `/opt/data20t–41`、`keyframe-v12/reels*` 等又在 11-28 按批准的 A 组清理里删掉（见 `README.md` §5 第 5 点）。'
  '**新 pod 和 pod M 的 `/opt/keyframe-v12-20261106` 只是“骨架”（49 GB 都是脚本/权重/配置）**；Epode pod 上连这些目录都没有。')
w('2. **但文本没有丢，而且 49K 词表的 reel 还在**：旧 65K reel 本来就是从 bpe49152 reel 解码再重编码得到的（`rebuild17.py`），所以 49K reel = 可重新分词的原始文本。它们在 '
  '`/workspace/keyframe_v12_20261106/backup_podB/data13|14|16/chunk_*.tar`（共 487 GB，manifest 列出每个文件，**未读 tar**）和 `/workspace/saga_loop/old_ckpt/opt/keyframe-v12-20261106/reels/`（170 GB，pod M 11-26 快照）。'
  '另有一小批 **65K 真实文件还在**（`/workspace/kf_data27/28/30/36/39/42`、`kf_eval28/fwedu4b_w0`，合计约 9.4 GB，含 fwedu4b 的 3.9 GB），和一批原始 jsonl / parquet（Saga 的 `old_ckpt/.../data/kcpt2`、`saga_foundation_100b/raw` 等）。')
w('3. **旧 7B 栈里 154 个稳定期域在建库时（pod M 视角）共 %s 唯一 token**；现在这 154 个域里 %d 个有 65K 副本，%d 个只有 49K reel，%d 个只有原始文本，%d 个什么都没有（多数是几十 MB 的评测格式小集合，来源 builder 在，可重建；但 **nemohq40（占稳定期 15%%）已无任何副本**）。'
  % (B(tot_built), sum(1 for s in ST if s['status'][0] == 'A'), sum(1 for s in ST if s['status'][0] == 'B'), sum(1 for s in ST if s['status'][0] == 'C'), sum(1 for s in ST if s['status'][0] == 'D')))
w('4. **现存可用 token 的上限估计（不去重，含质量未筛的池子）约 %s（154 个稳定期域的主副本）+ 48B（不在稳定配比里的 49K 池）+ 约 68B（old_ckpt 里的其它 49K reel，和前者可能重叠）。** '
  '离 500B 还差很远：即使把所有池子全加起来也只有 ~270B，而且那是没经过新质量筛选、去污染、去重的数字；按质量筛过之后更少（见 §3 说明）。**最乐观也要新取 ~230B；若质量筛后可用量只有 100–150B（我的粗估，没有测），则要新取 350B 以上。**' % B(tot_surv))
w('5. **阿拉伯语：现有任何 tokenised 数据里为 0。** 唯一的阿拉伯文本是 Saga 下载的 FineWeb-2 `arb_Arab` 第一个 shard（4.84 GB parquet）和它的 632 MB jsonl 切片（约 0.29B token），都在 `/workspace/saga_loop/old_ckpt/opt/saga_loop/` 下；'
  '用 bpe65536 实测阿拉伯语 2.17 字节/token（英文 4.3，中文 3–4），**tok17 对阿拉伯语很不省**（这对 tokenizer 选型有直接影响）。')
w('6. **旧 v12 稳定期配比不能直接放大到 400B**：按 v12 的权重 × 400B ÷ 唯一 token，147/154 个域超过 1 遍，%d 个域超过 4 遍（占权重 %.0f%%），%d 个域超过 8 遍（占权重 %.0f%%）；nemohq40 要读 12.8 遍、fwedu4_27/4b_28 读 10 遍。旧配比是为 ~30B 的续训设计的。'
  % (share_over(4)[1], share_over(4)[0] * 100, share_over(8)[1], share_over(8)[0] * 100))
w('')

w('## 1. 各台机器上现在有什么')
w('')
w('| 位置 | 实况（只读核对） |')
w('|---|---|')
w('| 新 pod `/opt/keyframe-v12-20261106` | `reels_1b/7b/7b65/final/mid/mid15/q/13`、`runs7b/stable3cfg/reels_v11,v12`、`runs7b/mid41cfg/reels_mid41`：**全部是断链**（见 §5 表）。整棵树 49 GB 是代码/权重。`/opt/data*` 不存在。 |')
w('| 新 pod `/opt/saga_loop` | 真实文件只有 Saga 续训用的小集合：`reels_en500*`（合成/蒸馏，合计 ~0.6B token）、`reels_kmix3_E1/E2/E3/dry`（~0.3–0.5B 各一份，互相大量重复）、`kshards4`（2.8 GB jsonl，en500 合成文本）。`reels_kmix/kmix2` 是断链骨架。`dl/` 只剩模型。 |')
w('| pod M `/opt/keyframe-v12-20261106`、`/opt/saga_loop` | 和新 pod 内容一致（逐目录比对，只差几个空 `_spool` 目录）。`/opt/saga_loop/dl` 425 GB 几乎全是教师模型权重；`dl/fw2_*`、`pg19`、`wiki_*` 等数据目录现在只剩 1 MB 空壳。 |')
w('| pod M `/opt/saga_foundation_100b_20261126` | **别的项目的在跑任务**，只看了顶层和状态 json。`reels/` 是空的；原始 parquet 在 `/workspace/saga_foundation_100b_20261126`（见 §6）。 |')
w('| Epode pod（= pod K） | 没有任何 reels 目录。`/opt/data17/sub65`（34 个域 × 35–280 MB，2.3 GB，65K 代理子集，约 1.14B token，**真实文件**）；`/opt/epode_data2`（Note/Verse/Canto 后训练包，10 GB，非预训练）；`/opt/hf17`（评测集缓存 15 GB）。盘只剩 ~100 GB。 |')
w('| `/workspace` 网络盘（三台共享） | 大头在这里：`keyframe_v12_20261106/backup_podB`（data13/14/16 的 tar 备份 487 GB）、`saga_loop/old_ckpt/opt`（516 GB，含 49K reel 170 GB、jsonl 214 GB、dl 130 GB）、`kf_data27–42`（65K 零散真实集）、`saga_foundation_100b_20261126`（raw 516 GB）、`saga_data_v2_20261125`、`chat_data_1123` 等。 |')
w('')

w('## 2. 数据的三种存活形态与关键事实')
w('')
w('- **65K 真实 reel**（tok17，可直接用）：`kf_data39/mid39`（mid39 的 30 个 ACCEPTED 集 + `out/` 里的候选）、`kf_data30`（life29 w0+w1 共 4.09 GB = 2.04B token，law29、med30、…）、`kf_data36`（*_f36、math15_sol_f36）、`kf_data27`（rc_* 阅读集、code27_w0_1114）、`kf_data28/pg19_w0_1114`（pg19，0.2B）、`kf_data42`（mc42、med42）、`kf_eval28/fwedu4b_w0`（fwedu4b_28，**整个域 1.94B token**）、`saga_loop/backup_1126/reels_s5(+s5c)`（Saga 合成，10.5 GB，两份近似副本）。')
w('- **49K reel（bpe49152）**：`backup_podB` 的 tar（含原始 reels 和 raw15/rawlocal 原文）、`keyframe_v12_20261106/reels14mid/`（已解开，40 GB）、`reels14mid_A/B.tar`（27.7 + 29.1 GB，**只列出了开头 249 项，没读完**；开头项（fc_mmlu、flan…）与 data14 的域同名，推测是同一批，未核实）、`old_ckpt/.../keyframe-v12-20261106/reels`。'
  'token 数 = 文件字节 / 2（uint16，`kf12_reels.py` 同一格式）。**注意：这是 pre-dedup / pre-decontam 的超集**（例如 nccmath16 在 tar 里 26.6B，旧 7B 只取了前 4 个文件 = 4.08B）。')
w('- **原始文本**（与词表无关）：见 §6。')
w('')
w('## 3. 总表：按组的唯一 token（154 个稳定期域）')
w('')
w('“建库时 65K”＝`mix_v11_report.json` 的 `avail`（pod M 上 reel 字节数 ÷ 2，**删除前实测**），不是现在磁盘上的数；“现存主副本”＝上表状态 A 用 65K 真实文件的字节 ÷ 2，状态 B 用 49K reel 主成员的字节 ÷ 2，C/D 记 0。'
  '两者可以不同（nccmath16 现存 26.6B > 建库 4.1B，因为 tar 里是整池；edu_zh 现存 4.1B < 建库 11.6B，因为快照只有一部分）。')
w('')
w('| 组 | 域数 | 建库时 65K 唯一 token | 现存主副本 token | 无副本/仅文本的域数 | 稳定期权重(v12) 合计 |')
w('|---|---:|---:|---:|---:|---:|')
for g in grp_order:
    x = byg[g]
    if x[0] == 0: continue
    w(f'| {GZ[g]} | {x[0]} | {B(x[1])} | {B(x[2])} | {x[3]} | {x[4]:.3f} |')
w(f'| **合计** | **{sum(x[0] for x in byg.values())}** | **{B(tot_built)}** | **{B(tot_surv)}** | {sum(x[3] for x in byg.values())} | 1.000 |')
w('')
w('按语言（建库时 / 现存主副本）：')
w('')
w('| 语言 | 建库时 65K 唯一 token | 现存主副本 |')
w('|---|---:|---:|')
for l, nm in (('en', '英文（含英文网页、论文、数学文本、评测格式）'), ('code', '代码'), ('zh', '中文（zh_edu、edu_zh、zhwiki20、zhexam20、zhclue20）')):
    w(f'| {nm} | {B(lang[l][0])} | {B(lang[l][1])} |')
w('| 阿拉伯语 | **0** | **0**（仅原始文本 ~0.3B token 的 jsonl + 1 个 4.84 GB parquet，见 §6） |')
w('')
w('说明：')
w('- 中文另有 mid39 的 `mcq_zh_m39`（CMMLU/C-Eval 风格，0.7M token）和 `rc_c327`（C3，0.6M）；多语言 FineWeb-2（deu fra hin ind ita jpn kor por rus spa tha tur vie）只在 Saga 续训里出现过（reels_q 已删，原文 jsonl 在 old_ckpt）。')
w('- fmt 组的 93 个域合计才 4.3B token，权重 3.0%，但占了域数的 60%。其中 b17_*/b18_*/tpl_* 等是把公开 benchmark 的 **train split** 改写成评测版式的数据，已在 builder 里按条去污染（`build_bench17*.py`）；**新旗舰要不要继续用要另行决定**（我只记录）。')
w('- 唯一 token 与 500B 的关系：')
w(f'  - 旧 7B 实际吃过的 token：**~95B**（`improve_plan_1120.md` 表：xm6000b 等检查点 ~95B）再加 mid41 的 19,000 步 × 1,048,576 = **19.9B**（`mix_mid41_report.json`），合计约 115B。计数公式 `tokens(step)=1,048,576×(2×step−2512)`（两 worker 的 DiLoCo，见 `saga7b_history.json`）。**这是文档里的数，我没有重新推导。**')
w(f'  - 同一批数据的唯一 token（pod M 视角）：**{B(tot_built)}**（stable 154 域）；加 mid41 专用集（cosmo41 0.81B、tgsm41 4.25B、mc2m41 3.35B、metam41、tulum41）为 **{B(sum(s["tokens65"] or 0 for s in S if (s["w12"] or s["w41"])))}**。两个 worker 前期各读自己的一半，35,500 步以后只在 pod M 上读，所以“建库时唯一 token”按**一个 pod 的视角**；hash 分半的域（如 life29）另一半在 pod N（已不存在），所以真实的历史唯一量比这个略大（life29 的另一半今天还在 `kf_data30/w0`）。')
w('  - 旧 7B 的平均重复：约 115B 读自 ~146B 唯一 token → 总体 <1 遍，但分域差别很大（v11 报告的“累计遍数”见 §4：se16 2.2 遍、fwedu13 1.8 遍、小集合 1–1.9 遍、nccmath16 0.18 遍）。')
w(f'  - **目标 500B ÷ 现有唯一 token：154 域主副本 {B(tot_surv)}（%.0f%% of 500B）；加所有 49K 池子的上限 ~270B（54%%，未去重、未筛）。** 质量筛选后（fwedu≥3.5、dclm 前列、去重去污染）实际可用要小得多——这个比例我没有测，需要数据计划的 agent 另行估计。' % (tot_surv / 5e9))
w('')

# ---- big table
w('## 4. 域明细（权重较大的 / 体量较大的域；其余按家族合并，完整逐域逐位置见 `inventory.csv`）')
w('')
w('列：权重＝v12 稳定期 / mid41；“400B 遍数”＝v12 权重 × 400B ÷ 建库唯一 token（**估算**）；“旧遍数”＝`mix_v11_report.json` 的 total_passes（含 35,500 步以前，v11 规划值）；“mid41 遍数”＝`mix_mid41_report.json`。')
w('')
w('| 域 | 组 | 语 | 来源数据集（builder） | 建库唯一 token (M) | w 稳定 | w mid41 | 400B 遍数 | 旧遍数 | mid41 遍数 | 现存状态 | 现存量 (M) |')
w('|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|')
big = [s for s in ST if (s['tokens65'] or 0) >= 40e6 or s['w12'] >= 0.0015 or s['w41'] >= 0.003]
big += [s for s in S if (not s['w12']) and s['w41']]
seen = set(); bigf = []
for s in sorted(big, key=lambda s: -(s['w12'] or s['w41'])):
    if s['domain'] in seen: continue
    seen.add(s['domain']); bigf.append(s)
for s in bigf:
    p = lambda v, f='{:.2f}': '' if v in (None, '') else f.format(v)
    w(f"| {s['domain']} | {s['group']} | {s['lang']} | {s['source'][:95]} | {M(s['tokens65'] or 0)} | {p(s['w12'] or None, '{:.5f}')} | {p(s['w41'] or None, '{:.5f}')} | {p(s['passes400'])} | {p(s['old_passes'])} | {p(s['mid41_passes'])} | {stz(s)} | {M(prim(s)) if prim(s) else '0'} |")
w('')
rest = [s for s in ST if s['domain'] not in seen]
fam = collections.OrderedDict()
def famof(d):
    for pre, nm in (('b17c_', 'b17c_*'), ('b17_', 'b17_*'), ('b18_', 'b18_*'), ('tpl_', 'tpl_*_m39'), ('rc_', 'rc_*27')):
        if d.startswith(pre): return nm
    if d.endswith('_m39') or d.endswith('_m39b') or d.endswith('_m39c'): return '其他 *_m39*'
    if re.search(r'(19|20|22|23|29|30|36)(_f36|_v7|_v8)?$', d): return '小集合 data19–36（textbook19、wikilead19、talk20、zhexam20、drill22、med30…）'
    return '其他'
for s in rest:
    f = fam.setdefault(famof(s['domain']), dict(n=0, tok=0, w=0, a=0, d=0, names=[]))
    f['n'] += 1; f['tok'] += s['tokens65'] or 0; f['w'] += s['w12']; f['a'] += 1 if s['status'][0] in 'AB' else 0; f['d'] += 0 if s['status'][0] in 'AB' else 1; f['names'].append(s['domain'])
w('其余小集合（%d 个域）按家族合并：' % len(rest))
w('')
w('| 家族 | 域数 | 唯一 token (M) | 稳定期权重合计 | 有 65K/49K 副本 | 无副本 |')
w('|---|---:|---:|---:|---:|---:|')
for k, f in fam.items():
    w(f"| {k} | {f['n']} | {M(f['tok'])} | {f['w']:.4f} | {f['a']} | {f['d']} |")
w('')
w('这些小集合几乎全部 <50 MB，来源是公开 benchmark 的 train split 或 DeepSeek 生成并验证的小数据，builder（`build_bench17*.py`、`build19/20/22/23.py`、mid39 的 `gen39/tpl39/b3_m39`）都在 `/workspace/kf_data39/mid39/state_evalpod_1116/opt_t18_weak.tgz` 和 `records_20261128/saga_meta_20261128.tgz` 里，需要时重建。')
w('')

w('## 5. 断链、缺失与重复')
w('')
w('### 5.1 reel 目录健康度（新 pod 与 pod M 逐项一致；Epode pod 全部 MISSING_DIR）')
w('')
w('“无文件的”＝该条目下没有可读的 .u16（断链、空目录，也包括 `_decon_*.json` 之类的元数据条目，所以 `reels_en500*` 里的 4 个不是丢失的数据域）。')
w('')
w('| 目录 | 条目数 | 有真实文件的 | 全部断链/无文件的 | 说明 |')
w('|---|---:|---:|---:|---|')
c = collections.defaultdict(collections.Counter)
for l in open(INV + '/raw/reels_scan_newpod.tsv'):
    f = l.rstrip('\n').split('\t'); d = f[1].replace('/opt/keyframe-v12-20261106/', 'K/').replace('/opt/saga_loop/', 'SL/')
    c[d]['n'] += 1
    if int(f[6]) > 0: c[d]['ok'] += 1; c[d]['tok'] += int(f[9])
    else: c[d]['dead'] += 1
NOTE = {'K/reels_7b65': '7B 65K 总目录，229 个域', 'K/runs7b/stable3cfg/reels_v12': '稳定期 v12 配比的 154 域；链接指向 /opt/data13…40', 'K/runs7b/mid41cfg/reels_mid41': 'mid41 的 73 域；指向 /opt/data39/41/…',
        'SL/reels_kmix2': 'Saga 续训配比（52 个 65K 核心源 + q_*）；q_* 指向已删的 reels_q', 'SL/reels_en500c': 'Saga 合成续训集（有真实文件）', 'K/reels_7b': '旧 49K 7B 目录', 'K/reels_1b': '1B 实验', 'K/reels_q': 'Saga q 系列（已删）'}
for d in sorted(c):
    w(f"| `{d}` | {c[d]['n']} | {c[d]['ok']}（{c[d]['tok'] / 1e6:,.0f}M token） | {c[d]['dead']} | {NOTE.get(d, '')} |")
w('')
w('### 5.2 问题清单')
w('')
P = [
 '**所有 65K 主 reel 断链**：`reels_v12/*`（153）、`reels_v11/*`（153）、`reels_mid41/*`（66 个整域断 + 6 个域里的文件链接断）、`reels_7b65/*`（229）等，目标 `/opt/data13,14,16,17,19,20,22,23,26,27,28,30,36,39,40,41/...`。**不要用 `mix7b65_v12.env` 直接开训。**',
 '**`mix_mid41.py` 里写死的路径已不存在**：`R=/opt/keyframe-v12-20261106`、`MID=/opt/data39/mid39`、`D41=/opt/data41/out`、`GSMMETA=/opt/data19/split/w{0,1}/gsmmeta19`。mid39 的真实文件现在在 `/workspace/kf_data39/mid39`（路径要改）。已知的 mid41 回放 reel 断链（`pod M` 上的 `reels_mid41/*`）就是这个。',
 '**nemohq40（v12 稳定期的 15%）彻底丢失**：原始 parquet `/opt/data40/nemo_hq`（4.5 GB × 2 个 worker 的 reel）已删，`/workspace` 上没有；`saga_loop/.../kcpt2/nemo_hq_med.jsonl`（3.1 GB）是另一个更小的 Nemotron-CC 切片。需要重新下载 `nvidia/Nemotron-CC-v2.1 High-Quality`（NVIDIA Data Agreement）。',
 '**fwedu4_27、cosmo41/tgsm41/mc2m41/tulum41/metam41、edu_zh（大部分）、swallow_*（只剩 49K）、code_he、life29 的 pod-M 半份以外的东西**：65K reel 已无，只剩原始文本或 49K 快照；`mc2m41`（3.35B）、`tulum41`、`metam41` 连原始文本也没有（kf_data41/raw 里只有 cosmopedia 和 tinyGSM-MIND）。',
 '**同一批数据多处重复**：(a) 新 pod 和 pod M 的 `/opt/saga_loop/reels_*` 逐目录一致，`records_20261128` 都是 201 MB（`kshards4` 大小不同：新 pod 2.87 GB、pod M 2.57 GB，未比对内容）；(b) `reels14mid` 已解开的目录（40 GB）与 `backup_podB/data14` 的 tar、与 `reels14mid_A/B.tar` 重复；(c) `hf17`（评测集缓存 14.8 GB）以 tar 形式在 `kf_eval28`、`ev41_xfer`、`chat17_xfer`、`k_setup_1123` 四处各一份，另在三台 pod 的 `/opt/hf17`；(d) `reels_s5` 和 `reels_s5c`（各 10.5 GB）近似副本；(e) `reels_kmix3_E1/E3` 字节数完全相同（470,103,169 token）；(f) `kf_data39/out` 里的候选与 `kf_data39/mid39` 里已接受的副本重复；(g) `pes2o`：tar 里的 `rawlocal/pes2o`（42 GB）、`data16/reels/pes2o16`、saga_foundation 的 peS2o 来自同一源。',
 '**49K 与 65K 两套词表混在一起**：backup_podB 和 old_ckpt 的 reel 是 bpe49152；kf_data*/mid39 是 bpe65536。token 数不能直接相加（同一文本约差 5–10%）；换 tokenizer 后 49K reel 必须“解码→文本→重编码”（`rebuild17.py` 的 build 模式能用）。**未验证**：我没有解码抽样检查 tar 里 reel 是否完好。',
 '**tar 备份未读**：`backup_podB` 各 chunk 只靠 manifest.json 统计，没有校验 sha（manifest 里 sha256=null）；`reels14mid_A/B.tar` 只列了前 249 项就超时停止了。',
 '**tokenizer 对阿拉伯语很差**：2.17 字节/token（`raw/bytes_per_token_probe.tsv`，各取前 ~12 MB 实测）；德语 2.87、俄语 3.39、中文 3.0–4.0、英文 4.3–5.1。',
 '**质量/来源风险**：`kodcode`、`n1code`、`math_worked` 等来源在 recipe 里被禁（KodCode 聊天式代码拖低 HumanEval）；`saga_loop/.../dl/code/kodcode` 与 `kshards4/en500_code_kod` 里仍有它们的文本，别当作普通代码池用。tar 里的 `reels_cl*` 是“cleaned”变体，和同名 `reels/*` 大概率是子集，没有核对。',
 '**盘空间**：新 pod 本地盘 2.3 TB 空闲，但 `/workspace` 读很慢（tar 备份 487 GB + 快照 516 GB 要先拷再用）；Epode pod 只剩 ~100 GB；pod M 剩 ~570–600 GB。',
 '**`/opt/saga_foundation_100b_20261126` 是别人在跑的任务**（FOUNDATION_STATUS.json 在 22:51 更新）；其计数“已完成 shard 的 token”会变，我引用的是 11-28 22:51 的快照。',
]
for i, p in enumerate(P, 1): w(f'{i}. {p}')
w('')

w('## 6. 原始文本与下载缓存（任务 4）')
w('')
w('token 估算方法：parquet 无法直接换算时不估（写“—”）；jsonl 用 bytes ÷ （bpe65536 实测字节/token）：fineweb_edu 4.68、wiki_en 4.33、nemo_hq 5.10、zh_edu 4.00、wiki_zh 3.00、pg19 3.98、阿拉伯语 2.17、俄 3.39、德 2.87；其余英文按 4.4 估（±30%）。foundation 项目的 token 取其状态文件里的已完成计数。')
w('')
w('| 池子 | 位置 | 大小 | token | 语言/备注 |')
w('|---|---|---:|---:|---|')
for r in ROWS:
    if r['status'] != 'RAW_POOL': continue
    sz = int(r['bytes']) / 1e9
    tk = f"{int(r['tokens']) / 1e9:.2f}B" if r['tokens'] != '' else '—'
    w(f"| {r['domain']} | `{r['location']}` | {sz:.2f} GB | {tk} | {r['language']}；{r['note']} |")
w('')
w('pod 上的 HF 缓存：`/opt/hf_home`（Epode 194 MB，仅评测集与几个小模型）；`/opt/hf17`（三台 pod 各 14–15.5 GB：`datasets` 4.3 GB + `hub` 9.9–11 GB，主要是评测集；唯一的大训练集是 NuminaMath-CoT 3.5 GB、deepmind code_contests 3.6 GB、livecodebench 4.3 GB）；pod M `/opt/train-cache/hub` 10 GB（siglip2/flickr，视频项目）。**没有读取 token 文件 `/opt/hf_home/token`。**')
w('')
w('后训练 / chat 原始数据不属于预训练，只列位置：`/workspace/chat_data_1123`（25 GB：smoltalk、tulu-3-sft、OpenMathReasoning 等）、`saga_chat_2b_20261125/raw`（OpenCodeInstruct、Dolci、OpenMathInstruct-2、smoltalk-chinese 等 ~25 GB）、`epode_posttrain_upgrade_20261126`、`/opt/epode_data2`（Epode pod）。')
w('')

w('## 7. 其它 49K 池（不在 v12 稳定期配比里的，来自 tar manifest，token = 字节/2）')
w('')
w('| 成员（tar 内路径） | 备份 | token | 备注 |')
w('|---|---|---:|---|')
ex = [r for r in ROWS if r['location_kind'] == 'tar49_pool_not_in_stable_mix' and r['tokens']]
for r in sorted(ex, key=lambda r: -int(r['tokens']))[:24]:
    m = re.search(r'/(data\d+)/chunk_\*\.tar  \(member (\S+)\)', r['location'])
    w(f"| {m.group(2)} | {m.group(1)} | {int(r['tokens']) / 1e6:,.0f}M | {r['group']}（组为按名字的猜测） |")
w(f"| …合计（含更小的） | | {sum(int(r['tokens']) for r in ex) / 1e9:.1f}B | |")
w('')
w('`old_ckpt/.../keyframe-v12-20261106/reels`（49K，字节/2）：code 9.28B、code_doc 2.46B、edu（fineweb_edu_100bt）10.5B、edu_zh 4.1B、finepdfs_edu 15.2B、math 4.66B、opc_anneal 6.76B、q20b_en 18.8B（来源未核实）、swallow_code 2.7B、swallow_math_qa 1.4B、swallow_math_text 3.9B、wiki_en 4.8B、wiki_zh 0.7B。')
w('')

w('## 8. 方法与没有验证的东西')
w('')
w('- 物理存在性：`readlink` / `find -L -name "*.u16"`（`scripts/scan_reels_ro.sh`），一台一台 ssh 间隔 ≥1 s。网络盘只做了一次 `find /workspace -type f -size +20M`（只取元数据，后台跑了几分钟）和若干小目录 `find`，没有 `du` 全盘。')
w('- “建库时 65K token”来自删除前的报告（`mix_v11_report.json`、`mix_mid41_report.json`、`data26_record/inventory.json`、`mid39_manifest.json`、`cpt_v1_inventory.json`），**不是我重新数的**；它们在 11-28 前的清理里可对上（例如 fwedu4b_28：报告 1,944.7M，`kf_eval28/fwedu4b_w0` 20 个文件字节/2 = 1.95B，吻合；life29 报告 1,021.7M = `kf_data30/w1` 一半）。')
w('- 49K token 数是 manifest 里每个 `.u16` 的字节 ÷ 2；**没有解码验证**，也没有检查 tar 完整性。manifest 里 `chunks` 数与实际 chunk 文件数一致，但 sha256 为 null。')
w('- 域→来源数据集的对应来自 builder 的 docstring 和 `SOURCES`/`SPEC` 表，未逐域重跑。语言/组分类是按域名规则和 builder 描述手工定的。')
w('- 没有测数据质量、没有抽样阅读、没有测各池之间的重叠；“上限 ~270B”是简单相加，必然高估。')
w('- 前一次运行遗留的 `data500b/inventory/raw_*_reels.tsv`（扫描太浅，只看了一层、没跟踪断链）和 `data500b/scripts/inventory_reels_readonly.sh` 我没有删，已被 `raw/` 里的结果取代。')
open(INV + '/INVENTORY_zh.md', 'w').write('\n'.join(out) + '\n')
print('written', len(out), 'lines')
