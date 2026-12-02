# CLUE (clue/clue, validation split) as 0-shot log-likelihood multiple choice for lm-eval 0.4 (2026-12-02).
# iflytek is not included: its 119 labels have no names in the dataset (only numeric ids).
TNEWS = {'100': '故事', '101': '文化', '102': '娱乐', '103': '体育', '104': '财经', '106': '房产', '107': '汽车', '108': '教育',
         '109': '科技', '110': '军事', '112': '旅游', '113': '国际', '114': '股票', '115': '农业', '116': '电竞'}
TNEWS_IDS = ['100', '101', '102', '103', '104', '106', '107', '108', '109', '110', '112', '113', '114', '115', '116']
def keep_labeled(ds): return ds.filter(lambda d: d['label'] >= 0)
def afqmc_text(d): return f"句子一：{d['sentence1']}\n句子二：{d['sentence2']}\n问题：这两个句子的意思相同吗？\n回答："
def tnews_text(d): return f"新闻标题：{d['sentence']}\n这条新闻的类别是："
def tnews_choices(d): return [TNEWS[i] for i in TNEWS_IDS]
def nli_text(d): return f"{d['sentence1']}\n问题：{d['sentence2']}？对、错、还是可能？\n回答："
def wsc_text(d):
    t = d['target']; return f"{d['text']}\n问题：句中的“{t['span2_text']}”指的是“{t['span1_text']}”吗？\n回答："
def csl_text(d): return f"摘要：{d['abst']}\n关键词：{'，'.join(d['keyword'])}\n问题：这些关键词都是这篇摘要的真实关键词吗？\n回答："
def c3_text(d): return "".join(d['context']) + f"\n问题：{d['question']}\n答案："
def c3_target(d): return d['choice'].index(d['answer'])
