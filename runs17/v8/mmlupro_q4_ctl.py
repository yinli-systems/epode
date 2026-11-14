"""Control for leaderboard_mmlu_pro_q4: item count, all 14 categories present in proportion, and the full prompt
(few-shot context + question) identical to the full leaderboard_mmlu_pro task's for the same test questions."""
import collections
from lm_eval.tasks import TaskManager, get_task_dict
tm = TaskManager(include_path='/opt/keyframe-v12-20261106/evals17/tasks')
td = get_task_dict(['leaderboard_mmlu_pro', 'leaderboard_mmlu_pro_q4'], tm)
full, q4 = td['leaderboard_mmlu_pro'], td['leaderboard_mmlu_pro_q4']
fd, qd = list(full.test_docs()), list(q4.test_docs())
cf, cq = collections.Counter(d['category'] for d in fd), collections.Counter(d['category'] for d in qd)
print('CTL items', len(fd), len(qd), 'share', round(len(qd) / len(fd), 3), 'categories', len(cf), len(cq))
print('CTL per-category share', {k: round(cq[k] / cf[k], 2) for k in sorted(cf)})
byid = {d['question_id']: d for d in fd}; same = 0; n = 0
for d in qd[:: max(1, len(qd) // 25)]:
    a = full.fewshot_context(byid[d['question_id']], num_fewshot=5); b = q4.fewshot_context(d, num_fewshot=5); n += 1; same += a == b
print('CTL prompts identical', same, 'of', n)
print('MMLUPRO_Q4_CTL', 'ok' if same == n and len(cq) == len(cf) and 0.2 < len(qd) / len(fd) < 0.3 else 'FAILED')
