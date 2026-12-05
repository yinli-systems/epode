"""Add every other eval-pod benchmark to /opt/peer_eval/run_model.py.
Usage on the peer-eval pod: python3 patch_extras.py /opt/peer_eval/run_model.py"""
import sys

p = sys.argv[1]
s = open(p).read()
assert 'epodecode_hv0' not in s, 'already patched'
old = '''          ("cmmlu_cloze5", ["cmmlu_cloze"], 5), ("epodecode0", ["epodecode_easy", "epodecode_medium"], 0)]'''
new = '''          ("cmmlu_cloze5", ["cmmlu_cloze"], 5), ("epodecode0", ["epodecode_easy", "epodecode_medium"], 0),
          # extras = everything else run on the eval pod (same task files): EpodeCode hard+vhard, Epode Capability Bench full
          # (1,997 math 3-shot + 999 code 1-shot base format), GPQA / SuperGPQA (3 views), BLiMP, LAMBADA, ANLI, AGIEval logic,
          # MMLU-Pro letters + cloze, BBH direct 3-shot and CoT 3-shot
          ("epodecode_hv0", ["epodecode_hard", "epodecode_vhard"], 0),
          ("epbf_math0", [f"epbf_math_L{i}" for i in range(1, 7)], 0), ("epbf_code0", [f"epbf_code2_L{i}" for i in range(1, 7)], 0),
          ("gpqa0", ["gpqa_diamond_letter0", "gpqa_diamond_letter5", "gpqa_diamond_cloze0", "gpqa_main_letter0", "gpqa_main_letter5", "gpqa_main_cloze0"], 0),
          ("supergpqa0", ["supergpqa3k_letter0", "supergpqa3k_letter5", "supergpqa3k_cloze0"], 0),
          ("lblimp0", ["lblimp"], 0), ("lambada0", ["llambada"], 0), ("ranli0", ["ranli"], 0), ("ragi_logic0", ["ragi_logic"], 0),
          ("mmlupro5", ["lmmlu_pro"], 5), ("mmluproc5", ["lmmlu_pro_cloze"], 5), ("rbbh_fs3", ["rbbh_fs"], 3), ("rbbh_cot3", ["rbbh_cot"], 3)]'''
assert old in s
s = s.replace(old, new)
old2 = 'tm = TaskManager(include_path="/opt/flag_eval/lm_tasks")'
assert old2 in s
s = s.replace(old2, 'tm = TaskManager(include_path=["/opt/flag_eval/lm_tasks", "/opt/flag_eval/gpqa_local/lm_tasks", "/opt/flag_eval/epodebench_full/lm_tasks"])')
open(p, 'w').write(s)
print('patched extras')
