#!/usr/bin/env python3
"""Verifiable-constraint checker for on-policy DPO data (Saga Chat, 2026-11-22).
Ground truth = [{'instruction_id': [...], 'kwargs': [...]}] as in allenai/IF_multi_constraints_upto5 (IFTrain + IFEval ids).
Ids that exist in lm-eval's IFEval registry are checked with lm-eval's own classes (EXACTLY what IFEval scores, strict); the
other IFTrain ids with open-instruct's IFEvalG (copied to /opt/saga_chat/data/raw/oi/open_instruct/IFEvalG, ODC-BY data, Apache code).
check(resp, gt, prompt) -> list[bool]   (one per instruction; an instruction that raises counts as False)"""
import ast, json, sys
sys.path.insert(0, '/opt/saga_chat/data/raw/oi')
from langdetect import DetectorFactory
DetectorFactory.seed = 0  # lm-eval's english_capital / lowercase / language checks call langdetect (random unless seeded)
from lm_eval.tasks.ifeval import instructions_registry as LMR
from open_instruct.IFEvalG import instructions_registry as IGR


def _clean(kw):
    return {k: v for k, v in (kw or {}).items() if v is not None}


def check(resp, gt, prompt):
    if isinstance(gt, str):
        gt = ast.literal_eval(gt)
    g = gt[0] if isinstance(gt, list) else gt
    out = []
    for iid, kw in zip(g['instruction_id'], g['kwargs']):
        reg = LMR.INSTRUCTION_DICT if iid in LMR.INSTRUCTION_DICT else IGR.INSTRUCTION_DICT
        try:
            inst = reg[iid](iid)
            kw = _clean(kw)
            inst.build_description(**kw)
            args = inst.get_instruction_args()
            if args and 'prompt' in args:
                inst.build_description(prompt=prompt)
            out.append(bool(resp.strip()) and bool(inst.check_following(resp)))
        except Exception:
            out.append(False)
    return out


if __name__ == '__main__':
    # self-test on hand-made cases
    tests = [
        ('hello world. all lowercase here.', [{'instruction_id': ['change_case:english_lowercase'], 'kwargs': [None]}], 'x', [True]),
        ('Hello World', [{'instruction_id': ['change_case:english_lowercase'], 'kwargs': [None]}], 'x', [False]),
        ('<<My Title>>\nbody', [{'instruction_id': ['detectable_format:title'], 'kwargs': [None]}], 'x', [True]),
        ('no title here', [{'instruction_id': ['detectable_format:title'], 'kwargs': [None]}], 'x', [False]),
        ('Answer one\n******\nAnswer two', [{'instruction_id': ['combination:two_responses'], 'kwargs': [None]}], 'x', [True]),
        ('********\n\n********', [{'instruction_id': ['combination:two_responses'], 'kwargs': [None]}], 'x', [False]),
        ('This is it. The end brief', [{'instruction_id': ['last_word:last_word_answer'], 'kwargs': [{'last_word': 'brief'}]}], 'x', [True]),
        ('This is it. The end now', [{'instruction_id': ['last_word:last_word_answer'], 'kwargs': [{'last_word': 'brief'}]}], 'x', [False]),
        ('a, b', [{'instruction_id': ['punctuation:no_comma'], 'kwargs': [None]}], 'x', [False]),
        ('a b', [{'instruction_id': ['punctuation:no_comma'], 'kwargs': [None]}], 'x', [True]),
    ]
    bad = 0
    for r, g, p, exp in tests:
        got = check(r, g, p); ok = got == exp; bad += not ok
        print('OK ' if ok else 'BAD', g[0]['instruction_id'], got, exp)
    print('IFG_SELFTEST', 'PASS' if not bad else f'FAIL {bad}')
