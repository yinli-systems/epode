#!/usr/bin/env python3
"""IFEval-type training prompts from allenai/RLVR-IFeval (14,973 single-constraint prompts, the Tulu 3 IF data; no IFEval test
prompt is in it, and every item is also checked against our 13-gram decontamination index of IFEval by decon_chat.py later).
Each ground truth (open-instruct func_name + params) is mapped to the lm-eval IFEval instruction class and kwargs, so teacher
replies are verified with EXACTLY the checker IFEval scores with (lm_eval.tasks.ifeval.instructions).
Dropped: unrealistic parameters (highlights > 6, placeholders > 8, paragraphs / sections > 8, bullets > 10, keyword frequency > 5,
capital words > 20, letter frequency > 12), 'around N' word / sentence counts (lm-eval has only 'at least' / 'less than') and
validate_choice (options differ from lm-eval's fixed answers).
usage: rlvr_ifeval.py build OUT.jsonl [--max 9000] ; as a module: check(resp, spec) -> bool  (spec = {'id', 'kw'})"""
import json, random, re, sys

PQ = '/opt/chat17/data/raw/rlvr_ifeval/data/train-00000-of-00001.parquet'


def rel(q):
    q = (q or '').lower()
    return 'less than' if ('less' in q or 'fewer' in q or 'at most' in q) else 'at least' if ('least' in q or 'more' in q) else None


def to_spec(g, constraint):
    f = g['func_name']; N = g.get('N')
    if f == 'validate_lowercase': return 'change_case:english_lowercase', {}
    if f == 'validate_uppercase': return 'change_case:english_capital', {}
    if f == 'validate_frequency_capital_words':
        r = rel(g.get('quantifier')); return (None, None) if not r or N > 20 else ('change_case:capital_word_frequency', {'capital_frequency': N, 'capital_relation': r})
    if f == 'validate_repeat_prompt': return 'combination:repeat_prompt', {'prompt_to_repeat': g['original_prompt']}
    if f == 'validate_two_responses': return 'combination:two_responses', {}
    if f == 'validate_placeholders': return (None, None) if N > 8 else ('detectable_content:number_placeholders', {'num_placeholders': N})
    if f == 'verify_postscript': return 'detectable_content:postscript', {'postscript_marker': g['postscript_marker']}
    if f == 'validate_json_format': return 'detectable_format:json_format', {}
    if f == 'validate_sections': return (None, None) if N > 8 else ('detectable_format:multiple_sections', {'section_spliter': g['section_splitter'], 'num_sections': N})
    if f == 'verify_bullet_points': return (None, None) if N > 10 else ('detectable_format:number_bullet_lists', {'num_bullets': N})
    if f == 'validate_highlighted_sections': return (None, None) if N > 6 else ('detectable_format:number_highlighted_sections', {'num_highlights': N})
    if f == 'validate_title': return 'detectable_format:title', {}
    if f == 'verify_keywords': return 'keywords:existence', {'keywords': g['keyword_list']}
    if f == 'validate_forbidden_words': return 'keywords:forbidden_words', {'forbidden_words': g['forbidden_words']}
    if f == 'verify_keyword_frequency':
        r = rel(constraint) or 'at least'; return (None, None) if N > 5 else ('keywords:frequency', {'keyword': g['word'], 'frequency': N, 'relation': r})
    if f == 'verify_letter_frequency':
        r = rel(constraint) or 'at least'; return (None, None) if N > 12 else ('keywords:letter_frequency', {'letter': g['letter'], 'let_frequency': N, 'let_relation': r})
    if f == 'validate_paragraphs':
        return (None, None) if N > 8 or g['i'] > N else ('length_constraints:nth_paragraph_first_word', {'num_paragraphs': N, 'nth_paragraph': g['i'], 'first_word': g['first_word']})
    if f == 'verify_paragraph_count': return (None, None) if N > 8 else ('length_constraints:number_paragraphs', {'num_paragraphs': N})
    if f == 'verify_sentence_constraint':
        r = rel(g.get('quantifier')); return (None, None) if not r else ('length_constraints:number_sentences', {'num_sentences': N, 'relation': r})
    if f == 'validate_word_constraint':
        r = rel(g.get('quantifier')); return (None, None) if not r else ('length_constraints:number_words', {'num_words': N, 'relation': r})
    if f == 'validate_no_commas': return 'punctuation:no_comma', {}
    if f == 'validate_end': return 'startend:end_checker', {'end_phrase': g['end_phrase']}
    if f == 'validate_quotation': return 'startend:quotation', {}
    return None, None


_R = None


def check(resp, spec):
    """lm-eval's own IFEval check (strict): the instruction class built with the same kwargs, check_following(resp)"""
    global _R
    if _R is None:
        from lm_eval.tasks.ifeval import instructions_registry as _R
    ins = _R.INSTRUCTION_DICT[spec['id']](spec['id'])
    ins.build_description(**{k: v for k, v in spec['kw'].items()})
    args = ins.get_instruction_args()
    if args and 'prompt' in args:
        ins.build_description(prompt=spec.get('prompt', ''))
    return bool(resp.strip()) and ins.check_following(resp)


def build(out, mx):
    import pyarrow.parquet as pq
    rows = pq.read_table(PQ).to_pylist(); random.Random(17).shuffle(rows)
    n = 0; drop = {}
    with open(out, 'w') as f:
        for i, r in enumerate(rows):
            g = json.loads(r['ground_truth']); sid, kw = to_spec(g, r.get('constraint'))
            if not sid:
                drop[g['func_name']] = drop.get(g['func_name'], 0) + 1; continue
            user = r['messages'][0]['content']
            item = {'id': f'rlvr-{i:05d}', 'src': 'rlvr_ifeval', 'lang': 'en',
                    'turns': [{'user': user, 'cons': [['ifeval', {'id': sid, 'kw': kw, 'prompt': user}]]}]}
            f.write(json.dumps(item, ensure_ascii=False) + '\n'); n += 1
            if n >= mx: break
    print('RLVR_BUILD', n, 'items; dropped', drop)


if __name__ == '__main__':
    if sys.argv[1] == 'build':
        build(sys.argv[2], int(sys.argv[sys.argv.index('--max') + 1]) if '--max' in sys.argv else 9000)
