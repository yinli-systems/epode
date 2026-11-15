"""meta39: per-set metadata for /workspace/kf_data39/mid39/MANIFEST.json (status, block, source, licence, verification,
reader result, reason).  Numbers (docs, tokens, md5, decon removals) are filled from the build stats by assemble39.py."""
OUT = '/workspace/kf_data39/out'
D36 = '/workspace/kf_data36'
A, P, S, R = 'ACCEPTED', 'PAUSED', 'SUPERSEDED', 'REJECTED'
LM = 'lm-eval 0.4.13 task object renders the exact item (tpl39 check 24/24)'
M = {}
def add(name, status, block, source, licence, verify, reader='', reason='', root=OUT, section=''):
    M[name] = dict(name=name, status=status, block=block, source=source, licence=licence, verification=verify,
                   reader_check=reader, reason=reason, root=root, report_section=section)
# ---- block 1: exam knowledge (generated, blind-verified) ----
for n, lay in (('mcq_en_m39', 'MMLU 4-option (exact lm-eval header 60%, alternative layouts + explanations 40%)'),
               ('mcq_pro_m39', 'MMLU-Pro 10-option (exact leaderboard_mmlu_pro layout 60%, CoT / alternative 40%)'),
               ('mcq_zh_m39', 'CMMLU / C-Eval 4-option (both headers half each, exact 60%)')):
    add(n, A, '1 exam knowledge', f'DeepSeek-chat generated from FineWeb-Edu 4+ passages / subject topics; {lay}',
        'generated text (DeepSeek output terms: permitted for training; FineWeb-Edu ODC-BY passages)',
        'options shuffled, DeepSeek answers blind (letter only); kept iff it picks the key: 29,403 of 30,227 agreed; letters uniform',
        {'mcq_en_m39': '0/65 wrong, 1 ambiguous', 'mcq_pro_m39': '0/62 wrong, 1 ambiguous',
         'mcq_zh_m39': '2/54 wrong keys + 1 ambiguous (5.6%); decision: keep, ONE pass, small share'}[n], section='3.1')
# ---- block 2: benchmark-exact templates from TRAIN splits ----
T = {'tpl_hellaswag_m39': ('Rowan/hellaswag train', 'MIT', 'no label filter (gold endings)', '0 wrong of ~50; 2 garbled source items'),
     'tpl_winogrande_m39': ('allenai/winogrande train_xl', 'CC-BY-4.0', 'no label filter', '~1/68 incoherent'),
     'tpl_piqa_m39': ('ybisk/piqa train', 'AFL-3.0', 'no label filter', '2/48 (4.2%)'),
     'tpl_arc_easy_m39': ('allenai/ai2_arc ARC-Easy train', 'CC-BY-SA-4.0', 'DeepSeek blind agree', '0/46'),
     'tpl_arc_challenge_m39': ('allenai/ai2_arc ARC-Challenge train', 'CC-BY-SA-4.0', 'DeepSeek blind agree', 'not read (393 docs; same pipeline as ARC-Easy)'),
     'tpl_openbookqa_m39': ('allenai/openbookqa main train', 'Apache-2.0', 'DeepSeek blind agree; 27 OBQA-test near-duplicates removed (OBQA train included)', '~7/57 odd or garbled gold items (OBQA source style); kept on purpose at a small share'),
     'tpl_boolq_m39': ('google/boolq train', 'CC-BY-SA-3.0', 'DeepSeek blind agree; yes/no exactly 50/50', '0/41 contradicted'),
     'tpl_sciq_m39': ('allenai/sciq train', 'CC-BY-NC-3.0', 'DeepSeek blind agree', '0/57'),
     'tpl_commonsense_qa_m39b': ('tau/commonsense_qa train', 'MIT', 'DeepSeek blind agree 7,297/9,741; exact layout only', 'v1 layout bug fixed; 3/46 ambiguous (benchmark style)'),
     'tpl_social_iqa_m39': ('allenai/social_i_qa train', 'CC-BY-4.0', 'DeepSeek blind agree 27,636/33,410', '2/61 wrong (3.3%), 3 borderline'),
     'tpl_copa_m39': ('super_glue copa train', 'BSD-2-Clause', 'no label filter (400 items)', 'not read (142 docs, 3k tokens)')}
for n, (src, lic, ver, rd) in T.items():
    add(n, A, '2 benchmark templates', src, lic, f'{LM}; ~25% alternative lettered / numbered layouts (not CSQA / BoolQ / COPA); 1-5 items per doc; {ver}; decon39', rd, section='3.2')
add('tpl_commonsense_qa_m39', S, '2 benchmark templates', 'tau/commonsense_qa train', 'MIT', '', '', 'alternative layout stacked a second list of bare letters on 25% of items; replaced by tpl_commonsense_qa_m39b', section='3.2')
# ---- block 3: reading / QA ----
add('boolq_m39b', A, '3 reading', 'google/boolq train', 'CC-BY-SA-3.0', 'DeepSeek blind agree; two layouts; yes/no balanced',
    '2/20 wrong (10%; 2/61 = 3.3% over both BoolQ sets)', 'kept only as a SMALL alternative-layout share; tpl_boolq_m39 is the main BoolQ set', section='3.3')
add('race_m39b', A, '3 reading', 'ehovy/race train (middle+high)', 'research use (RACE terms; non-commercial project)', 'passage-only decon (generic questions caused false positives); options shuffled, uniform letters', '1-2/59', section='3.3')
add('squad_m39b', A, '3 reading', 'rajpurkar/squad v1.1 train', 'CC-BY-SA-4.0', 'answer substring of context; passage-only decon', '2.5% wrong', section='3.3')
add('drop_m39c', A, '3 reading', 'ucinlp/drop train', 'CC-BY-SA-4.0', 'DeepSeek blind answer must match gold (21,316/29,986 agreed); passage-only decon', '3/75 (4%)', section='3.3')
add('cbqa_m39', A, '3 reading', 'TriviaQA rc.nocontext + NQ-open train (closed book)', 'Apache-2.0 / CC-BY-SA-3.0', 'canonical answers; decon39', '3.1% wrong', section='3.3')
for n, why in (('race_m39', 'question-level decon false positives on generic questions'), ('drop_m39', 'no blind check'), ('drop_m39b', '5.9% wrong (reader)'),
               ('coqa_m39', 'superseded by coqa_m39b'), ('squad_m39', 'decon rule fixed'), ('boolq_m39', 'no blind check, BoolQ train ~10% wrong')):
    add(n, S, '3 reading', '', '', '', '', why, section='3.3')
add('coqa_m39b', R, '3 reading', 'stanfordnlp/coqa train', 'mixed (CC-BY-SA / MSR-LA / Apache)', '', '5.5% wrong', 'above 5% threshold', section='5')
add('csmc_m39', S, '3 reading', '', '', '', '', 'replaced by the exact tpl_* sets', section='3.2')
# ---- block 4: maths ----
add('gsm8k_m39', A, '4 maths', 'openai/gsm8k train', 'MIT', 'calculator annotations recomputed, #### equals last value, DeepSeek blind agrees', '0/76; median solution 205 chars (29% < 150) -> small share', section='3.4')
add('math_m39c', A, '4 maths', 'EleutherAI/hendrycks_math train', 'MIT', 'Minerva layout; boxed answer required; decon39 question level (numbers must match)', '0/20', section='3.4')
add('omr_m39j', A, '4 maths', 'nvidia/OpenMathReasoning cot (has_answer_extracted, post-</think> write-up)', 'CC-BY-4.0',
    'math-verify answer == expected; DeepSeek judge (solves first): kept iff final_correct AND reasoning_valid (round 1: 4,998 of 7,659)', 'round-1 sample read with omr_m39', section='3.4')
add('omr_m39j2', A, '4 maths', 'same as omr_m39j, disjoint problems', 'CC-BY-4.0', 'judge round 2: 9,787 of 15,285 kept (wrong final 11.3%, invalid reasoning 24.7%)', '0/20 wrong answers, 2/20 flawed steps (at threshold) -> moderate share', section='3.4')
add('omr_m39', S, '4 maths', 'nvidia/OpenMathReasoning', 'CC-BY-4.0', '', '0/20 wrong answers but 3/20 flawed steps; judge: ~35% flawed', 'unjudged pool; only the judged subsets omr_m39j / omr_m39j2 are used', section='3.4')
for n in ('math_m39', 'math_m39b'): add(n, S, '4 maths', '', '', '', '', 'decon rule (LaTeX / asy windows) fixed in math_m39c', section='3.4')
# ---- block 5: code ----
add('code_doc_m39d', R, '5 code', 'KodCode/KodCode-V1 shards 0-4', 'CC-BY-NC-4.0', 'gpt_pass >= 0.9 (spec/test agreement), one function, sandbox all tests pass, no placeholder bodies / Solution: lines / fences, HumanEval look-alikes removed; HumanEval layout (signature + docstring + body)', '2/20 spec-vs-code problems', 'KodCode rejected: problems persisted through gpt_pass >= 0.3, >= 0.9 and a DeepSeek spec judge (code_doc_m39e: 9,556 of 10,662 kept, still 4/20)', section='5')
add('code_doc_m39e', R, '5 code', 'KodCode gpt_pass >= 0.9 + DeepSeek spec/correctness judge', 'CC-BY-NC-4.0', 'judge kept 9,556 of 10,662', '4/20 (wrong sample output, undefined edge case, size/area mismatch, Java signature)', 'rejected with KodCode', section='5')
add('code_mbpp_orig_m39', A, '5 code', 'google-research-datasets/mbpp full: train / validation / prompt (human-written; test never used)', 'CC-BY-4.0', 'reference solutions re-run with their asserts in sandbox39; MBPP lm-eval layout, 3 tasks per doc; decon39', 'human-written source', section='3.5')
add('code_mbpp_m39d', R, '5 code', 'KodCode (gpt_pass >= 0.9) + MBPP train/validation/prompt (sandbox-pass)', 'CC-BY-NC-4.0 / CC-BY-4.0', 'MBPP layout, 3 tasks per doc, all asserts pass', '4/60 spec problems', 'rejected with KodCode (judge run on it stopped); MBPP layout comes from human MBPP (code_mbpp_orig_m39)', section='5')
for n in ('code_doc_m39', 'code_doc_m39b', 'code_mbpp_m39'): add(n, S, '5 code', '', '', '', '', 'earlier placeholder / layout rules', section='3.5')
for n in ('code_doc_m39c', 'code_mbpp_m39c'): add(n, S, '5 code', 'KodCode gpt_pass >= 0.3', 'CC-BY-NC-4.0', '', '4/20 and 8/58 spec-vs-test mismatches', 'replaced by the gpt_pass >= 0.9 rebuild (*_m39d)', section='3.5')
add('spec_codeconcepts_m39b', S, '5 code', 'nvidia/Nemotron-Pretraining-Specialized-v1.1 Code-Concepts (first parquet, 60k rows)', 'CC-BY-4.0', 'nothing stripped; parses; doctest.testmod passes in sandbox39: 31,785 of 59,972 (failures checked: real wrong doctests / code, not the sandbox)', 'failure sample 35/35 real; reader 4/20 docstrings misdescribe the method', 'replaced by _m39c (DeepSeek docstring-accuracy judge)', section='3.5')
add('spec_codeconcepts_m39c', A, '5 code', 'Specialized-v1.1 Code-Concepts (from _m39b)', 'CC-BY-4.0', 'doctests pass + DeepSeek judge: docstring claims true of the code and code correct for all allowed inputs', 'PENDING', section='3.5')
add('spec_unconditionalalgorithmic_m39b', S, '5 code', 'Specialized-v1.1 Unconditional-Algorithmic', 'CC-BY-4.0', 'one python block, stdin program reproduces every worked example of its statement in sandbox39; plain .py layout (statement docstring + program)', '6/20 wrong solution explanations', 'replaced by _m39c (explanations cut)', section='3.5')
add('spec_unconditionalalgorithmic_m39c', A, '5 code', 'Specialized-v1.1 Unconditional-Algorithmic (from _m39b)', 'CC-BY-4.0', 'as _m39b; docstring cut before the solution explanation (strip39.py), statement + examples + verified program', 'programs 20/20 correct on examples and brute-force random tests; 2/20 statements with a false 64-bit-fits constraint claim, 2 minor leftovers -> SMALL share', section='3.5')
for n in ('spec_codeconcepts_m39', 'spec_unconditionalalgorithmic_m39'): add(n, S, '5 code', '', '', '', '', 'spec39 stripped "**" as markdown bold, breaking every Python power operator', section='3.5')
add('rstar_m39', R, '5 code', 'microsoft/rStar-Coder seed_sft + seed_testcase', 'CC-BY-4.0', 'stdin programs reproduce stdout of up to 10 tests in sandbox39 (2,709 of 4,710 problems; 2,392 after decon); plain .py layout', 'reader 4/20: 1 program wrong beyond the weak tests, 3 statements damaged by scraping (blank formulas, "Ten" for 10, stray "none" sample lines)', 'rejected (above 1 in 20)', section='5')
# ---- block 6: STEM web Q/A + general prose ----
add('dqa_nvagr_m39', A, '6 STEM web', 'nvidia/Nemotron-CC-v2.1 High-Quality-DQA part 0', 'NVIDIA Data Agreement (accepted 2026-11-15)', '>= 2 Q/A pairs, markup dropped, decon39 (questions at question level); DeepSeek judge 150 docs: major errors 7.3%', '2/160 Q/A pairs wrong', section='3.6')
add('howto_m39', R, '6 prose', 'life29 (kf_data30; WebOrganizer/Corpus-200B = DCLM pool, everyday topics, already in the 7B mix since v9) procedural subset', 'as recorded for life29 in reports/weakness_saga7b_27000.md (WebOrganizer / DCLM pool card)', 'procedural filter + quality filter (prose39.qual) + decon39', 'reader 14/20 bad (site chrome, comment threads, affiliate / product marketing, spun SEO text, unsafe advice); also 99.5% on w0 (unsalted worker split)', 'rejected: life29 procedural pages are mostly blog / commercial pages; the rebuild howto_m39b was stopped; general-prose share goes to FineWeb-Edu 4+ and audited replay', section='5')
for k in range(1):
    add(f'fwedu4b_m39_p{k}', R, '6 prose', 'FineWeb-Edu score >= 4 (fwedu4b_28 w0 files; in the 7B mix since v8 -> quality-filtered second pass)', 'ODC-BY',
        'quality filter (short / essay mill / paywall / marketing / teaser / navigation) + decon39 (filter dropped 22.7M of 272.7M tokens)',
        'reader 8/20 bad (~30-43% by chars): factual errors, essay-mill filler, garbled / keyword-stuffed pages', 'rejected; chunks p1-p3 not built (job stopped); general prose comes from audited replay instead', section='5')
# ---- earlier verified kf_data36 sets ----
for n, what in (('aqua30_f36', 'AQuA-RAT rationales, fixed'), ('dis36_f36', 'distractor-reasoning MC'), ('rev30_f36', 'review / revision prose'), ('law29_f36', 'law exam MC')):
    add(n, A, '7 weakness29 sets', what, 'see reports/weakness_saga7b_27000.md', 'built and audited in round 36 (decon36, readers)', 'see weakness report', root=D36, section='3.7')
# ---- paused / rejected without reels ----
for n, why in (('spec_multiplechoice_m39b', 'reader 4/20 unsupported or ambiguous keys and invented explanations, although DeepSeek blind agreement was 97%'),
               ('spec_multiplechoice_m39', 'letter skew; superseded then rejected with _m39b')):
    add(n, R, '1 exam knowledge', 'Specialized-v1.1 Multiple-Choice', 'CC-BY-4.0', '', '', why, section='5')
for n, src, why in (('spec_formallogic', 'Specialized-v1.1 Formal-Logic', 'blind disagreement 25.7%'), ('spec_economics', 'Specialized-v1.1 Economics', 'blind disagreement 10.5%'),
                    ('tbr_m39', 'MegaScience/TextbookReasoning', 'judge: 24% wrong reference answers'), ('hqsyn_nvagr_m39', 'Nemotron-CC-v2.1 High-Quality-Synthetic', 'judge: 18% major errors'),
                    ('ccmath_nvagr_m39', 'Nemotron-CC-Math-v1 4plus', 'judge: 14% major errors'), ('B_omi2 (math15_sol)', 'OpenMathInstruct-2 subset', '40.1% wrong final answers'),
                    ('openr1_m39', 'OpenR1 math15_sol', 'cancelled for budget; OMR judged sets cover the role'), ('FinePhrase', 'HuggingFaceFW FinePhrase', '7B audit 54-70% factual errors; not re-judged'),
                    ('code27_kod', 'KodCode as laid out in pretraining', '48% "Solution:" lines, 19% pass-only stubs, 91% fences (HumanEval placeholder source)'),
                    ('OpenCodeReasoning', 'nvidia/OpenCodeReasoning', 'no tests to execute')):
    add(n, R, '-', src, '', '', '', why, root='', section='5')
for n, src in (('Nemotron-Pretraining-Specialized-v1 (Qwen licence note)', 'nvidia'), ('Nemotron-Pretraining-SFT-v1', 'nvidia')):
    add(n, P, '-', src, 'licence question', '', '', 'paused by the user (licence); not built', root='', section='5')
