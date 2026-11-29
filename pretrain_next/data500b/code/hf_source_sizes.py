#!/usr/bin/env python3
"""List on-hub sizes of candidate public datasets (read-only metadata calls; no download, never prints credentials).

usage: HF_HOME=/opt/hf_home hf_source_sizes.py OUT.tsv
Each entry: (repo, path prefix or '', note). Output TSV: repo, prefix, files, bytes, gated/licence, error.
"""
import sys
from huggingface_hub import HfApi

CANDS = [
 # Arabic
 ('wikimedia/wikipedia', '20231101.ar', 'ar wiki'),
 ('HuggingFaceFW/fineweb-2', 'data/arb_Arab', 'ar web FW2'),
 ('epfml/FineWeb2-HQ', 'arb_Arab', 'ar web top10% FW2-HQ'),
 ('HPLT/HPLT2.0_cleaned', 'arb_Arab', 'ar web HPLT2'),
 ('ClusterlabAi/101_billion_arabic_words_dataset', '', 'ar web 101B words'),
 ('CohereForAI/aya_dataset', '', 'multiling instr (ar part)'),
 ('MBZUAI/ArabicMMLU', '', 'eval (decon)'),
 # Chinese
 ('wikimedia/wikipedia', '20231101.zh', 'zh wiki'),
 ('opencsg/Fineweb-Edu-Chinese-V2.1', '', 'zh edu scored'),
 ('BAAI/CCI3-HQ', '', 'zh HQ web'),
 ('epfml/FineWeb2-HQ', 'cmn_Hani', 'zh web top10%'),
 ('HuggingFaceFW/fineweb-2', 'data/cmn_Hani', 'zh web FW2'),
 ('opencsg/chinese-cosmopedia', '', 'zh synth textbooks'),
 ('m-a-p/MAP-CC', '', 'zh web/books'),
 # maths
 ('AI-MO/NuminaMath-1.5', '', 'competition maths w/ answers'),
 ('zwhe99/DeepMath-103K', '', 'hard verified maths'),
 ('open-r1/OpenR1-Math-220k', '', 'maths verified traces'),
 ('nvidia/OpenMathReasoning', '', 'maths long CoT'),
 ('LLM360/MegaMath', '', 'maths web+code+synth'),
 ('nvidia/Nemotron-CC-Math-v1', '', 'maths web rerendered'),
 ('EleutherAI/proof-pile-2', '', 'arxiv/algebraic-stack/owm'),
 ('internlm/Lean-Workbook', '', 'lean formal'),
 ('open-web-math/open-web-math', '', 'maths web'),
 # code
 ('HuggingFaceTB/stack-edu', '', 'code edu'),
 ('deepmind/code_contests', '', 'competitive w/ tests'),
 ('open-r1/codeforces', '', 'codeforces w/ tests'),
 ('BAAI/TACO', '', 'competitive w/ tests'),
 ('codeparrot/apps', '', 'competitive w/ tests'),
 ('nvidia/OpenCodeReasoning', '', 'code reasoning'),
 ('PrimeIntellect/verifiable-coding-problems', '', 'verified code'),
 ('OpenCoder-LLM/opc-annealing-corpus', '', 'code anneal'),
 ('OpenCoder-LLM/opc-fineweb-code-corpus', '', 'code web'),
 ('bigcode/the-stack-v2-dedup', '', 'repo code (SWH ids)'),
 ('nvidia/Nemotron-Pretraining-Code-v1', '', 'code'),
 # reasoning / reading / science / books / long
 ('nvidia/Nemotron-CC-v2', '', 'web + synth QA'),
 ('allenai/dolmino-mix-1124', '', 'anneal mix'),
 ('common-pile/arxiv_papers', '', 'arxiv open licence'),
 ('common-pile/project_gutenberg', '', 'books PD'),
 ('common-pile/doab', '', 'OA books'),
 ('common-pile/pubmed', '', 'papers'),
 ('common-pile/stackexchange', '', 'QA'),
 ('common-pile/library_of_congress', '', 'PD books'),
 ('institutional/institutional-books-1.0', '', 'PD books'),
 ('allenai/peS2o', '', 'papers'),
 ('HuggingFaceFW/fineweb-edu-llama3-annotations', '', 'edu labels (clf)'),
]


def main():
    out = open(sys.argv[1], 'w'); api = HfApi()
    out.write('repo\tprefix\tnote\tfiles\tbytes\tgated\tlicense\terror\n')
    for repo, pref, note in CANDS:
        files = size = 0; err = ''; gated = lic = ''
        try:
            info = api.dataset_info(repo)
            gated = str(getattr(info, 'gated', ''))
            card = getattr(info, 'card_data', None) or {}
            lic = str(card.get('license', '') if hasattr(card, 'get') else '')
            for f in api.list_repo_tree(repo, path_in_repo=pref or None, recursive=True, repo_type='dataset'):
                s = getattr(f, 'size', None)
                if s is not None and not f.path.endswith(('.md', '.gitattributes')):
                    files += 1; size += s
        except Exception as e:
            err = type(e).__name__ + ':' + str(e).split('\n')[0][:120]
        out.write(f'{repo}\t{pref}\t{note}\t{files}\t{size}\t{gated}\t{lic}\t{err}\n'); out.flush()
        print(repo, pref, files, round(size / 1e9, 2), 'GB', gated, lic, err[:60], flush=True)


if __name__ == '__main__':
    main()
