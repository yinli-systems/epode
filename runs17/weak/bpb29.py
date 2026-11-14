"""Per-topic bits per byte, our soup6 vs OLMoE-1B-7B-0125 (HellaSwag 77.6), on the same DCLM-pool documents
(WebOrganizer Corpus-200B shards 0-11, formats as in life29, DCLM-fasttext >= the topic's 65th percentile, first 2,000
characters, ~120 per topic).  If our deficit is a data gap, ours/OLMoE should be worst on the lifestyle topics.
usage: bpb29.py prep (CPU) | bpb29.py run (GPU, inside gpu.lock)"""
import os, sys, json, subprocess, math, time, numpy as np
TOPN = {8: 'Fashion & Beauty', 10: 'Food & Dining', 14: 'Home & Hobbies', 7: 'Social Life', 21: 'Sports & Fitness',
        23: 'Travel', 22: 'Transportation', 12: 'Health', 19: 'Science & Tech.', 13: 'History', 4: 'Education & Jobs',
        9: 'Finance & Business', 17: 'Politics'}
FMTS = [22, 15, 9, 7, 11, 17, 5, 21]
OUT = '/opt/t18/weak/bpb29_texts.json'
def prep():
    os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
    from huggingface_hub import hf_hub_download
    R = 'WebOrganizer/Corpus-200B'; L = '/opt/t18/weak/hf_bpb'; got = {t: [] for t in TOPN}; rng = np.random.default_rng(0)
    thr = json.load(open('/opt/t18/weak/life29_thr.json'))
    for i in range(12):
        sh = f'CC_shard_{i:08d}_processed'; g = lambda f: hf_hub_download(R, f, repo_type='dataset', local_dir=L)
        T = np.load(g(f'domains_topics/{sh}__choice.npy')); F = np.load(g(f'domains_formats/{sh}__choice.npy')); D = np.load(g(f'scores_dclm-fasttext/{sh}.npy'))
        ok = np.isin(F, FMTS)
        for t in TOPN:
            q = thr[str(t)]['q65'] if str(t) in thr else np.quantile(D[(T == t) & ok], 0.65)
            idx = np.where((T == t) & ok & (D >= q))[0]
            got[t] += [(i, int(j)) for j in rng.choice(idx, min(12, len(idx)), replace=False)]
        want = {j for t in TOPN for (s, j) in got[t] if s == i}
        pr = subprocess.Popen(['zstd', '-dc', g(f'documents/{sh}.jsonl.zst')], stdout=subprocess.PIPE, text=True); texts = {}
        for j, line in enumerate(pr.stdout):
            if j in want: texts[j] = json.loads(line)['text'][:2000]
        pr.wait()
        for t in TOPN: got[t] = [(s, j) if not isinstance(j, int) or s != i else (s, texts[j]) for s, j in got[t]]
    json.dump({TOPN[t]: [x for s, x in v if isinstance(x, str) and len(x) >= 1000] for t, v in got.items()}, open(OUT, 'w'))
    print({TOPN[t]: len(v) for t, v in got.items()})
def run():
    import torch
    X = json.load(open(OUT)); res = {}
    def score(name, enc, model, bos):
        tot = {}
        with torch.no_grad():
            for topic, texts in X.items():
                nll = 0.0; byt = 0
                for t in texts:
                    ids = [bos] + enc(t)[:1023]
                    x = torch.tensor([ids], device='cuda')
                    lg = model(input_ids=x).logits[0, :-1].float()
                    nll += torch.nn.functional.cross_entropy(lg, x[0, 1:], reduction='sum').item()
                    byt += len(t.encode('utf-8')) if len(ids) < 1024 else len(dec_bytes(name, ids[1:]))
                tot[topic] = nll / math.log(2) / byt
        res[name] = tot; print(name, json.dumps({k: round(v, 4) for k, v in tot.items()}), flush=True)
    toks = {}
    def dec_bytes(name, ids): return toks[name](ids).encode('utf-8')
    t0 = time.time()
    sys.path[:0] = ['/opt/keyframe-v12-20261106', '/opt/keyframe-v12-20261106/hf17']
    import lm_eval17
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json'); toks['ours'] = tk.decode
    m = lm_eval17.build_direct('/opt/t18/xw23/soup6_21500_26000.f16.pt', '/opt/keyframe-v12-20261106/kf7b65_cfg.json')
    score('ours', lambda t: tk.encode(t, add_special_tokens=False).ids, m, 0); del m; torch.cuda.empty_cache()
    print('ours done', round(time.time() - t0), 's', flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ot = AutoTokenizer.from_pretrained('allenai/OLMoE-1B-7B-0125'); toks['olmoe'] = ot.decode
    om = AutoModelForCausalLM.from_pretrained('allenai/OLMoE-1B-7B-0125', dtype=torch.bfloat16).cuda().eval()
    score('olmoe', lambda t: ot(t, add_special_tokens=False)['input_ids'], om, ot.eos_token_id)
    print(f"{'topic':20s} ours   olmoe  ratio")
    for k in X: print(f"{k:20s} {res['ours'][k]:.4f} {res['olmoe'][k]:.4f} {res['ours'][k] / res['olmoe'][k]:.3f}")
    json.dump(res, open('/opt/t18/weak/bpb29_result.json', 'w'), indent=1); print('BPB29_DONE', round(time.time() - t0), 's')
if __name__ == '__main__':
    prep() if sys.argv[1] == 'prep' else run()
