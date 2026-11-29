#!/usr/bin/env python3
"""CPU self-test of the validation suite scorer and gate (new pod, cores 64-255; no GPU).

1. trains a tiny Llama (2 layers, d64, the real bpe65536_r1 tokenizer) on DOAB file 0001 (not used by the suite) and saves
   it after 0 / 150 / 600 steps;
2. scores a small slice of the suite (--limit items per file, max-len 2048) with: random init, tiny@150, tiny@600, and the
   copy (induction) mock;
3. checks expectations (positive controls):
   - LM bpb falls with training on every slice (random > 150 > 600 on the group means);
   - the copy mock is far more loop-prone than the trained tiny model (vs_rep_pref_r2), and repetition preference grows
     with the number of repeats for the trained model;
   - the gate passes a run against itself and flags tiny@150 as a regression against tiny@600;
   - every block produced its metrics without error.
usage: taskset -c 64-255 /opt/vllm-venv/bin/python -I selftest_valsuite.py --suite suite_v1 --work /opt/pretrain_next/evalsci/valsuite/selftest
"""
import argparse, gzip, json, os, subprocess, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def train_tiny(work, tok_path, steps_save=(0, 60, 240), seq=128, bs=8):
    from tokenizers import Tokenizer
    from transformers import LlamaConfig, LlamaForCausalLM
    tk = Tokenizer.from_file(tok_path)
    ids = []
    with gzip.open('/workspace/saga_data_v2_20261125/raw/doab/doab-0001.json.gz', 'rt', errors='replace') as f:
        for i, l in enumerate(f):
            t = json.loads(l).get('text') or ''
            ids += [0] + tk.encode(t[:200000], add_special_tokens=False).ids
            if len(ids) > 3_000_000 or i > 60:
                break
    data = torch.tensor(ids[:len(ids) // seq * seq]).view(-1, seq)
    torch.manual_seed(0)
    m = LlamaForCausalLM(LlamaConfig(vocab_size=tk.get_vocab_size(), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                     num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.0)
    g = torch.Generator().manual_seed(0); out = {}
    for step in range(max(steps_save) + 1):
        if step in steps_save:
            d = f'{work}/tiny_s{step}'; m.save_pretrained(d); out[step] = d
        if step == max(steps_save):
            break
        b = data[torch.randint(0, len(data), (bs,), generator=g)]
        loss = m(input_ids=b, labels=b).loss
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 20 == 0:
            print('TRAIN', step, round(float(loss.detach()), 3), flush=True)
    return out, len(ids)


def score(suite, out, mock, limit, extra=()):
    cmd = [PY, '-I', f'{HERE}/score_valsuite.py', '--suite', suite, '--out', out, '--mock', mock, '--device', 'cpu',
           '--max-len', '2048', '--limit', str(limit), *extra]
    t = time.time(); r = subprocess.run(cmd, capture_output=True, text=True)
    print('SCORE', mock, r.returncode, round(time.time() - t), 's', r.stdout.strip().splitlines()[-1:] if r.stdout else '', r.stderr[-2000:] if r.returncode else '', flush=True)
    return json.load(open(out))['metrics'] if r.returncode == 0 else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--suite', required=True); ap.add_argument('--work', required=True)
    ap.add_argument('--tok', default='/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json'); ap.add_argument('--limit', type=int, default=40)
    a = ap.parse_args(); os.makedirs(a.work, exist_ok=True); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    ck, ntok = train_tiny(a.work, a.tok)
    res = {}
    for name, mock in (('random', f'tiny:{ck[0]}'), ('s150', f'tiny:{ck[60]}'), ('s600', f'tiny:{ck[240]}'), ('copy', 'copy')):
        res[name] = score(a.suite, f'{a.work}/{name}.json', mock, a.limit if name != 'copy' else 12,
                          ('--blocks', 'lm,rep') if name == 'copy' else (('--chat-kind', 'saga7b') if name == 's600' else ()))
    checks = []

    def ck_(name, ok, detail):
        checks.append(dict(check=name, ok=bool(ok), detail=detail)); print('CHECK', 'PASS' if ok else 'FAIL', name, detail, flush=True)

    r0, r1, r2, cp = res['random'], res['s150'], res['s600'], res['copy']
    ck_('all scored', all(x is not None for x in res.values()), {k: (v is not None) for k, v in res.items()})
    if r0 and r1 and r2:
        for g in ('vs_bpb_all', 'vs_bpb_en', 'vs_bpb_zh', 'vs_bpb_code', 'vs_bpb_books'):
            ck_(f'{g} falls with training', r0[g] > r1[g] > r2[g], [round(r0[g], 3), round(r1[g], 3), round(r2[g], 3)])
        need = ['vs_math_step_bpb', 'vs_math_pair_step_acc', 'vs_math_mc_acc', 'vs_code_body_bpb', 'vs_code_nextline_em', 'vs_code_pair_acc',
                'vs_code_stub_logp', 'vs_cloze_acc', 'vs_fact_pair_acc', 'vs_eot_auc', 'vs_end_auc', 'vs_rep_pref_r0', 'vs_rep_pref_r2', 'vs_pos_nll_1_64']
        ck_('every block produced its metrics', all(k in r2 for k in need), [k for k in need if k not in r2])
        ck_('trained tiny: more repeats => more loop preference (r0 <= r2)', r2['vs_rep_pref_r0'] <= r2['vs_rep_pref_r2'],
            [r2['vs_rep_pref_r0'], r2.get('vs_rep_pref_r1'), r2['vs_rep_pref_r2']])
    if cp and r2:
        ck_('copy mock is loop-prone vs trained tiny (rep_pref_r2)', cp['vs_rep_pref_r2'] > r2['vs_rep_pref_r2'] + 0.2,
            [cp['vs_rep_pref_r2'], r2['vs_rep_pref_r2']])
    g = lambda n, r: subprocess.run([PY, '-I', f'{HERE}/gate_valsuite.py', f'{a.work}/{n}.json', f'{a.work}/{r}.json'], capture_output=True, text=True)
    s = g('s600', 's600'); ck_('gate: run vs itself passes', s.returncode == 0, s.stdout.strip().splitlines()[-1])
    s = g('s150', 's600'); ck_('gate: tiny@150 vs tiny@600 is flagged', s.returncode == 1, s.stdout.strip().splitlines()[-1][:300])
    json.dump(dict(train_tokens=ntok, results=res, checks=checks), open(f'{a.work}/selftest_results.json', 'w'), indent=1)
    print('SELFTEST', sum(c['ok'] for c in checks), '/', len(checks), flush=True)


if __name__ == '__main__':
    main()
