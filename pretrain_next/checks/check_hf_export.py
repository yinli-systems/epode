#!/usr/bin/env python3
"""Check 4 - an HF export stops on END and matches the trained model (CPU, reads only small json files).

Background: exported generation_config files stopped only on EOT, so chat checkpoints ran past END; Saga's HumanEval read
21.95 instead of 35.98 when the harness stopped on EOT only. One export labeled canto_base_v1 was really an APO checkpoint.
Checks:
  * generation_config.json eos_token_id contains END (9) and EOT (0); config.json eos_token_id as well (warning only:
    transformers generate() reads generation_config, but other runtimes read config.json);
  * tokenizer_config.json: chat_template present, ends every turn with the END string, eos/bos/pad = EOT string;
  * architecture fields equal the training cfg (d, layers, heads, kv, experts, top_k, ff sizes, vocab, window, softcap);
  * RoPE: rope_theta and rope_theta_global equal the training cfg (0 = same as rope_theta) - no silent RoPE change;
  * max_position_embeddings and tokenizer model_max_length >= the trained sequence length;
  * optional --registry REG --name NAME: the weights file's sha256 is the one registered under NAME (ckpt_registry.py).
usage: check_hf_export.py --hf-dir DIR --train-cfg cfg.json [--kind flagship15b6] [--registry reg.jsonl --name NAME]
"""
import argparse, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'code'))
import chat_format as CF

ARCH = dict(d=('d', 'hidden_size'), n_layer=('n_layer', 'num_hidden_layers'), n_head=('n_head', 'num_attention_heads'),
            n_kv=('n_kv', 'num_key_value_heads'), head_dim=('head_dim',), n_dense=('n_dense',), dense_ff=('dense_ff',),
            n_exp=('n_exp',), top_k=('moe_top_k', 'top_k'), exp_ff=('exp_ff',), shared_ff=('shared_ff',), vocab=('vocab_size',),
            window=('window',), global_every=('global_every',), softcap=('softcap',))


def as_list(x):
    return x if isinstance(x, list) else [x]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hf-dir', required=True); ap.add_argument('--train-cfg', required=True); ap.add_argument('--kind', default='flagship15b6')
    ap.add_argument('--registry', default=''); ap.add_argument('--name', default='')
    a = ap.parse_args()
    J = lambda f: json.load(open(f'{a.hf_dir}/{f}'))
    gc, hc, tc, tr = J('generation_config.json'), J('config.json'), J('tokenizer_config.json'), json.load(open(a.train_cfg))
    eot, end = CF.EOT_ID[a.kind], CF.END_ID[a.kind]
    P, W = [], []
    if not {eot, end} <= set(as_list(gc.get('eos_token_id'))): P.append(f'generation_config eos_token_id {gc.get("eos_token_id")} lacks END {end} / EOT {eot}')
    if not {eot, end} <= set(as_list(hc.get('eos_token_id'))): W.append(f'config.json eos_token_id {hc.get("eos_token_id")} lacks END {end} (runtimes that read config.json will not stop on END)')
    tpl = tc.get('chat_template') or ''
    end_str = '<|reserved_0|>' if a.kind in CF.VERSE_LIKE else '<|im_end|>'
    if not tpl: P.append('no chat_template in tokenizer_config.json')
    elif end_str not in tpl: P.append(f'chat_template does not end turns with {end_str}')
    elif a.kind in CF.JINJA and tpl != CF.JINJA[a.kind]: W.append('chat_template text differs from chat_format.JINJA (run check_tokenizer_hf.py)')
    for k in ('eos_token', 'bos_token', 'pad_token'):
        v = tc.get(k); v = v['content'] if isinstance(v, dict) else v
        if v not in (None, '<|eot|>' if a.kind in CF.VERSE_LIKE else '<|endoftext|>'): P.append(f'tokenizer_config {k} = {v!r}')
    for k, names in ARCH.items():
        if k not in tr and not (k == 'vocab' and 'vocab' in tr): continue
        want = tr.get(k); got = next((hc[n] for n in names if n in hc), None)
        if got is None: W.append(f'config.json has no {names[0]}')
        elif got != want: P.append(f'architecture {k}: export {got} vs training {want}')
    rt, rtg = tr.get('rope_theta'), tr.get('rope_theta_global') or tr.get('rope_theta')
    ert, ertg = hc.get('rope_theta'), hc.get('rope_theta_global') or hc.get('rope_theta')
    if ert != rt: P.append(f'rope_theta export {ert} vs training {rt}')
    if ertg != rtg: P.append(f'rope_theta_global export {hc.get("rope_theta_global")} (= {ertg}) vs training {tr.get("rope_theta_global")} (= {rtg})')
    if (hc.get('max_position_embeddings') or 0) < tr['seq']: P.append(f'max_position_embeddings {hc.get("max_position_embeddings")} < trained seq {tr["seq"]}')
    if (tc.get('model_max_length') or 0) < tr['seq']: W.append(f'tokenizer model_max_length {tc.get("model_max_length")} < trained seq {tr["seq"]}')
    if a.registry and a.name:
        reg = [json.loads(l) for l in open(a.registry) if l.strip()]
        ent = [r for r in reg if r['name'] == a.name]
        wf = next((f for f in ('model.safetensors',) if os.path.exists(f'{a.hf_dir}/{f}')), None)
        if not ent: P.append(f'{a.name} not in registry')
        elif not wf: P.append('no model.safetensors to hash')
        else:
            h = hashlib.sha256()
            with open(f'{a.hf_dir}/{wf}', 'rb') as f:
                for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
            if h.hexdigest() != ent[-1]['sha256']: P.append(f'{wf} sha256 {h.hexdigest()[:12]} != registered {ent[-1]["sha256"][:12]} for {a.name}')
    for w in W: print('WARN', w)
    for p in P: print('PROBLEM', p)
    print('CHECK_HF_EXPORT', 'OK' if not P else 'FAIL', len(P), 'warnings', len(W))
    sys.exit(0 if not P else 1)


if __name__ == '__main__':
    main()
