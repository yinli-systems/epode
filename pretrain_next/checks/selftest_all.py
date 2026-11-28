#!/usr/bin/env python3
"""End-to-end CPU self-test of pretrain_next: builds small real fixtures (with the real builders) and runs every check,
asserting the expected PASS on good inputs and the expected FAIL on deliberately broken ones (positive controls).

usage: selftest_all.py --work DIR [--texts DIR_WITH_JSONL]  (texts: held-out samples, e.g. tok/heldout/*.jsonl)
Needs: numpy, tokenizers, jinja2, pyarrow (the reel builder), transformers optional (HF loading path).
"""
import argparse, glob, json, os, random, shutil, struct, subprocess, sys
import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(H, '..')); CODE = f'{ROOT}/code'
TOK = f'{ROOT}/ref/saga_base_ri_hf/tokenizer.json'
PY = sys.executable
RESULTS = []


def run(name, cmd, expect_ok, must=''):
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=dict(os.environ, PYTHONWARNINGS='ignore'))
    out = p.stdout + p.stderr
    ok = (p.returncode == 0) == expect_ok and (must in out)
    tail = [l for l in out.strip().split('\n') if l and 'PyTorch' not in l and 'NotOpenSSL' not in l and 'warnings.warn' not in l][-1:] or ['']
    RESULTS.append((name, 'PASS' if expect_ok else 'FAIL', 'yes' if ok else 'NO', tail[0][:150]))
    if not ok:
        print(f'--- {name} unexpected (rc={p.returncode}, expected {"0" if expect_ok else "!=0"}, must={must!r})\n{out[-3000:]}')
    return out


def write_u16(path, docs, close=True):
    a = []
    for d in docs:
        a += [0] + list(d)
    if close: a.append(0)
    np.asarray(a, dtype=np.uint16).tofile(path)


def safetensors(path, w):
    b = w.astype(np.float32).tobytes(); hdr = json.dumps({'emb.weight': dict(dtype='F32', shape=list(w.shape), data_offsets=[0, len(b)])}).encode()
    open(path, 'wb').write(struct.pack('<Q', len(hdr)) + hdr + b)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--work', required=True); ap.add_argument('--texts', default='')
    a = ap.parse_args()
    W = a.work; shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
    rng = random.Random(0)
    # ---------------------------------------------------------------- source texts
    texts = []
    for f in sorted(glob.glob(f'{a.texts}/*.jsonl')):
        for l in open(f):
            t = json.loads(l); texts.append(t if isinstance(t, str) else t.get('text', ''))
    if not texts:
        texts = [open(f).read() for f in glob.glob(f'{ROOT}/*.md')]
    os.makedirs(f'{W}/src');
    with open(f'{W}/src/plain.jsonl', 'w') as f:
        for t in texts[:900]:
            f.write(json.dumps(dict(text=t)) + '\n')
        f.write(json.dumps(dict(text='A page that quotes a tokenizer string <|eot|> and <|user|> in the middle of normal prose about tokens. ' * 3)) + '\n')
        f.write(json.dumps(dict(text='Buy now! Buy now! Best price! ' * 60)) + '\n')
    # ---------------------------------------------------------------- module self-tests
    run('quality_next selftest', [PY, f'{CODE}/quality_next.py'], True, 'OK')
    run('neardup selftest', [PY, f'{CODE}/neardup_minhash.py', '--selftest'], True, 'OK')
    run('synth_ifcons selftest', [PY, f'{CODE}/synth_ifcons.py', '--selftest'], True, 'OK')
    # ---------------------------------------------------------------- near-dup list + the real reel builder
    nd = run('neardup on plain text', [PY, f'{CODE}/neardup_minhash.py', f'{W}/drop.npy', f'{W}/src/plain.jsonl', '--tokenizer', TOK], True, 'near_duplicates')
    R = f'{W}/reels'; os.makedirs(R)
    np.save(f'{R}/_eval_ngrams.npy', np.asarray([2**64 - 1], dtype=np.uint64))   # no eval sets offline: one-entry sentinel index
    out = run('build_reels_next (real builder)', [PY, f'{CODE}/build_reels_next.py', '--out', R, '--tokenizer', TOK, '--workers', '2', '--domains', '',
                                                   '--extra', f'wiki13_v7={W}/src/plain.jsonl', '--drop-hashes', f'{W}/drop.npy'], True, 'COMPLETE')
    summ = json.load(open(f'{R}/SUMMARY.json'))['wiki13_v7']
    RESULTS.append(('builder stripped control strings / dropped repetitive doc', 'PASS', 'yes' if summ.get('control_strings', 0) >= 2 and summ.get('repetition', 0) >= 1 else 'NO',
                    json.dumps({k: summ.get(k, 0) for k in ('docs', 'tokens', 'control_strings', 'repetition', 'near_duplicate')})))
    # ---------------------------------------------------------------- chat slice
    conv = []
    zh = [t for t in texts if sum('一' <= c <= '鿿' for c in t[:200]) > 60]
    en = [t for t in texts if t not in zh]
    for i in range(300):
        p = (zh if i % 3 == 0 else en)[i % max(1, len(zh if i % 3 == 0 else en))][:600]
        conv.append(dict(messages=[dict(role='system', content='Answer briefly.')] * (i % 5 == 0) + [dict(role='user', content='Summarize:\n' + p),
                                   dict(role='assistant', content=p[:300].strip() + ' ...'), dict(role='user', content='Shorter?'),
                                   dict(role='assistant', content=p[:80].strip())][: 2 if i % 2 else 4], source='fixture'))
    conv.append(dict(prompt='Write a function', response='def f(): pass', source='KodCode/kodcode-v1'))
    conv.append(dict(prompt='Tell a long story', response='word ' * 2000, source='fixture'))
    conv.append(dict(prompt='Loop', response='I think so. ' * 50, source='fixture'))
    with open(f'{W}/src/chat.jsonl', 'w') as f:
        for c in conv: f.write(json.dumps(c, ensure_ascii=False) + '\n')
    out = run('build_chat_reel', [PY, f'{CODE}/build_chat_reel.py', '--out', R, '--domain', 'chat_gen_flagship', '--tokenizer', TOK, '--kind', 'flagship15b6',
                                  '--max-reply-chars', '2400', f'{W}/src/chat.jsonl'], True, 'CHAT_REEL')
    rep = json.load(open(f'{R}/chat_gen_flagship/_report.json'))
    RESULTS.append(('chat builder filtered banned/long/repetitive', 'PASS', 'yes' if rep['filters'].get('banned_source') == 1 and rep['filters'].get('too_long', 0) >= 1 and rep['filters'].get('repetitive', 0) >= 1 else 'NO', json.dumps(rep['filters'])))
    run('synth_ifcons on real text', [PY, f'{CODE}/synth_ifcons.py', f'{W}/src/plain.jsonl', f'{W}/src/ifsyn.jsonl', '--n', '400'], True, 'IFSYN')
    run('build_chat_reel ifsyn', [PY, f'{CODE}/build_chat_reel.py', '--out', R, '--domain', 'ifsyn_flagship', '--tokenizer', TOK, '--kind', 'flagship15b6', f'{W}/src/ifsyn.jsonl'], True, 'CHAT_REEL')
    run('long_docs_reel', [PY, f'{CODE}/long_docs_reel.py', '--out', R, '--name', 'long8k_flagship', '--min-tokens', '1500', f'{R}/wiki13_v7'], True, 'LONG')
    # broken domains (positive controls)
    os.makedirs(f'{R}/legacy_v12'); write_u16(f'{R}/legacy_v12/p.u16', [[300 + i for i in range(50)]] * 20, close=False)
    os.makedirs(f'{R}/plain_with_ctrl'); write_u16(f'{R}/plain_with_ctrl/p.u16', [[300, 301, 9, 302] * 10] * 10)
    os.makedirs(f'{R}/chat_broken'); write_u16(f'{R}/chat_broken/p.u16', [[4, 230, 500, 501, 9, 230, 5, 230, 600, 230]] * 10)   # END missing on 2nd turn
    # ---------------------------------------------------------------- check 1: EOT closure
    run('check_reels_eot good', [PY, f'{H}/check_reels_eot.py', f'{R}/wiki13_v7', f'{R}/chat_gen_flagship', f'{R}/ifsyn_flagship', f'{R}/long8k_flagship'], True, 'OK')
    run('check_reels_eot v12-style (no closing EOT) -> FAIL', [PY, f'{H}/check_reels_eot.py', f'{R}/legacy_v12'], False, 'not EOT-led and EOT-closed')
    # ---------------------------------------------------------------- check 2: chat tokens
    good_mix = 'wiki13_v7=0.9,chat_gen_flagship=0.07,ifsyn_flagship=0.03'
    run('check_chat_tokens good', [PY, f'{H}/check_chat_tokens.py', '--root', R, '--mix', good_mix, '--tokens', '4e10'], True, 'CHECK_CHAT_TOKENS OK')
    run('check_chat_tokens no chat domain -> FAIL', [PY, f'{H}/check_chat_tokens.py', '--root', R, '--mix', 'wiki13_v7=1', '--tokens', '4e10'], False, 'no chat domain')
    run('check_chat_tokens control ids in plain text -> FAIL', [PY, f'{H}/check_chat_tokens.py', '--root', R, '--mix', good_mix + ',plain_with_ctrl=0.01', '--tokens', '4e10'], False, 'plain-text domain contains control ids')
    run('check_chat_tokens broken grammar -> FAIL', [PY, f'{H}/check_chat_tokens.py', '--root', R, '--mix', good_mix + ',chat_broken=0.01', '--tokens', '4e10'], False, 'grammar')
    run('check_chat_tokens too few END in phase -> FAIL', [PY, f'{H}/check_chat_tokens.py', '--root', R, '--mix', good_mix, '--tokens', '1e6'], False, 'expected END')
    # ---------------------------------------------------------------- data audit
    run('audit_domain_quality good', [PY, f'{CODE}/audit_domain_quality.py', '--tokenizer', TOK, '--out', f'{W}/audit', f'{R}/wiki13_v7', f'{R}/chat_gen_flagship'], True, 'PASS')
    run('audit_domain_quality v12-style -> FAIL', [PY, f'{CODE}/audit_domain_quality.py', '--tokenizer', TOK, '--out', f'{W}/audit', f'{R}/legacy_v12'], False, 'FAIL')
    # ---------------------------------------------------------------- check 3: tokenizer vs HF
    ht = f'{ROOT}/ref/flagship15b6_hf_template'; texts_arg = sorted(glob.glob(f'{a.texts}/*.jsonl')) or [f'{W}/src/plain.jsonl']
    run('check_tokenizer_hf flagship template', [PY, f'{H}/check_tokenizer_hf.py', '--kind', 'flagship15b6', '--train-tok', TOK, '--hf-dir', ht, '--texts', *texts_arg], True, 'CHECK_TOKENIZER_HF OK')
    run('check_tokenizer_hf released Saga dir (finding) -> FAIL', [PY, f'{H}/check_tokenizer_hf.py', '--kind', 'saga7b', '--train-tok', TOK, '--hf-dir', f'{ROOT}/ref/saga_base_ri_hf'], False, 'chat template differs')
    bad = f'{W}/hf_badregex'; shutil.copytree(ht, bad)
    tj = json.load(open(f'{bad}/tokenizer.json'))
    rx = tj['pre_tokenizer']['pretokenizers'][0]['pattern']['Regex']
    # tok17 has only single-digit number tokens, so Canto's \p{N}{1,3}+ digit bug cannot change its ids (checked: no
    # mismatch); the control is therefore a regex drift that does: words split into pieces of at most 4 letters
    rx2 = rx.replace('[^\\r\\n\\p{L}\\p{N}]?\\p{L}+', '[^\\r\\n\\p{L}\\p{N}]?\\p{L}{1,4}'); assert rx2 != rx
    tj['pre_tokenizer']['pretokenizers'][0]['pattern']['Regex'] = rx2
    json.dump(tj, open(f'{bad}/tokenizer.json', 'w'))
    run('check_tokenizer_hf drifted pre-tokenizer regex -> FAIL', [PY, f'{H}/check_tokenizer_hf.py', '--kind', 'flagship15b6', '--train-tok', TOK, '--hf-dir', bad], False, 'encode differently')
    # ---------------------------------------------------------------- check 4: HF export
    s3 = f'{ROOT}/configs/cfg_flagship15b6_s3_anneal_16k.json'
    run('check_hf_export flagship template', [PY, f'{H}/check_hf_export.py', '--hf-dir', ht, '--train-cfg', s3], True, 'CHECK_HF_EXPORT OK')
    run('check_hf_export Saga release vs its own cfg', [PY, f'{H}/check_hf_export.py', '--kind', 'saga7b', '--hf-dir', f'{ROOT}/ref/saga_base_ri_hf', '--train-cfg', f'{ROOT}/orig/kf7b65_cfg.json'], True, 'WARN config.json eos_token_id')
    run('check_hf_export Saga dir vs flagship cfg -> FAIL', [PY, f'{H}/check_hf_export.py', '--hf-dir', f'{ROOT}/ref/saga_base_ri_hf', '--train-cfg', s3], False, 'rope_theta_global')
    nog = f'{W}/hf_noend'; shutil.copytree(ht, nog); json.dump(dict(bos_token_id=0, eos_token_id=0, pad_token_id=0), open(f'{nog}/generation_config.json', 'w'))
    run('check_hf_export generation_config without END -> FAIL', [PY, f'{H}/check_hf_export.py', '--hf-dir', nog, '--train-cfg', s3], False, 'lacks END')
    # ---------------------------------------------------------------- check 5: embedding rows
    g = np.random.default_rng(1); w = g.normal(0, 0.058, (128, 2048)).astype(np.float32)    # init rows, norm ~2.62 as in x24q
    tr = w.copy(); tr[[0, 4, 5, 6, 9]] = g.normal(0, 0.115, (5, 2048))                        # trained rows, norm ~5.2 (x24q EOT)
    safetensors(f'{W}/trained.safetensors', tr)
    un = tr.copy(); un[9] = w[9]; safetensors(f'{W}/end_untrained.safetensors', un)
    cp = tr.copy(); cp[9] = tr[0]; safetensors(f'{W}/end_copy.safetensors', cp)
    run('check_emb_rows trained', [PY, f'{H}/check_emb_rows.py', f'{W}/trained.safetensors'], True, 'CHECK_EMB_ROWS OK')
    run('check_emb_rows END at init norm (x24q fault) -> FAIL', [PY, f'{H}/check_emb_rows.py', f'{W}/end_untrained.safetensors'], False, 'never trained')
    run('check_emb_rows END copied from EOT -> FAIL', [PY, f'{H}/check_emb_rows.py', f'{W}/end_copy.safetensors'], False, 'copy of the EOT row')
    # ---------------------------------------------------------------- check 6: recipe
    rec = f'{ROOT}/recipe/recipe_flagship15b6.json'
    run('check_recipe flagship', [PY, f'{H}/check_recipe.py', rec], True, 'CHECK_RECIPE OK')
    br = json.load(open(rec)); br['phases']['s2_mid']['groups']['code'][1]['kodcode_chat'] = 1; br['phases']['s3_anneal']['groups']['chat'][0] = 0.08
    os.makedirs(f'{W}/cfg', exist_ok=True); c = json.load(open(s3)); c['rope_theta_global'] = 4e6; json.dump(c, open(f'{W}/cfg/s3.json', 'w'))
    br['phases']['s3_anneal']['cfg'] = os.path.relpath(f'{W}/cfg/s3.json', ROOT); json.dump(br, open(f'{W}/recipe_bad.json', 'w'))
    out = run('check_recipe KodCode + chat 8% + RoPE change -> FAIL', [PY, f'{H}/check_recipe.py', f'{W}/recipe_bad.json', '--root', ROOT], False, 'banned domain')
    RESULTS.append(('  (same run also flags chat share and RoPE change)', 'FAIL', 'yes' if 'chat share 0.08' in out and 'rope_theta_global' in out else 'NO', ''))
    # ---------------------------------------------------------------- check 7: HumanEval bare pass
    open(f'{W}/he_ok.jsonl', 'w').write('\n'.join(json.dumps(dict(completion=x)) for x in ['    return sorted(x)\n', '    """doc"""\n    return a + b\n'] * 10))
    open(f'{W}/he_bad.jsonl', 'w').write('\n'.join(json.dumps(dict(completion=x)) for x in ['    pass\n', '    """doc"""\n    pass\n', '    return a + b\n'] * 10))
    run('check_he_bare_pass good', [PY, f'{H}/check_he_bare_pass.py', f'{W}/he_ok.jsonl'], True, 'OK')
    run('check_he_bare_pass K1-style bare pass -> FAIL', [PY, f'{H}/check_he_bare_pass.py', f'{W}/he_bad.jsonl'], False, 'FAIL')
    # ---------------------------------------------------------------- registry
    reg = f'{W}/registry.jsonl'; ck = f'{W}/trained.safetensors'
    json.dump(dict(stage='flagship15b6_s3_anneal'), open(ck + '.meta.json', 'w'))
    run('ckpt_registry add', [PY, f'{H}/ckpt_registry.py', 'add', reg, 'flagship15b6_s3_anneal_final', ck, '--stage', 's3_anneal'], True, 'added')
    run('ckpt_registry verify', [PY, f'{H}/ckpt_registry.py', 'verify', reg, 'flagship15b6_s3_anneal_final'], True, 'OK')
    run('ckpt_registry mislabel (anneal state named as SFT) -> FAIL', [PY, f'{H}/ckpt_registry.py', 'add', reg, 'flagship15b6_sft1', ck, '--stage', 'sft'], False, 'mislabel')
    run('ckpt_registry reuse name for other bytes -> FAIL', [PY, f'{H}/ckpt_registry.py', 'add', reg, 'flagship15b6_s3_anneal_final', f'{W}/end_copy.safetensors', '--stage', 's3_anneal'], False, 'already registered')
    # ---------------------------------------------------------------- nonreg gate
    E = f'{W}/eval'
    for n, d in (('ref', dict(avg8=70.9, mmlu=55.4, gsm8k=65.3, humaneval=34.8, he_bare_pass=0.0, bpb_mean=0.735, niah_16k=100.0)),
                 ('good', dict(avg8=71.0, mmlu=55.3, gsm8k=66.0, humaneval=35.4, he_bare_pass=0.0, bpb_mean=0.733, niah_16k=100.0)),
                 ('bad', dict(avg8=71.2, mmlu=54.8, gsm8k=66.0, humaneval=35.4, he_bare_pass=3.0, bpb_mean=0.733, niah_16k=80.0))):
        os.makedirs(f'{E}/{n}'); json.dump(d, open(f'{E}/{n}/summary.json', 'w'))
    env = dict(os.environ, NONREG_ROOT=E, NONREG_LONG='1')
    for name, new, ok, must in (('nonreg_next good vs ref', 'good', True, 'NONREG OK'), ('nonreg_next MMLU -0.6 / bare pass / NIAH -> FAIL', 'bad', False, 'mmlu')):
        p = subprocess.run([PY, f'{CODE}/nonreg_next.py', new, 'ref'], capture_output=True, text=True, env=env)
        good = (p.returncode == 0) == ok and must in p.stdout
        RESULTS.append((name, 'PASS' if ok else 'FAIL', 'yes' if good else 'NO', p.stdout.strip().split('\n')[-1][:150]))
    # ---------------------------------------------------------------- mix builder + phase preflight end to end
    roots = f'{W}/roots'; os.makedirs(roots)
    rec_j = json.load(open(rec))
    for ph in ('s2_mid', 's3_anneal'):
        for grp, (_, ws) in rec_j['phases'][ph]['groups'].items():
            for k in ws:
                if os.path.exists(f'{roots}/{k}'): continue
                if grp == 'chat':
                    os.symlink(f'{R}/chat_gen_flagship', f'{roots}/{k}')
                else:
                    os.makedirs(f'{roots}/{k}'); write_u16(f'{roots}/{k}/p.u16', [list(np.random.default_rng(len(k)).integers(300, 60000, 999))] * 40)
    out = run('mix_next s3_anneal (recipe -> env)', [PY, f'{CODE}/mix_next.py', rec, 's3_anneal', '1048576', f'{W}/mix', '--roots', roots, '--tokens-b', '0.0004'], True, 'MIX_OK')
    envf = f'{W}/mix/mix_flagship15b6_s3_anneal.env'
    mix = [l for l in open(envf) if l.startswith('KF_MIX=')][0].split('"')[1]
    p = subprocess.run(['bash', f'{H}/run_preflight.sh', f'{W}/mix/reels_s3_anneal', mix, rec, 's3_anneal'], capture_output=True, text=True,
                       env=dict(os.environ, PREFLIGHT_PY=PY))
    RESULTS.append(('run_preflight.sh s3_anneal on built mix', 'PASS', 'yes' if p.returncode == 0 else 'NO', (p.stdout.strip().split('\n') or [''])[-1][:150]))
    if p.returncode: print(p.stdout[-3000:], p.stderr[-2000:])
    shutil.rmtree(f'{roots}/long16k_flagship')
    run('mix_next missing domain -> MIX_FAIL', [PY, f'{CODE}/mix_next.py', rec, 's3_anneal', '1048576', f'{W}/mix2', '--roots', roots, '--tokens-b', '0.0004'], False, 'no data for long16k_flagship')
    p = subprocess.run([PY, f'{CODE}/mix13_next.py', f'{W}/mix/reels_s3_anneal', mix + ',not_there=0.1'], capture_output=True, text=True, env=dict(os.environ, MIX13_STRICT='1'))
    RESULTS.append(('mix13_next strict: missing domain -> exit 3', 'FAIL', 'yes' if p.returncode == 3 else 'NO', p.stderr.strip()[:150]))
    # ---------------------------------------------------------------- report
    w = max(len(r[0]) for r in RESULTS)
    print(f'\n{"check":{w}s}  expected  as expected  last line')
    for r in RESULTS:
        print(f'{r[0]:{w}s}  {r[1]:8s}  {r[2]:11s}  {r[3]}')
    bad = [r for r in RESULTS if r[2] != 'yes']
    print(f'\nSELFTEST {"OK" if not bad else "FAIL"}: {len(RESULTS) - len(bad)}/{len(RESULTS)} as expected')
    json.dump([dict(check=r[0], expected=r[1], as_expected=r[2], detail=r[3]) for r in RESULTS], open(f'{W}/selftest_results.json', 'w'), indent=1, ensure_ascii=False)
    sys.exit(0 if not bad else 1)


if __name__ == '__main__':
    main()
