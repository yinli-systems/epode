"""Big SFT mix (all verified data). Missing files are skipped. Writes /opt/saga_loop/code/src_big.json"""
import json, os
D = '/opt/saga_loop/data'
S = [['r16_sem', f'{D}/big/r16_sem_v2.jsonl', 999999, 1.0], ['r13', f'{D}/r13_sft.jsonl', 999999, 0.8], ['r14', f'{D}/big/r14_sft.jsonl', 999999, 1.0],
     ['if_verified', f'{D}/big/if_verified.clean.jsonl', 40000, 1.0], ['r15_reason', f'{D}/big/r15_reason.jsonl', 999999, 1.0], ['r17_code', f'{D}/big/r17_code.clean.jsonl', 999999, 1.0],
     ['r18_style', f'{D}/big/r18_style.clean2.jsonl', 999999, 1.0], ['r18_mathhard', f'{D}/big/r18_mathhard.jsonl', 999999, 1.0], ['math_sft2', f'{D}/r3/math_sft2.jsonl', 40000, 1.0],
     ['rft_math', f'{D}/r5/rft_sft.jsonl', 999999, 1.0], ['code_sft', f'{D}/r3/code_sft.jsonl', 999999, 1.0], ['puzzles', f'{D}/big/puzzles_120k_dedup.jsonl', 8000, 0.5],
     ['r12_sft', f'{D}/r12_sft.jsonl', 999999, 0.6], ['lc32_mdqa', f'{D}/lc32/lc_mdqa.jsonl', 99999, 0.3], ['lc32_kv', f'{D}/lc32/lc_kv.jsonl', 99999, 0.3],
     ['aya_ml', f'{D}/big/aya_sel.jsonl', 999999, 0.6], ['honesty_chat', '/opt/saga_chat/data/mix/v2_canto_hon.clean.jsonl', 5000, 0.4], ['r12_rag', f'{D}/r12_rag.jsonl', 99999, 0.4],
     ['r19_long', f'{D}/big/r19_long.jsonl', 999999, 0.5], ['longalign', '/opt/saga_loop/dl/long/THUDM__LongAlign-10k/long.jsonl', 99999, 0.5],
     ['longwriter', '/opt/saga_loop/data/big/longwriter_clean.jsonl', 2000, 0.3], ['longmagpie', f'{D}/big/longmagpie.grounded.jsonl', 4000, 0.3], ['chatqa2', f'{D}/big/chatqa2_long.jsonl', 20000, 0.5]]
src = [[n, p, 'chat', c, w, False] for n, p, c, w in S if os.path.exists(p) and os.path.getsize(p) > 0]
json.dump(src, open('/opt/saga_loop/code/src_big.json', 'w'), indent=0); print('SRC_BIG', [s[0] for s in src], flush=True)
