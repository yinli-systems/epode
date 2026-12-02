import json, glob, numpy as np
from tokenizers import Tokenizer
tok = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')
for i in range(0, 16): print(i, repr(tok.id_to_token(i)), end=' | ')
print()
v = json.load(open('/opt/fd1t/fix_blockers/verify_out/VERIFY_chat_c000.json'))['chunks']['chat_c000']
print('verify chat_c000:', {k: v[k] for k in v if not isinstance(v[k], (dict, list))})
for c in ['chat_c000', 'fmt_follow_c000', 'ifcons_c000', 'concise_reason_c000', 'nemohq_c000']:
    n = 0; tot = 0; cnt = {}
    for p in sorted(glob.glob(f'/opt/fd1t/reels_s1/{c}/part-*.u16'))[:3]:
        a = np.memmap(p, np.uint16, 'r'); b = np.bincount(np.asarray(a[:200_000_000]), minlength=16)[:16]; tot += min(len(a), 200_000_000)
        for i in range(1, 16): cnt[i] = cnt.get(i, 0) + int(b[i])
    print(c, 'tokens_scanned', tot, {tok.id_to_token(i): n for i, n in cnt.items() if n})
