"""Distillation angle: how compatible is each student tokenizer with the teachers (Qwen3 151k = Qwen3-30B-A3B; Qwen3.8-Flash-Next 248k)?
Per held-out domain group: share of student token boundaries (byte offsets) that are also teacher boundaries, share of student
tokens whose byte span is exactly one teacher token (logit-level KD on those positions is possible without approximation),
and exact vocabulary string overlap. Byte spans come from the raw bytes of each token (byte-level BPEs: concatenation = text).
usage: distill_align.py <out.json> <student,...> <teacher,...>"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tok_registry as R
from bench_tokenizers import load, GROUPS


def spans(tok, ids):
    out, p = [], 0
    for i in ids:
        b = tok.token_bytes(i); n = len(b) if b is not None else 0
        out.append((p, p + n)); p += n
    return out


def main():
    out, studs, teachs = sys.argv[1], sys.argv[2].split(','), sys.argv[3].split(',')
    reg = R.all_toks(); dom = load(); res = {}
    T = {t: reg[t]() for t in teachs}
    for s in studs:
        st = reg[s](); res[s] = {}
        for tn, tt in T.items():
            r = {}
            sv = {st.token_bytes(i) for i in range(st.vocab)} - {None}; tv = {tt.token_bytes(i) for i in range(tt.vocab)} - {None}
            r['vocab_overlap_share_of_student'] = round(len(sv & tv) / len(sv), 4)
            for g, ds in GROUPS.items():
                xs = [x for d in ds for x in dom[d][:120]]
                a = b = n = same = 0
                for e1, e2 in zip(st.encode_batch(xs), tt.encode_batch(xs)):
                    s1, s2 = spans(st, e1), spans(tt, e2)
                    if not s1 or s1[-1][1] != s2[-1][1]: continue          # normaliser changed the bytes; skip doc
                    ends2 = {q for _, q in s2}; set2 = set(s2)
                    a += sum(q in ends2 for _, q in s1); n += len(s1); same += sum(x in set2 for x in s1); b += len(s2)
                r[g] = dict(boundary_agree=round(a / max(1, n), 4), identical_token_share=round(same / max(1, n), 4),
                            student_tokens_per_teacher_token=round(n / max(1, b), 4))
            res[s][tn] = r
            print('ALIGN', s, tn, json.dumps(r), flush=True)
    json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main()
