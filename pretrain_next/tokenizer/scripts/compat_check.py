"""Backwards compatibility of the tok17 extensions: share of held-out documents (per domain) whose ids are IDENTICAL to tok17's,
and whether ids < 65536 keep their meaning (same byte string). Also measures re-tokenisation throughput (decode tok17 ids ->
text -> encode with the new tokenizer) to price re-tokenising 500B tokens.
usage: compat_check.py <out.json> <name,...>"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tok_registry as R
from bench_tokenizers import load


def main():
    out, names = sys.argv[1], sys.argv[2].split(',')
    reg = R.all_toks(); base = reg['tok17_65k'](); dom = load(); res = {}
    base_ids = {d: base.encode_batch(xs) for d, xs in dom.items()}
    for n in names:
        t = reg[n](); r = {'same_bytes_for_ids_below_65536': all(t.token_bytes(i) == base.token_bytes(i) for i in range(65536))}
        per = {}
        for d, xs in dom.items():
            e = t.encode_batch(xs); per[d] = round(sum(a == b for a, b in zip(e, base_ids[d])) / len(xs), 4)
        r['identical_doc_share'] = per
        # re-tokenisation throughput: tok17 ids -> text -> new ids, batch, all threads available to this process
        sample = [x for d in dom for x in dom[d][:60]]; ids = base.encode_batch(sample); nb = sum(len(x.encode()) for x in sample)
        t0 = time.time(); txt = [base.decode(i) for i in ids]; t.encode_batch(txt); dt = time.time() - t0
        r['retok_MB_per_s'] = round(nb / dt / 1e6, 1); r['threads'] = len(os.sched_getaffinity(0))
        res[n] = r; print('COMPAT', n, json.dumps(r), flush=True)
    json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main()
