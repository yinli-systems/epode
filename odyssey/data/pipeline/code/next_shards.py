#!/usr/bin/env python3
"""next_shards.py N - print up to N norm shards to filter next ( 2026-11-30).
Only sources listed in code/accepted_cuts.json (never excluded / pending / antigravity-removed ones), unfiltered (no .fdone),
not shipped to Epode, not claimed (.tlock). Round-robin over sources in PRIORITY order so every group advances together;
sources not in PRIORITY come last (still accepted)."""
import glob, json, os, sys

R = "/opt/fd1t"
PRIORITY = [
    # en_web
    "nemotron_cc_v1_hq", "nemotron_cc_v21_hq", "nemotron_cc_v2_hq", "fineweb_edu_s4", "fineweb_edu_s4_old", "ultrafineweb_en_l1hq", "nemotron_cc_v21_hq_tr", "dclm_hq", "ufw_l3_en_ms",
    # zh
    "cci3_hq", "cci4_zh_high", "fwedu_zh_v21_45", "ultrafineweb_zh", "skypile_zh", "skypile", "ufw_l3_zh_ms", "industry2_zh_hq", "chinesewebtext2", "fineweb2_cmn",
    # code
    "stackv2_edu", "swallow_code_v2", "nemo_code_concepts", "nemotron_cc_code_v1", "nemotron_cc_code",
    # math
    "nemotron_cc_math_4plus", "nemo_math_textbooks", "nemo_cc_math_4plus_mind", "finemath_4plus", "infiwebmath_4plus", "swallow_math_v2_textbook", "swallow_math_v2_qa", "openwebmath",
    "mathcode_pile", "finemath_3plus", "numinamath15", "omr_concise",
    # ref
    "wiki_en", "wiki_zh", "pes2o", "arxiv_papers", "finepdfs_edu_en", "txt360_arxiv", "txt360_wikiext", "stackexchange", "txt360_se",
    "libretexts", "pressbooks", "doab", "gutenberg", "txt360_pg19", "txt360_pmc", "txt360_freelaw", "txt360_uspto", "txt360_hn",
    "txt360_phil", "finepdfs_en", "finepdfs_zh", "industry2_en_hq",
]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    cuts = json.load(open(f"{R}/code/accepted_cuts.json"))
    acc = {s: c for s, c in cuts.items() if not s.startswith("_")}
    order = [s for s in PRIORITY if s in acc] + sorted(s for s in acc if s not in PRIORITY)
    queues = []
    paused = set(filter(None, os.environ.get("FD_PAUSE_GROUPS", "en_ref").split(",")))   # groups with enough unique data already
    for s in order:
        g = acc[s]["group"]
        if g in paused: continue
        q = []
        for f in sorted(glob.glob(f"{R}/norm/{g}/{s}/part-*.jsonl.zst")):
            b = os.path.basename(f)
            if os.path.exists(f"{R}/clean/{g}/{s}/{b}.fdone") or os.path.exists(f + ".shipped") or os.path.exists(f + ".tlock"):
                continue
            q.append(f[len(R) + 1:])
        if q:
            queues.append(q)
    out = []
    while queues and len(out) < n:
        for q in list(queues):
            out.append(q.pop(0))
            if not q:
                queues.remove(q)
            if len(out) >= n:
                break
    print("\n".join(out))


if __name__ == "__main__":
    main()
