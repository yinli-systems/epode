"""ufw_keep.py - ingest-time selection for Ultra-FineWeb-L3 multi_style.
keep(row, lang) = cheap reject rules pass (ufw_rules.py) AND Ultra-FineWeb classifier P(pos) (ufw_score.py) >= TH[lang].
Thresholds come from ufw_l3_eval.py (see SYNTH_CANDIDATES_20261130_zh.md §7). The model is loaded lazily once per ingest worker
process (~2 GB RAM each)."""
from ufw_rules import reject_reason
from ufw_score import score

# chosen 2026-11-30 19:40 UTC from 60k-doc score distributions (top 40% of each language; bands read by hand)
TH = {"en": 0.978, "zh": 0.876}


def keep(row, lang):
    t = row.get("content") or row.get("text") or ""
    if not t or reject_reason(t, lang):
        return False
    return score(t, lang) >= TH[lang]
