"""The token and FLOP numbers quoted in the README follow from the step counts: 1,048,576 tokens per worker step, one
worker until step 2,512 of pretraining and two after, then single-GPU phases (build_trend7b_v2.py, chart_flops7b.py)."""
import math

TOK = 1048576


def test_lineage_tokens():
    decay_end = TOK * (2 * 39000 - 2512)                   # end of decay (Saga-Decay)
    v1 = decay_end + 1500 * TOK                            # + Mid-1 (Saga v1)
    v2p = v1 + 14000 * TOK                                 # + CPT 0-8,000 + Mid-2 8,000-14,000 (Saga v2-preview)
    assert math.isclose(decay_end / 1e9, 79.15, abs_tol=0.01)
    assert math.isclose(v1 / 1e9, 80.73, abs_tol=0.01)
    assert math.isclose(v2p / 1e9, 95.41, abs_tol=0.02)


def test_training_flops_6nd():
    n_active = 1.3946e9                                    # active parameters incl. the tied output head
    flops = 6 * n_active * 95.38e9
    assert 7.9e20 < flops < 8.1e20
    assert round(6 * 1.3e9 * 5.1e12 / flops) == 50         # OLMoE-1B-7B: 5,033B pretraining + anneal = about 5.1T tokens
