#!/usr/bin/env python3
"""Math pack with a long/short mix: all rejection-sampled short solutions plus selected long traces, with general replay."""
import argparse, json, random
import pt_pick


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); ap.add_argument('--long-budget', type=float, default=120e6); ap.add_argument('--replay', type=float, default=.2); ap.add_argument('--tag', default='v2')
    a = ap.parse_args()
    short = [json.loads(l) for l in open(f'{a.root}/math_rft.jsonl')]
    long_ = pt_pick.select(f'{a.root}/math.score', a.long_budget)
    others = pt_pick.select(f'{a.root}/chat.score', 40e6) + pt_pick.select(f'{a.root}/coder.score', 40e6)
    own = short + long_
    random.Random(1).shuffle(others)
    print('MATH_MIX short', len(short), 'long', len(long_), flush=True)
    pt_pick.write(f'{a.root}/pack_math_{a.tag}', 'math', own, others[:round(len(own) * a.replay / (1 - a.replay))], 20261106)


if __name__ == '__main__':
    main()
