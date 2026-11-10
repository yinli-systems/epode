#!/usr/bin/env python3
"""Real-size transport test for sync v6: plays the trainer's side of the exchange with synthetic rounds.

relay18.py is tested end to end with tiny trainers (runs17/sync18_itest.sh); this checks the part that test cannot:
7 GB per round and per direction between two pods, both directions at once, through the real store. Run one copy on
each pod next to a relay18.py with the same --root:

  writes hb_w<me>.json (nonce from --nonce) every 5 s, like the trainer
  round r, at start + r * gap on both pods: 32 parts of random bytes (the 7B run's sizes) + r<round>_w<me>.ok
  waits for the peer's .ok (the relay writes it after every part passed size + md5), reads the peer's parts back,
  checks their sizes, removes its own rounds older than the previous one (as the trainer does)

Prints one line per round and a summary: seconds from the round start until the peer's round is complete locally.
That time must stay under the outer overlap (24 steps, about 245 s) for an update to land on time; later is allowed
(the trainer lands it when it arrives) but costs freshness.
usage: relay18_bench.py --root /opt/outer18_bench --me 0 --nonce b1794340800 --rounds 5 --gap 240
"""
import argparse, hashlib, json, os, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

PARTS, TOTAL, BLOCK = 32, 6_930_000_000, 4096


def put(path, data):
    with open(path + '.tmp', 'wb') as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    os.replace(path + '.tmp', path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True); ap.add_argument('--me', type=int, required=True); ap.add_argument('--nonce', required=True)
    ap.add_argument('--rounds', type=int, default=5); ap.add_argument('--gap', type=float, default=240); ap.add_argument('--timeout', type=float, default=1500)
    a = ap.parse_args(); peer = 1 - a.me; d = f'{a.root}/a{a.nonce}'; os.makedirs(d, exist_ok=True)
    start = float(a.nonce.lstrip('b')); state = dict(round=0); stop = threading.Event()
    def hb():
        while not stop.is_set():
            with open(f'{a.root}/hb_w{a.me}.json.tmp', 'w') as f:
                json.dump(dict(time=time.time(), step=state['round'], attached=True, nonce=a.nonce, round=state['round']), f)
            os.replace(f'{a.root}/hb_w{a.me}.json.tmp', f'{a.root}/hb_w{a.me}.json'); stop.wait(5)
    threading.Thread(target=hb, daemon=True).start()
    nb = -(-TOTAL // BLOCK); edges = np.linspace(0, nb, PARTS + 1).astype(np.int64)
    sizes = [int((edges[k + 1] - edges[k]) * 4 + min(edges[k + 1] * BLOCK, TOTAL) - edges[k] * BLOCK) for k in range(PARTS)]
    res = []
    for r in range(a.rounds):
        t_round = start + r * a.gap
        time.sleep(max(0, t_round - time.time())); state['round'] = r; t0 = time.time()
        def one(k):
            put(f'{d}/r{r:06d}_w{a.me}.p{k:02d}.bin', np.random.default_rng(1000 * r + 10 * k + a.me).bytes(sizes[k]))
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(one, range(PARTS)))
        put(f'{d}/r{r:06d}_w{a.me}.ok', str(TOTAL).encode()); t1 = time.time()
        ok = f'{d}/r{r:06d}_w{peer}.ok'
        while not os.path.exists(ok) and time.time() - t0 < a.timeout:
            time.sleep(.2)
        t2 = time.time(); arrived = os.path.exists(ok); good = arrived
        if arrived:                                         # read the peer's round back, as the trainer does, and check it
            def chk(k):
                p = f'{d}/r{r:06d}_w{peer}.p{k:02d}.bin'; h = hashlib.md5()
                with open(p, 'rb') as f:
                    while (b := f.read(8 << 20)):
                        h.update(b)
                want = hashlib.md5(np.random.default_rng(1000 * r + 10 * k + peer).bytes(sizes[k])).hexdigest()
                return os.path.getsize(p) == sizes[k] and h.hexdigest() == want
            with ThreadPoolExecutor(8) as pool:
                good = all(pool.map(chk, range(PARTS)))
        row = dict(event='bench_round', me=a.me, round=r, late_start_s=round(t0 - t_round, 1), write_s=round(t1 - t0, 1),
                   peer_complete_s=round(t2 - t0, 1), arrived=arrived, content_ok=good, verify_s=round(time.time() - t2, 1))
        print(json.dumps(row), flush=True); res.append(row)
        for n in os.listdir(d):
            if n.startswith('r') and f'_w{a.me}.' in n and int(n[1:7]) < r - 1:
                os.remove(f'{d}/{n}')
    stop.set()
    lat = [x['peer_complete_s'] for x in res if x['arrived']]
    print(json.dumps(dict(event='bench_done', me=a.me, rounds=len(res), arrived=len(lat), all_content_ok=all(x['content_ok'] for x in res),
                          peer_complete_s_max=max(lat) if lat else None, peer_complete_s_mean=round(sum(lat) / len(lat), 1) if lat else None)), flush=True)


if __name__ == '__main__':
    main()
