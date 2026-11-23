"""splice_bridge: relays Keyframe node deltas between two pods that cannot reach each other, through this machine.

Ships r*_n<id>.{q,sc,buf} from each node's exchange dir to the other's as parallel byte-range streams (.part, rename),
then the .json last, so trainers never see a partial node delta. Nothing is stored locally.
  python3 splice_bridge.py --xdir /workspace/keyframe/runs/keyframe_take1_splice
"""
import os, re, json, time, argparse, subprocess
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument("--xdir", required=True)
ap.add_argument("--streams", type=int, default=6)
a = ap.parse_args()
KEY = os.path.expanduser("~/.ssh/id_ed25519")
NODES = {0: ("<POD_IP>", 38537), 1: ("<POD_IP>", 19916)}   # node0 = fywkt2k9y54iaf, node1 = jzdgga4wsrlcu0
PAT = re.compile(r"r(\d{6})_n(\d+)\.json$")
pool = ThreadPoolExecutor(2 * a.streams)


def ssh(n):
    h, p = NODES[n]
    return ["ssh", "-i", KEY, "-p", str(p), "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "-o", "Compression=no",
            "-o", "Ciphers=aes128-gcm@openssh.com", "-o", "ControlMaster=auto", "-o", f"ControlPath=/tmp/splice-n{n}",
            "-o", "ControlPersist=600", f"root@{h}"]


def run(n, cmd, **kw):
    return subprocess.run(ssh(n) + [cmd], check=True, **kw)


def ship(src, dst, name, size):
    part = f"{a.xdir}/{name}.part"
    run(dst, f"mkdir -p {a.xdir} && truncate -s {size} {part}")
    MB = 1 << 20
    blk = max(32 * MB, -(-size // a.streams)); blk = -(-blk // MB) * MB

    def one(o):
        n = min(blk, size - o)
        for attempt in range(10):
            try:
                p1 = subprocess.Popen(ssh(src) + [f"dd if={a.xdir}/{name} bs=1M skip={o} count={n} iflag=skip_bytes,count_bytes status=none"], stdout=subprocess.PIPE)
                p2 = subprocess.run(ssh(dst) + [f"dd of={part} bs=1M seek={o} oflag=seek_bytes conv=notrunc status=none"], stdin=p1.stdout)
                p1.stdout.close(); p1.wait()
                if p1.returncode == 0 and p2.returncode == 0:
                    return
            except Exception as e:
                print("stream error", name, o, e, flush=True)
            time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"failed {name} @ {o}")

    list(pool.map(one, range(0, max(size, 1), blk)))
    run(dst, f"[ $(stat -c %s {part}) -eq {size} ] && mv {part} {a.xdir}/{name}")


def listing(n):
    out = subprocess.run(ssh(n) + [f"mkdir -p {a.xdir}; cd {a.xdir} && for f in r*_n*.json; do [ -e \"$f\" ] && echo $f; done; true"],
                         capture_output=True, text=True, check=True).stdout.split()
    return set(out)


done = set()
print(f"splice bridge up: {a.xdir} node0<->node1", flush=True)
while True:
    try:
        have = {n: listing(n) for n in NODES}
        for src in NODES:
            dst = 1 - src
            for fn in sorted(have[src]):
                m = PAT.match(fn)
                if not m or int(m.group(2)) != src or fn in have[dst] or (fn, dst) in done:
                    continue
                base = fn[:-5]
                meta = json.loads(subprocess.run(ssh(src) + [f"cat {a.xdir}/{fn}"], capture_output=True, text=True, check=True).stdout)
                t0 = time.time()
                for ext in (".q", ".sc", ".buf"):
                    ship(src, dst, base + ext, meta["sizes"][ext])
                js = json.dumps(meta)
                subprocess.run(ssh(dst) + [f"cat > {a.xdir}/{fn}.part && mv {a.xdir}/{fn}.part {a.xdir}/{fn}"], input=js, text=True, check=True)
                done.add((fn, dst))
                mb = sum(meta["sizes"].values()) / 1e6
                print(f"{time.strftime('%H:%M:%S')} {base}: node{src}->node{dst} {mb:.0f}MB in {time.time()-t0:.0f}s ({mb/(time.time()-t0):.1f} MB/s)", flush=True)
    except Exception as e:
        print(f"{time.strftime('%H:%M:%S')} bridge error (retrying): {e}", flush=True)
    time.sleep(10)
