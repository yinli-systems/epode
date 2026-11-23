"""splice_hub: runs on the hub node (the one that can reach every other node) and relays Keyframe node deltas.

Every node writes r<round>_n<id>.{q,sc,buf,json} into its exchange dir. The hub pulls the remote nodes' files into its
own exchange dir (it needs them for its own outer step anyway), then pushes every file a remote node is missing. Each
file moves as parallel byte-range SSH streams into .part and is renamed when complete; the .json always goes last, so a
trainer never sees a partial node delta.
  python3 splice_hub.py --xdir DIR --hub_node 2 --remote 0=<POD_IP>:38537 --remote 1=<POD_IP>:19916
"""
import os, re, json, time, argparse, subprocess
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument("--xdir", required=True)
ap.add_argument("--hub_node", type=int, required=True)
ap.add_argument("--remote", action="append", required=True)   # node_id=host:port
ap.add_argument("--key", default="/root/.ssh/id_xnode")
ap.add_argument("--streams", type=int, default=8)
a = ap.parse_args()
REMOTE = {int(r.split("=")[0]): tuple(r.split("=")[1].split(":")) for r in a.remote}
PAT = re.compile(r"r(\d{6})_n(\d+)\.json$")
EXTS = (".q", ".sc", ".buf")
pool = ThreadPoolExecutor(4 * a.streams)
os.makedirs(a.xdir, exist_ok=True)


def ssh(n):
    h, p = REMOTE[n]
    return ["ssh", "-i", a.key, "-p", p, "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "-o", "Compression=no",
            "-o", "Ciphers=aes128-gcm@openssh.com", "-o", "ControlMaster=auto", "-o", f"ControlPath=/tmp/splice-hub-{n}",
            "-o", "ControlPersist=600", f"root@{h}"]


def ranges(size):
    MB = 1 << 20
    blk = max(32 * MB, -(-size // a.streams)); blk = -(-blk // MB) * MB
    return [(o, min(blk, size - o)) for o in range(0, max(size, 1), blk)]


def retry(fn, what):
    for attempt in range(10):
        try:
            return fn()
        except Exception as e:
            print(f"{time.strftime('%H:%M:%S')} retry {what}: {e}", flush=True); time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed: {what}")


def pull(n, name, size):
    part = f"{a.xdir}/{name}.part"
    with open(part, "wb") as f:
        f.truncate(size)

    def one(on):
        o, k = on
        def go():
            out = subprocess.run(ssh(n) + [f"dd if={a.xdir}/{name} bs=1M skip={o} count={k} iflag=skip_bytes,count_bytes status=none"],
                                 capture_output=True, check=True).stdout
            assert len(out) == k, (name, o, k, len(out))
            with open(part, "r+b") as f:
                f.seek(o); f.write(out)
        retry(go, f"pull {name}@{o}")
    list(pool.map(one, ranges(size)))
    os.rename(part, f"{a.xdir}/{name}")


def push(n, name, size):
    part = f"{a.xdir}/{name}.part"
    subprocess.run(ssh(n) + [f"mkdir -p {a.xdir} && truncate -s {size} {part}"], check=True)

    def one(on):
        o, k = on
        def go():
            with open(f"{a.xdir}/{name}", "rb") as f:
                f.seek(o); data = f.read(k)
            subprocess.run(ssh(n) + [f"dd of={part} bs=1M seek={o} oflag=seek_bytes conv=notrunc status=none"], input=data, check=True)
        retry(go, f"push {name}@{o}->n{n}")
    list(pool.map(one, ranges(size)))
    subprocess.run(ssh(n) + [f"[ $(stat -c %s {part}) -eq {size} ] && mv {part} {a.xdir}/{name}"], check=True)


def remote_list(n):
    out = subprocess.run(ssh(n) + [f"mkdir -p {a.xdir}; cd {a.xdir} && for f in r*_n*.json; do [ -e \"$f\" ] && echo $f; done; true"],
                         capture_output=True, text=True, check=True).stdout
    return set(out.split())


def local_list():
    return {f for f in os.listdir(a.xdir) if PAT.match(f)}


def move_node_file(fn, do, n):
    """Ship one node delta (.q/.sc/.buf then .json) with `do` = pull or push, for remote node n."""
    t0 = time.time()
    if do is pull:
        meta = json.loads(subprocess.run(ssh(n) + [f"cat {a.xdir}/{fn}"], capture_output=True, text=True, check=True).stdout)
    else:
        meta = json.load(open(f"{a.xdir}/{fn}"))
    base = fn[:-5]
    list(pool.map(lambda ext: do(n, base + ext, meta["sizes"][ext]), EXTS))
    js = json.dumps(meta)
    if do is pull:
        with open(f"{a.xdir}/{fn}.part", "w") as f:
            f.write(js)
        os.rename(f"{a.xdir}/{fn}.part", f"{a.xdir}/{fn}")
    else:
        subprocess.run(ssh(n) + [f"cat > {a.xdir}/{fn}.part && mv {a.xdir}/{fn}.part {a.xdir}/{fn}"], input=js, text=True, check=True)
    mb = sum(meta["sizes"].values()) / 1e6
    dt = time.time() - t0
    print(f"{time.strftime('%H:%M:%S')} {'pull' if do is pull else 'push'} {base} {'<-' if do is pull else '->'} n{n}: {mb:.0f}MB {dt:.0f}s ({mb/dt:.1f} MB/s)", flush=True)


print(f"splice hub up: node{a.hub_node}, remotes {REMOTE}, xdir {a.xdir}", flush=True)
done_push, done_pull = set(), set()   # a delta moves once: trainers delete old rounds, never resurrect them
while True:
    try:
        have = {n: remote_list(n) for n in REMOTE}
        mine = local_list()
        # 1) pull every remote node's own delta we do not have yet (in parallel across nodes)
        todo = [(fn, n) for n in REMOTE for fn in sorted(have[n])
                if PAT.match(fn) and int(PAT.match(fn).group(2)) == n and fn not in mine and fn not in done_pull]
        def got(t):
            move_node_file(t[0], pull, t[1]); done_pull.add(t[0])
        list(ThreadPoolExecutor(len(REMOTE)).map(got, todo))
        mine = local_list()
        # 2) push every complete local node delta a remote node is missing
        todo = [(fn, n) for n in REMOTE for fn in sorted(mine) if fn not in have[n] and (fn, n) not in done_push]
        def go(t):
            move_node_file(t[0], push, t[1]); done_push.add(t)
        list(ThreadPoolExecutor(len(REMOTE)).map(go, todo))
    except Exception as e:
        print(f"{time.strftime('%H:%M:%S')} hub error (retrying): {e}", flush=True)
    time.sleep(5)
