"""push_file: copy one large file to a remote path as parallel byte-range ssh streams (.part, size check, rename)."""
import os, sys, subprocess
from concurrent.futures import ThreadPoolExecutor
src, host, port, dst = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
S = int(sys.argv[5]) if len(sys.argv) > 5 else 8
SSH = ["ssh", "-i", "/root/.ssh/id_xnode", "-p", port, "-o", "BatchMode=yes", "-o", "Compression=no", "-o", "Ciphers=aes128-gcm@openssh.com", f"root@{host}"]
size = os.path.getsize(src); MB = 1 << 20
blk = -(-max(64 * MB, -(-size // S)) // MB) * MB
subprocess.run(SSH + [f"truncate -s {size} {dst}.part"], check=True)
def one(o):
    n = min(blk, size - o)
    for a in range(8):
        with open(src, "rb") as f:
            f.seek(o); data = f.read(n)
        if subprocess.run(SSH + [f"dd of={dst}.part bs=1M seek={o} oflag=seek_bytes conv=notrunc status=none"], input=data).returncode == 0:
            return
    raise RuntimeError(f"chunk {o} failed")
list(ThreadPoolExecutor(S).map(one, range(0, size, blk)))
subprocess.run(SSH + [f"[ $(stat -c %s {dst}.part) -eq {size} ] && mv {dst}.part {dst} && echo pushed {dst}"], check=True)
