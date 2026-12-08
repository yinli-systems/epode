"""normlib — sharded writer for the standard record format of DATA_SPEC.md §2.

Usage in an adapter (run with /opt/pretrain_next/data500b/venv/bin/python):

    from normlib import ShardWriter, clean_text
    w = ShardWriter("/opt/pretrain_next/data500b/norm/en_web/fineweb_edu", source="fineweb_edu", group="en_web",
                    license="odc-by", repo="HuggingFaceFW/fineweb-edu", config="default", revision="<sha>",
                    selection="score >= 3.5 and language_score >= 0.9", shard_tag="CC-MAIN-2024-10_000")
    for row in rows:                                  # one input file -> one shard_tag (makes the job resumable)
        w.add(text=row["text"], lang="en", orig_id=row["id"], url=row.get("url"), meta={"score": row["score"]})
    w.close()                                         # writes the shard, a .done marker and updates MANIFEST.json

`ShardWriter.is_done(out_dir, shard_tag)` tells a restarted job to skip a finished input file.
Text is kept exactly as published except: invalid UTF-8 replaced, NUL removed, CRLF -> LF (clean_text). Nothing else.
"""
import fcntl, hashlib, io, json, os, time

import zstandard as zstd

MAX_UNCOMPRESSED = 1 << 30  # 1 GiB per shard file


def clean_text(t):
    if isinstance(t, bytes):
        t = t.decode("utf-8", "replace")
    if "\x00" in t:
        t = t.replace("\x00", "")
    if "\r" in t:
        t = t.replace("\r\n", "\n").replace("\r", "\n")
    return t


class ShardWriter:
    def __init__(self, out_dir, source, group, license, repo, config="", revision="", selection="", shard_tag="part"):
        self.out_dir, self.source, self.group, self.license = out_dir, source, group, license
        self.info = dict(repo=repo, config=config, revision=revision, selection=selection)
        self.tag = shard_tag.replace("/", "_")
        os.makedirs(out_dir, exist_ok=True)
        self.n_part, self.stats, self.files = 0, dict(docs=0, bytes=0, chars=0, rejected=0), []
        self._open()

    @staticmethod
    def is_done(out_dir, shard_tag):
        return os.path.exists(os.path.join(out_dir, shard_tag.replace("/", "_") + ".done"))

    def _open(self):
        self.path = os.path.join(self.out_dir, f"part-{self.tag}-{self.n_part:03d}.jsonl.zst")
        self.tmp = self.path + ".tmp"
        self.fh = open(self.tmp, "wb")
        self.zw = zstd.ZstdCompressor(level=6, threads=2).stream_writer(self.fh)
        self.cur = dict(docs=0, bytes=0, chars=0)

    def _roll(self):
        self.zw.close(); self.fh.close()
        if self.cur["docs"]:
            os.replace(self.tmp, self.path)
            self.files.append(dict(file=os.path.basename(self.path), **self.cur))
        else:
            os.remove(self.tmp)

    def reject(self, n=1):
        self.stats["rejected"] += n

    def add(self, text, lang, orig_id=None, url=None, meta=None):
        text = clean_text(text)
        if not text.strip():
            self.stats["rejected"] += 1
            return False
        did = str(orig_id) if orig_id not in (None, "") else hashlib.sha1(text.encode("utf-8")).hexdigest()[:20]
        rec = {"id": f"{self.source}:{did}", "text": text, "source": self.source, "group": self.group, "lang": lang,
               "license": self.license}
        if url:
            rec["url"] = url
        if meta:
            rec["meta"] = meta
        line = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
        if self.cur["bytes"] and self.cur["bytes"] + len(line) > MAX_UNCOMPRESSED:
            self._roll(); self.n_part += 1; self._open()
        self.zw.write(line)
        nb = len(text.encode("utf-8"))
        for d in (self.cur, self.stats):
            d["docs"] += 1; d["bytes"] += nb; d["chars"] += len(text)
        return True

    def close(self):
        self._roll()
        mpath = os.path.join(self.out_dir, "MANIFEST.json")
        with open(mpath + ".lock", "w") as lk:  # several processes may finish shards at once
            fcntl.flock(lk, fcntl.LOCK_EX)
            man = json.load(open(mpath)) if os.path.exists(mpath) else dict(
                source=self.source, group=self.group, license=self.license, **self.info, shards={},
                totals=dict(docs=0, bytes=0, chars=0, rejected=0))
            man["shards"][self.tag] = dict(files=self.files, **self.stats)
            man["totals"] = {k: sum(s.get(k, 0) for s in man["shards"].values()) for k in ("docs", "bytes", "chars", "rejected")}
            man["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            with open(mpath + ".tmp", "w") as f:
                json.dump(man, f, ensure_ascii=False, indent=1)
            os.replace(mpath + ".tmp", mpath)
        open(os.path.join(self.out_dir, self.tag + ".done"), "w").write("ok\n")
        return self.stats


def read_shard(path, limit=None):
    """Yield records from a .jsonl.zst shard (for audits)."""
    with open(path, "rb") as fh:
        rd = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
        for i, line in enumerate(rd):
            if limit is not None and i >= limit:
                break
            yield json.loads(line)
