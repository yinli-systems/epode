"""Bayanat-Labs/open-arabic-books (CC BY 4.0, Hindawi Foundation editions via the Arabic E-Book Corpus) -> norm/ar/open_arabic_books.
Whole books (text_raw = original orthography with diacritics; text_norm is NOT used). One document per book; titles kept in meta."""
import glob, sys, os
import pyarrow.parquet as pq
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normlib import ShardWriter
import arlib
OUT = "/opt/pretrain_next/data500b/norm/ar/open_arabic_books"
if ShardWriter.is_done(OUT, "all"): sys.exit("done")
w = ShardWriter(OUT, source="open_arabic_books", group="ar", license="CC-BY-4.0 (per-book colophon checked by the publisher of the dataset; original text public domain / CC-BY-3.0)",
                repo="Bayanat-Labs/open-arabic-books", config="books (text_raw)", revision="cc-by-4.0 release 2026-11", shard_tag="all",
                selection="all books with non-null text_raw >= 3000 chars, near_duplicate_group null; whole-book documents")
for f in sorted(glob.glob("/opt/pretrain_next/data500b/raw/ar/obooks/data/books/*.parquet")):
    t = pq.read_table(f, columns=["book_id", "title", "authors", "translators", "is_translation", "category_main", "n_words", "text_raw",
                                  "near_duplicate_group", "original_text_status"]).to_pylist()
    for r in t:
        x = r["text_raw"] or ""
        if len(x) < 3000 or r["near_duplicate_group"]: w.reject(); continue
        feat = arlib.features(x)
        w.add(x, "ar", orig_id=r["book_id"], url=None,
              meta=dict(title=r["title"], authors=r["authors"], translators=r["translators"], is_translation=r["is_translation"], category=r["category_main"],
                        n_words=r["n_words"], original_text_status=r["original_text_status"], register="msa_literary", **feat))
w.close(); print(w.stats)
