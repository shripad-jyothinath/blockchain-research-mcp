"""Build a Turso/libSQL upload file with a native F32_BLOB vector table from local artifacts."""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

import numpy as np

from ..config import load_config


def build_turso_upload_file(
    out_path: Path,
    *,
    db_path: Path | None = None,
    embeddings_path: Path | None = None,
    paper_ids_path: Path | None = None,
    force: bool = False,
) -> Path:
    cfg = load_config()
    src_db = (db_path or cfg.db_path).expanduser().resolve()
    src_emb = (embeddings_path or cfg.embeddings_path).expanduser().resolve()
    src_ids = (paper_ids_path or cfg.paper_ids_path).expanduser().resolve()
    out = out_path.expanduser().resolve()

    if not src_db.exists():
        raise FileNotFoundError(f"SQLite database not found: {src_db}")
    if not src_emb.exists() or not src_ids.exists():
        raise FileNotFoundError("Embeddings (.npy) and paper_ids.json are required.")
    if out.exists():
        if not force:
            raise FileExistsError(f"Output already exists: {out} (pass --force to overwrite)")
        out.unlink()
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"[export] Copying {src_db} -> {out} (SQLite online backup)...")
    src = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True)
    dst = sqlite3.connect(str(out))
    src.backup(dst)
    src.close()
    dst.close()

    emb = np.load(str(src_emb), mmap_mode="r")
    with open(src_ids, "r", encoding="utf-8") as f:
        paper_ids = json.load(f)
    if emb.ndim != 2 or emb.shape[1] != 384:
        raise ValueError(f"Expected (N, 384) embeddings, got {emb.shape}")
    if emb.shape[0] != len(paper_ids):
        raise ValueError(f"Embedding rows ({emb.shape[0]}) != paper_ids ({len(paper_ids)})")

    conn = sqlite3.connect(str(out))
    conn.execute("PRAGMA journal_mode=DELETE")
    cur = conn.execute("SELECT COUNT(*) FROM papers")
    n_papers = int(cur.fetchone()[0])
    if n_papers != len(paper_ids):
        print(f"[export] Note: papers={n_papers}, embeddings={len(paper_ids)}")
    conn.execute("DROP TABLE IF EXISTS paper_vectors")
    conn.execute(
        "CREATE TABLE paper_vectors (paper_id TEXT PRIMARY KEY, embedding F32_BLOB(384) NOT NULL)"
    )

    t0 = time.time()
    batch: list[tuple[str, bytes]] = []
    for i, pid in enumerate(paper_ids):
        vec = np.asarray(emb[i], dtype=np.float32)
        batch.append((pid, vec.astype("<f4").tobytes()))
        if len(batch) >= 2000:
            conn.executemany("INSERT INTO paper_vectors VALUES (?, ?)", batch)
            conn.commit()
            batch.clear()
            if (i + 1) % 20000 == 0:
                print(f"[export]   inserted {i + 1}/{len(paper_ids)} vectors ({time.time() - t0:.1f}s)", flush=True)
    if batch:
        conn.executemany("INSERT INTO paper_vectors VALUES (?, ?)", batch)
        conn.commit()
    print(f"[export] Inserted {len(paper_ids)} vectors in {time.time() - t0:.1f}s")

    print("[export] Vacuuming (this repacks the database)...")
    t0 = time.time()
    conn.execute("VACUUM")
    conn.commit()
    print(f"[export] Vacuum done in {time.time() - t0:.1f}s")

    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()

    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"[export] Ready: {out} ({size_mb:.1f} MB). Upload with: turso db create blockchain-research --from-file {out}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a Turso-ready SQLite upload file with native vectors.")
    parser.add_argument("--out", default="data/turso_upload.db", help="Output SQLite file path.")
    parser.add_argument("--db", help="Source SQLite database path.")
    parser.add_argument("--embeddings", help="Source embeddings.f16.npy path.")
    parser.add_argument("--paper-ids", help="Source paper_ids.json path.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing output.")
    args = parser.parse_args(argv)
    build_turso_upload_file(
        Path(args.out),
        db_path=Path(args.db) if args.db else None,
        embeddings_path=Path(args.embeddings) if args.embeddings else None,
        paper_ids_path=Path(args.paper_ids) if args.paper_ids else None,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
