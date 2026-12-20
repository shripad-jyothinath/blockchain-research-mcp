"""Dense embedding generation and research direction clustering (Lacuna-style)."""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from ..config import RuntimeConfig, load_config
from ..db import connect_rw, rebuild_fts
from ..normalize import safe_json_loads


def _find_minilm_snapshot(model_name: str) -> Path | None:
    """Ensure fastembed model is cached locally and return its snapshot directory."""
    from fastembed import TextEmbedding

    TextEmbedding(model_name=model_name, threads=1)
    for root in (Path("/tmp/fastembed_cache"), Path.home() / ".cache" / "fastembed", Path.home() / ".cache" / "huggingface" / "hub"):
        if root.exists():
            for p in root.rglob("model.onnx"):
                if "MiniLM" in str(p) and (p.parent / "tokenizer.json").exists():
                    return p.parent
    return None


def _embed_openvino_gpu(
    items: list[tuple[int, str]],
    model_name: str,
    mm: np.ndarray,
    done_mask: np.ndarray,
    ckpt_path: Path,
    n_total: int,
    already_done: int,
) -> bool:
    """Accelerate exact MiniLM FP16 embeddings on Intel Arc GPU via OpenVINO AsyncInferQueue."""
    try:
        import openvino as ov
        from tokenizers import Tokenizer
    except ImportError:
        return False

    core = ov.Core()
    if "GPU" not in core.available_devices:
        return False
    snap = _find_minilm_snapshot(model_name)
    if snap is None:
        return False

    tok = Tokenizer.from_file(str(snap / "tokenizer.json"))
    tok.enable_truncation(max_length=128)
    tok.no_padding()

    bs = 64
    buckets = (64, 96, 128)
    compiled_by_len: dict[int, tuple[Any, ov.AsyncInferQueue]] = {}
    print("[embed] Compiling OpenVINO FP16 kernels for Intel Arc GPU (seq=64,96,128)...", flush=True)
    for sl in buckets:
        m = core.read_model(str(snap / "model.onnx"))
        m.reshape({"input_ids": [bs, sl], "attention_mask": [bs, sl], "token_type_ids": [bs, sl]})
        c = core.compile_model(m, "GPU", {"PERFORMANCE_HINT": "THROUGHPUT", "INFERENCE_PRECISION_HINT": "f16"})
        nireq = max(2, int(c.get_property("OPTIMAL_NUMBER_OF_INFER_REQUESTS")))
        compiled_by_len[sl] = (c, ov.AsyncInferQueue(c, nireq))

    t0 = time.time()
    processed = 0
    total_pending = len(items)

    # Group items into super-chunks of 2048 so checkpoints stay frequent
    for chunk_start in range(0, total_pending, 2048):
        chunk = items[chunk_start : chunk_start + 2048]
        texts = [txt for _, txt in chunk]
        orig_positions = [idx for idx, _ in chunk]
        encs = tok.encode_batch(texts)

        # Pad to batches of 64 within tightest bucket
        by_bucket: dict[int, list[tuple[int, list[int], list[int]]]] = {sl: [] for sl in buckets}
        for orig_i, enc in zip(orig_positions, encs):
            L = len(enc.ids)
            sl = 64 if L <= 64 else (96 if L <= 96 else 128)
            by_bucket[sl].append((orig_i, enc.ids, enc.attention_mask))

        for sl in buckets:
            b_items = by_bucket[sl]
            if not b_items:
                continue
            _, iq = compiled_by_len[sl]
            out_slots: list[tuple[list[int], np.ndarray]] = []

            def _cb(req: Any, ud: tuple[list[int], np.ndarray, int]) -> None:
                pos_list, mask_arr, valid_n = ud
                o = req.get_output_tensor(0).data[:valid_n].copy()
                mf = mask_arr[:valid_n, :, None].astype(np.float32)
                emb = (o * mf).sum(axis=1) / np.clip(mf.sum(axis=1), 1e-9, None)
                norms = np.linalg.norm(emb, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                emb /= norms
                out_slots.append((pos_list, emb.astype(np.float16)))

            iq.set_callback(_cb)
            for b_off in range(0, len(b_items), bs):
                batch = b_items[b_off : b_off + bs]
                valid_n = len(batch)
                ids_arr = np.zeros((bs, sl), dtype=np.int64)
                mask_arr = np.zeros((bs, sl), dtype=np.int64)
                ttype_arr = np.zeros((bs, sl), dtype=np.int64)
                pos_list: list[int] = []
                for row_j, (oi, eids, emask) in enumerate(batch):
                    pos_list.append(oi)
                    ids_arr[row_j, : len(eids)] = eids
                    mask_arr[row_j, : len(emask)] = emask
                iq.start_async(
                    {"input_ids": ids_arr, "attention_mask": mask_arr, "token_type_ids": ttype_arr},
                    userdata=(pos_list, mask_arr, valid_n),
                )
            iq.wait_all()

            for pos_list, emb_f16 in out_slots:
                mm[pos_list] = emb_f16
                done_mask[pos_list] = True

        processed += len(chunk)
        mm.flush()
        ckpt_path.write_text(json.dumps(np.flatnonzero(done_mask).tolist()), encoding="utf-8")
        elapsed = time.time() - t0
        rate = processed / max(elapsed, 0.1)
        eta = (total_pending - processed) / max(rate, 0.1)
        total_done = already_done + processed
        print(
            f"[embed:GPU] {total_done}/{n_total} ({100*total_done/n_total:.1f}%) | {rate:.1f} docs/s | ETA {eta/60:.1f}m",
            flush=True,
        )

    return True


def build_embeddings(config: RuntimeConfig, batch_size: int = 32, parallel: int = 6) -> tuple[Path, Path]:
    """Compute normalized float16 embeddings for all papers in SQLite (resumable, zero-respawn)."""
    from fastembed import TextEmbedding

    conn = connect_rw(config.db_path)
    rows = conn.execute(
        "SELECT paper_id, title, concepts_text, abstract FROM papers ORDER BY rowid ASC"
    ).fetchall()
    conn.close()

    n = len(rows)
    if n == 0:
        raise RuntimeError("No papers found in database to embed.")

    paper_ids = [r["paper_id"] for r in rows]

    if config.embeddings_path.exists() and config.paper_ids_path.exists():
        existing = np.load(str(config.embeddings_path), mmap_mode="r")
        old_ids = json.loads(config.paper_ids_path.read_text(encoding="utf-8"))
        if existing.shape == (n, 384) and old_ids == paper_ids:
            print(f"Embeddings already up-to-date ({n} x 384)", flush=True)
            return config.embeddings_path, config.paper_ids_path

    tmp_path = config.embeddings_path.with_suffix(".tmp.npy")
    ckpt_path = config.embeddings_path.with_suffix(".ckpt")

    # Resume safely from prior embeddings.f16.npy or tmp memmap by paper_id mapping
    done_mask = np.zeros(n, dtype=bool)
    mm = None

    if config.embeddings_path.exists() and config.paper_ids_path.exists() and not tmp_path.exists():
        try:
            old_emb = np.load(str(config.embeddings_path), mmap_mode="r")
            old_ids = json.loads(config.paper_ids_path.read_text(encoding="utf-8"))
            if len(old_ids) == old_emb.shape[0] and old_emb.shape[1] == 384:
                old_map = {pid: idx for idx, pid in enumerate(old_ids)}
                mm = np.lib.format.open_memmap(str(tmp_path), mode="w+", dtype=np.float16, shape=(n, 384))
                copied = 0
                for new_i, pid in enumerate(paper_ids):
                    oi = old_map.get(pid)
                    if oi is not None:
                        mm[new_i] = old_emb[oi]
                        done_mask[new_i] = True
                        copied += 1
                mm.flush()
                print(f"[embed] Carried over {copied}/{n} existing embeddings.", flush=True)
        except Exception:
            mm = None
            done_mask[:] = False

    config.paper_ids_path.write_text(json.dumps(paper_ids), encoding="utf-8")

    if mm is None and tmp_path.exists():
        try:
            prev = np.load(str(tmp_path), mmap_mode="r")
            if prev.shape == (n, 384):
                if ckpt_path.exists():
                    done_indices = json.loads(ckpt_path.read_text(encoding="utf-8"))
                    done_mask[done_indices] = True
                else:
                    for s in range(0, n, 4096):
                        e = min(n, s + 4096)
                        done_mask[s:e] = np.any(prev[s:e] != 0, axis=1)
        except Exception:
            done_mask[:] = False

    already_done = int(done_mask.sum())
    if mm is None:
        if already_done > 0 and tmp_path.exists():
            mm = np.load(str(tmp_path), mmap_mode="r+")
            print(f"[embed] Resuming with {already_done}/{n} embeddings already saved.", flush=True)
        else:
            mm = np.lib.format.open_memmap(str(tmp_path), mode="w+", dtype=np.float16, shape=(n, 384))

    pending_indices = np.flatnonzero(~done_mask).tolist()
    if pending_indices:
        # Build texts and sort by text length to eliminate transformer padding waste
        items: list[tuple[int, str]] = []
        for i in pending_indices:
            r = rows[i]
            t = r["title"] or ""
            c = r["concepts_text"] or ""
            a = (r["abstract"] or "")[:450]
            txt = f"{t}. {c}. {a}" if c else f"{t}. {a}"
            items.append((i, txt))
        items.sort(key=lambda x: len(x[1]))

        used_gpu = _embed_openvino_gpu(items, config.embedding_model, mm, done_mask, ckpt_path, n, already_done)
        if not used_gpu:
            model = TextEmbedding(model_name=config.embedding_model, threads=2)
            t0 = time.time()
            processed = 0
            total_pending = len(items)
            buf_vecs: list[Any] = []
            buf_pos: list[int] = []

            def flush_buf() -> None:
                if not buf_vecs:
                    return
                arr = np.asarray(buf_vecs, dtype=np.float32)
                norms = np.linalg.norm(arr, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                arr /= norms
                mm[buf_pos] = arr.astype(np.float16)
                done_mask[buf_pos] = True
                buf_vecs.clear()
                buf_pos.clear()

            # Single persistent worker pool across ALL remaining papers (no respawn overhead!)
            gen = model.embed((txt for _, txt in items), batch_size=batch_size, parallel=parallel)
            for (orig_idx, _), vec in zip(items, gen):
                buf_vecs.append(vec)
                buf_pos.append(orig_idx)
                processed += 1
                if len(buf_vecs) >= 2000:
                    flush_buf()
                    mm.flush()
                    ckpt_path.write_text(json.dumps(np.flatnonzero(done_mask).tolist()), encoding="utf-8")
                    elapsed = time.time() - t0
                    rate = processed / max(elapsed, 0.1)
                    eta = (total_pending - processed) / max(rate, 0.1)
                    total_done = already_done + processed
                    print(
                        f"[embed] {total_done}/{n} ({100*total_done/n:.1f}%) | {rate:.1f} docs/s | ETA {eta/60:.1f}m",
                        flush=True,
                    )

            if buf_vecs:
                flush_buf()

    mm.flush()
    del mm
    if ckpt_path.exists():
        ckpt_path.unlink()
    tmp_path.replace(config.embeddings_path)
    print(f"[embed] Done {n} papers -> {config.embeddings_path}", flush=True)
    return config.embeddings_path, config.paper_ids_path


def _clean_phrase(p: str) -> str:
    return " ".join(w.capitalize() if len(w) > 3 and not w.isupper() else w for w in p.split())


def build_directions(config: RuntimeConfig, n_clusters: int | None = None) -> None:
    """Cluster papers into coherent blockchain Research Directions and build direction summaries."""
    conn = connect_rw(config.db_path)
    paper_ids = json.loads(config.paper_ids_path.read_text(encoding="utf-8"))
    emb_f16 = np.load(str(config.embeddings_path), mmap_mode="r")
    n = len(paper_ids)
    assert emb_f16.shape[0] == n

    if n_clusters is None:
        n_clusters = max(20, min(600, n // 275))

    print(f"[cluster] Clustering {n} papers into {n_clusters} research directions...", flush=True)
    emb_f32 = np.asarray(emb_f16, dtype=np.float32)
    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        batch_size=min(4096, max(256, n // 10)),
        n_init=3,
        max_iter=150,
        random_state=42,
    )
    labels = kmeans.fit_predict(emb_f32)
    centroids = kmeans.cluster_centers_
    c_norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    c_norms[c_norms == 0] = 1.0
    centroids /= c_norms

    # Cosine similarity to assigned centroid
    sims = np.einsum("ij,ij->i", emb_f32, centroids[labels])

    print("[cluster] Updating paper cluster assignments...", flush=True)
    cur = conn.cursor()
    cur.executemany(
        "UPDATE papers SET cluster_id = ?, cluster_dist = ? WHERE paper_id = ?",
        [(int(lbl), float(sim), pid) for pid, lbl, sim in zip(paper_ids, labels, sims)],
    )
    conn.commit()

    # Load all papers grouped by cluster for rich direction summarization
    print("[cluster] Summarizing directions...", flush=True)
    rows = cur.execute(
        """
        SELECT paper_id, title, year, citations, venue_key, venue_name,
               categories_json, concepts_json, authors_json, cluster_id, cluster_dist
        FROM papers
        WHERE cluster_id IS NOT NULL
        """
    ).fetchall()

    by_cluster: dict[int, list[sqlite3.Row]] = {}
    for r in rows:
        by_cluster.setdefault(int(r["cluster_id"]), []).append(r)

    # Build per-cluster representative document for TF-IDF label extraction
    active_cids = sorted(cid for cid, items in by_cluster.items() if len(items) >= 3)
    cluster_docs = []
    for cid in active_cids:
        # Use top-50 central/cited titles in cluster so labels stay crisp
        top_items = sorted(by_cluster[cid], key=lambda x: (x["cluster_dist"] or 0.0) + 0.05 * np.log1p(x["citations"]), reverse=True)[:60]
        doc = " . ".join(f"{it['title']}" for it in top_items)
        cluster_docs.append(doc)

    vec = TfidfVectorizer(
        ngram_range=(1, 3),
        stop_words="english",
        max_features=25000,
        min_df=1,
        max_df=0.35,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]{1,}\b",
    )
    tfidf = vec.fit_transform(cluster_docs)
    terms = np.array(vec.get_feature_names_out())

    # Neighbor direction similarity matrix
    centroid_sim = centroids @ centroids.T

    cur.execute("DELETE FROM directions")
    dir_rows = []
    for pos, cid in enumerate(active_cids):
        items = by_cluster[cid]
        # Top TF-IDF phrases avoiding redundant substrings
        row_scores = tfidf[pos].toarray().ravel()
        top_idx = np.argsort(-row_scores)[:30]
        phrases: list[str] = []
        for ti in top_idx:
            if row_scores[ti] <= 0:
                break
            cand = terms[ti]
            # Avoid adding substring/superstring duplicates
            if any(cand in existing or existing in cand for existing in phrases):
                continue
            phrases.append(cand)
            if len(phrases) >= 8:
                break

        # Category & concept aggregation
        cat_counts: Counter[str] = Counter()
        concept_counts: Counter[str] = Counter()
        author_stats: dict[str, dict[str, Any]] = {}
        venue_counts: Counter[str] = Counter()
        year_counts: Counter[int] = Counter()
        total_cites = 0

        for it in items:
            cites = int(it["citations"] or 0)
            total_cites += cites
            if it["year"]:
                year_counts[int(it["year"])] += 1
            if it["venue_name"]:
                venue_counts[it["venue_name"]] += 1
            for cat in safe_json_loads(it["categories_json"], []):
                cat_counts[cat] += 1
            for cpt in safe_json_loads(it["concepts_json"], []):
                cname = cpt.get("name")
                if cname and cname.lower() not in {"blockchain", "computer science"}:
                    concept_counts[cname] += 1
            for au in safe_json_loads(it["authors_json"], [])[:6]:
                aid = au.get("id")
                aname = au.get("name")
                if not aid or not aname:
                    continue
                st = author_stats.setdefault(aid, {"id": aid, "name": aname, "papers": 0, "citations": 0})
                st["papers"] += 1
                st["citations"] += cites

        top_cats = [c for c, _ in cat_counts.most_common(4)]
        top_concepts = [c for c, _ in concept_counts.most_common(12)]
        lead_phrases = [_clean_phrase(p) for p in phrases[:3]]
        title = " & ".join(lead_phrases[:2]) if lead_phrases else (top_concepts[0] if top_concepts else f"Blockchain Direction {cid}")
        if len(lead_phrases) >= 3:
            title = f"{lead_phrases[0]}: {lead_phrases[1]} and {lead_phrases[2]}"

        top_authors = sorted(author_stats.values(), key=lambda x: (x["papers"], x["citations"]), reverse=True)[:10]
        top_venues = [{"name": v, "count": cnt} for v, cnt in venue_counts.most_common(8)]
        top_cited = sorted(items, key=lambda x: x["citations"], reverse=True)[:5]
        recent_items = sorted([x for x in items if (x["year"] or 0) >= 2024], key=lambda x: (x["year"] or 0, x["citations"]), reverse=True)[:4]

        # Adjacent clusters
        nbr_indices = np.argsort(-centroid_sim[cid])
        neighbors = []
        active_set = set(active_cids)
        for ni in nbr_indices:
            ni_int = int(ni)
            if ni_int != cid and ni_int in active_set:
                neighbors.append({"cluster_id": ni_int, "similarity": round(float(centroid_sim[cid, ni_int]), 4)})
                if len(neighbors) >= 6:
                    break

        md_lines = [
            f"# {title}",
            "",
            f"A research direction comprising **{len(items)} papers** ({total_cites:,} total citations) across domains: {', '.join(top_cats)}.",
            "",
            "## Core Themes & Concepts",
            ", ".join(phrases[:8] or top_concepts[:8]) + ".",
            "",
            "## Foundational & High-Impact Papers",
        ]
        for p in top_cited:
            md_lines.append(f"- **{p['title']}** ({p['year'] or 'n/a'}, {p['venue_name'] or 'preprint'}, {p['citations']} citations) — `{p['paper_id']}`")
        if recent_items:
            md_lines.append("")
            md_lines.append("## Recent Frontier Work (2024–2026)")
            for p in recent_items:
                md_lines.append(f"- **{p['title']}** ({p['year']}, {p['venue_name'] or 'preprint'}, {p['citations']} citations) — `{p['paper_id']}`")
        if top_authors:
            md_lines.append("")
            md_lines.append("## Leading Researchers")
            md_lines.append(", ".join(f"{a['name']} ({a['papers']} papers)" for a in top_authors[:6]))

        dir_rows.append(
            (
                cid,
                title,
                "\n".join(md_lines),
                json.dumps(phrases + [c for c in top_concepts if c.lower() not in {p.lower() for p in phrases}][:8]),
                " ; ".join(phrases + top_concepts[:10]),
                json.dumps(top_cats),
                len(items),
                total_cites,
                json.dumps(top_authors),
                json.dumps(top_venues),
                json.dumps({str(y): c for y, c in sorted(year_counts.items())}),
                json.dumps(neighbors),
            )
        )

    cur.executemany(
        """
        INSERT INTO directions (
            cluster_id, title, summary_markdown, top_concepts_json, top_concepts_text,
            categories_json, n_papers, total_citations, top_authors_json,
            top_venues_json, year_counts_json, neighbors_json
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        dir_rows,
    )
    # Second pass: enrich neighbor entries with neighbor titles
    id_to_title = {r[0]: r[1] for r in dir_rows}
    for cid, _, _, _, _, _, _, _, _, _, _, nbr_json in dir_rows:
        nbrs = json.loads(nbr_json)
        for nb in nbrs:
            nb["title"] = id_to_title.get(nb["cluster_id"], f"Direction {nb['cluster_id']}")
        cur.execute("UPDATE directions SET neighbors_json = ? WHERE cluster_id = ?", (json.dumps(nbrs), cid))

    cur.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('total_directions', ?)", (str(len(dir_rows)),))
    conn.commit()
    rebuild_fts(conn)
    conn.close()
    print(f"[cluster] Built {len(dir_rows)} research directions successfully.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build embeddings and research directions.")
    parser.add_argument("--clusters", type=int, default=None)
    parser.add_argument("--parallel", type=int, default=6)
    args = parser.parse_args()

    cfg = load_config()
    build_embeddings(cfg, parallel=args.parallel)
    build_directions(cfg, n_clusters=args.clusters)


if __name__ == "__main__":
    main()
