"""Hybrid lexical (FTS5 BM25) + dense semantic + reputation search engine."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from typing import Any

import numpy as np

from .db import CorpusStore
from .errors import ValidationError
from .normalize import (
    parse_date_bound,
    parse_paper_lookup,
    safe_json_loads,
    truncate_snippet,
)

VALID_SEARCH_TYPES = {"all", "paper", "cluster", "author", "venue", "institution", "resource"}
VALID_PROFILES = {"default", "lexical", "semantic", "bm25", "bm25_title_abstract"}
VALID_SORTS = {"relevance", "citations", "year_desc", "year_asc", "linked"}


def _build_fts_queries(query: str) -> tuple[str, str]:
    """Build safe FTS5 (AND_query, OR_query) from arbitrary user query text."""
    # Preserve quoted phrases or tokenize cleanly
    tokens = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", query)
    if not tokens:
        return "", ""
    quoted = [f'"{t}"' for t in tokens[:14]]
    and_q = " ".join(quoted)
    or_q = " OR ".join(quoted)
    return and_q, or_q


def _format_paper_row(r: sqlite3.Row, score: float | None = None, include_snippet: bool = False) -> dict[str, Any]:
    cats = safe_json_loads(r["categories_json"], [])
    authors = safe_json_loads(r["authors_json"], [])
    out: dict[str, Any] = {
        "type": "paper",
        "id": r["paper_id"],
        "title": r["title"],
        "year": r["year"],
        "published_date": r["published_date"],
        "venue": r["venue_name"] or None,
        "venue_key": r["venue_key"] or None,
        "venue_tier": r["venue_tier"],
        "citations": int(r["citations"] or 0),
        "categories": cats,
        "authors": [{"id": a.get("id"), "name": a.get("name")} for a in authors[:5]],
        "has_code": bool(r["has_code"]),
        "cluster_id": r["cluster_id"],
        "identifiers": {
            k: v
            for k, v in {
                "doi": r["doi"],
                "arxiv_id": r["arxiv_id"],
                "iacr_id": r["iacr_id"],
                "openalex_id": r["openalex_id"],
                "url": r["primary_url"],
                "pdf_url": r["pdf_url"],
            }.items()
            if v
        },
    }
    if score is not None:
        out["score"] = round(float(score), 4)
    if include_snippet:
        out["abstract_snippet"] = truncate_snippet(r["abstract"], 320)
    return out


def _lookup_exact_paper(conn: sqlite3.Connection, query: str) -> sqlite3.Row | None:
    parsed = parse_paper_lookup(query)
    kind, val = parsed["kind"], parsed["value"]
    if kind == "paper_id" and val.startswith("bcp_"):
        return conn.execute("SELECT * FROM papers WHERE paper_id = ? LIMIT 1", (val,)).fetchone()
    if kind == "doi":
        return conn.execute("SELECT * FROM papers WHERE doi = ? LIMIT 1", (val,)).fetchone()
    if kind == "arxiv":
        return conn.execute("SELECT * FROM papers WHERE arxiv_id = ? LIMIT 1", (val,)).fetchone()
    if kind == "iacr":
        return conn.execute("SELECT * FROM papers WHERE iacr_id = ? LIMIT 1", (val,)).fetchone()
    return None


def _build_filter_sql(
    *,
    author_id: str | None,
    date_from: str | None,
    date_to: str | None,
    venue: str | None,
    category: str | None,
    min_citations: int | None,
    has_code: bool,
    alias: str = "p",
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if author_id:
        clauses.append(
            f"EXISTS (SELECT 1 FROM paper_authors pa WHERE pa.paper_id = {alias}.paper_id AND pa.author_id = ?)"
        )
        params.append(author_id.strip())
    if date_from:
        df = parse_date_bound(date_from, is_end=False)
        clauses.append(f"COALESCE({alias}.published_date, printf('%04d-01-01', {alias}.year)) >= ?")
        params.append(df)
    if date_to:
        dt = parse_date_bound(date_to, is_end=True)
        clauses.append(f"COALESCE({alias}.published_date, printf('%04d-12-31', {alias}.year)) <= ?")
        params.append(dt)
    if venue:
        v = venue.strip()
        clauses.append(f"({alias}.venue_key = ? OR LOWER({alias}.venue_name) LIKE ?)")
        params.extend([v, f"%{v.lower()}%"])
    if category:
        clauses.append(f"{alias}.categories_json LIKE ?")
        params.append(f'%"{category.strip().lower()}"%')
    if min_citations is not None and min_citations > 0:
        clauses.append(f"{alias}.citations >= ?")
        params.append(int(min_citations))
    if has_code:
        clauses.append(f"{alias}.has_code = 1")
    if not clauses:
        return "", params
    return " AND " + " AND ".join(clauses), params


def _fts_paper_candidates(
    conn: sqlite3.Connection,
    query: str,
    filter_sql: str,
    filter_params: list[Any],
    weights: tuple[float, float, float, float, float],
    limit: int,
    offset: int,
    sort: str,
) -> tuple[list[tuple[sqlite3.Row, float]], int]:
    and_q, or_q = _build_fts_queries(query)
    if not and_q:
        return [], 0

    order_expr = {
        "relevance": "bm25_score ASC",
        "citations": "p.citations DESC, bm25_score ASC",
        "year_desc": "COALESCE(p.year, 0) DESC, p.citations DESC",
        "year_asc": "COALESCE(p.year, 9999) ASC, p.citations DESC",
    }[sort]

    w_sql = f"bm25(papers_fts, {weights[0]}, {weights[1]}, {weights[2]}, {weights[3]}, {weights[4]})"

    for fts_q in (and_q, or_q):
        count_sql = f"""
            SELECT COUNT(*) FROM papers_fts
            JOIN papers p ON p.rowid = papers_fts.rowid
            WHERE papers_fts MATCH ? {filter_sql}
        """
        total = int(conn.execute(count_sql, [fts_q, *filter_params]).fetchone()[0])
        if total > 0:
            sql = f"""
                SELECT p.*, ({w_sql}) AS bm25_score
                FROM papers_fts
                JOIN papers p ON p.rowid = papers_fts.rowid
                WHERE papers_fts MATCH ? {filter_sql}
                ORDER BY {order_expr}
                LIMIT ? OFFSET ?
            """
            rows = conn.execute(sql, [fts_q, *filter_params, limit, offset]).fetchall()
            # Convert negative BM25 (lower is better in SQLite FTS5) to positive relevance
            return [(r, max(0.0, -float(r["bm25_score"]))) for r in rows], total
        if fts_q == or_q:
            break
    return [], 0


def _semantic_paper_search_remote(
    store: CorpusStore,
    conn: sqlite3.Connection,
    query: str,
    filter_sql: str,
    filter_params: list[Any],
    limit: int,
    offset: int,
) -> tuple[list[tuple[sqlite3.Row, float]], int]:
    qvec = store.embed_query(query)
    qjson = json.dumps([float(x) for x in qvec.tolist()])
    pool_k = min(1000, max(400, (limit + offset) * 12))
    cand_rows = conn.execute(
        """
        SELECT pv.paper_id AS paper_id, vector_distance_cos(pv.embedding, vector32(?)) AS dist
        FROM paper_vectors pv
        ORDER BY dist ASC
        LIMIT ?
        """,
        (qjson, pool_k),
    ).fetchall()
    if not cand_rows:
        return [], 0

    sim_by_id = {str(r["paper_id"]): 1.0 - float(r["dist"]) for r in cand_rows}
    cand_ids = list(sim_by_id.keys())

    rows: list[Any] = []
    chunk = 400
    for start in range(0, len(cand_ids), chunk):
        part = cand_ids[start : start + chunk]
        ph = ",".join("?" for _ in part)
        rows.extend(
            conn.execute(
                f"SELECT * FROM papers p WHERE p.paper_id IN ({ph}) {filter_sql}",
                [*part, *filter_params],
            ).fetchall()
        )
    scored = sorted(
        ((r, sim_by_id.get(str(r["paper_id"]), 0.0)) for r in rows),
        key=lambda x: x[1],
        reverse=True,
    )
    return scored[offset : offset + limit], len(scored)


def _semantic_paper_search(
    store: CorpusStore,
    conn: sqlite3.Connection,
    query: str,
    filter_sql: str,
    filter_params: list[Any],
    limit: int,
    offset: int,
) -> tuple[list[tuple[sqlite3.Row, float]], int]:
    if store.is_remote:
        return _semantic_paper_search_remote(store, conn, query, filter_sql, filter_params, limit, offset)
    emb, paper_ids, _ = store.load_vectors()
    qvec = store.embed_query(query)
    # Chunked float16 -> float32 dot product over all corpus vectors
    n = emb.shape[0]
    sims = np.empty(n, dtype=np.float32)
    chunk = 50000
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        sims[start:end] = np.asarray(emb[start:end], dtype=np.float32) @ qvec

    # Pull top candidate pool so post-filtering still yields full requested window
    pool_k = min(n, max(400, (limit + offset) * 12))
    top_idx = np.argpartition(-sims, pool_k - 1)[:pool_k]
    top_idx = top_idx[np.argsort(-sims[top_idx])]

    cand_ids = [paper_ids[int(i)] for i in top_idx]
    sim_by_id = {paper_ids[int(i)]: float(sims[int(i)]) for i in top_idx}

    placeholders = ",".join("?" for _ in cand_ids)
    sql = f"SELECT * FROM papers p WHERE p.paper_id IN ({placeholders}) {filter_sql}"
    rows = conn.execute(sql, [*cand_ids, *filter_params]).fetchall()
    scored = sorted(
        [(r, sim_by_id[r["paper_id"]]) for r in rows],
        key=lambda x: x[1],
        reverse=True,
    )
    total_approx = len(scored)
    return scored[offset : offset + limit], total_approx


def search_papers(
    store: CorpusStore,
    *,
    query: str,
    limit: int = 10,
    offset: int = 0,
    author_id: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    venue: str | None = None,
    category: str | None = None,
    sort: str = "relevance",
    ranking_profile: str = "default",
    min_citations: int | None = None,
    has_code: bool = False,
    include_snippet: bool = False,
) -> dict[str, Any]:
    conn = store.get_conn()
    exact = _lookup_exact_paper(conn, query)
    if exact is not None:
        return {
            "query": query,
            "type_filter": "paper",
            "ranking_profile": "exact_identifier",
            "total_results": 1,
            "results": [_format_paper_row(exact, score=100.0, include_snippet=include_snippet)],
        }

    filter_sql, filter_params = _build_filter_sql(
        author_id=author_id,
        date_from=date_from,
        date_to=date_to,
        venue=venue,
        category=category,
        min_citations=min_citations,
        has_code=has_code,
    )

    if ranking_profile == "semantic":
        if sort in ("year_desc", "year_asc"):
            raise ValidationError(
                "Year sorting cannot be combined with ranking_profile='semantic'; "
                "use date_from/date_to to constrain recency."
            )
        if not store.has_vectors():
            raise ValidationError("Semantic embeddings are not built yet; use ranking_profile='bm25'.")
        scored, total = _semantic_paper_search(store, conn, query, filter_sql, filter_params, limit, offset)
        return {
            "query": query,
            "type_filter": "paper",
            "ranking_profile": "semantic",
            "total_results": total,
            "results": [_format_paper_row(r, score=sc, include_snippet=include_snippet) for r, sc in scored],
        }

    if ranking_profile in ("bm25", "lexical", "bm25_title_abstract") or sort in ("citations", "year_desc", "year_asc") or not store.has_vectors():
        weights = (4.5, 1.5, 2.0, 0.0, 0.0) if ranking_profile == "bm25_title_abstract" else (4.0, 2.0, 1.2, 0.8, 0.6)
        scored, total = _fts_paper_candidates(conn, query, filter_sql, filter_params, weights, limit, offset, sort)
        return {
            "query": query,
            "type_filter": "paper",
            "ranking_profile": ranking_profile if ranking_profile != "default" else "bm25",
            "total_results": total,
            "results": [_format_paper_row(r, score=sc, include_snippet=include_snippet) for r, sc in scored],
        }

    # Default hybrid ranker: fuse top-200 lexical BM25 + top-200 dense semantic + log-citation & venue tier prior
    lex_scored, lex_total = _fts_paper_candidates(
        conn, query, filter_sql, filter_params, (4.0, 2.0, 1.2, 0.8, 0.6), 200, 0, "relevance"
    )
    sem_scored, _ = _semantic_paper_search(store, conn, query, filter_sql, filter_params, 200, 0)

    # Reciprocal Rank Fusion + Semantic Cosine + Reputation/Citation Signal
    fused: dict[str, tuple[sqlite3.Row, float]] = {}
    for rank, (row, bm) in enumerate(lex_scored):
        pid = row["paper_id"]
        rrf = 1.0 / (40.0 + rank + 1)
        rep = float(row["reputation_score"] or 0.0) * 0.004
        fused[pid] = (row, rrf * 1.4 + rep)

    for rank, (row, cos_sim) in enumerate(sem_scored):
        pid = row["paper_id"]
        rrf = 1.0 / (40.0 + rank + 1)
        prev_sc = fused[pid][1] if pid in fused else float(row["reputation_score"] or 0.0) * 0.004
        fused[pid] = (row, prev_sc + rrf * 1.2 + max(0.0, cos_sim) * 0.03)

    ranked = sorted(fused.values(), key=lambda x: x[1], reverse=True)
    window = ranked[offset : offset + limit]
    return {
        "query": query,
        "type_filter": "paper",
        "ranking_profile": "hybrid_lexical_semantic",
        "total_results": max(lex_total, len(ranked)),
        "results": [_format_paper_row(r, score=sc * 100.0, include_snippet=include_snippet) for r, sc in window],
    }


def search_directions(conn: sqlite3.Connection, query: str, limit: int, offset: int) -> tuple[list[dict[str, Any]], int]:
    and_q, or_q = _build_fts_queries(query)
    if not and_q:
        return [], 0
    for fts_q in (and_q, or_q):
        total = int(
            conn.execute(
                "SELECT COUNT(*) FROM directions_fts JOIN directions d ON d.rowid = directions_fts.rowid WHERE directions_fts MATCH ?",
                (fts_q,),
            ).fetchone()[0]
        )
        if total > 0:
            rows = conn.execute(
                """
                SELECT d.*, -bm25(directions_fts, 4.0, 2.0, 1.0) AS score
                FROM directions_fts
                JOIN directions d ON d.rowid = directions_fts.rowid
                WHERE directions_fts MATCH ?
                ORDER BY score DESC
                LIMIT ? OFFSET ?
                """,
                (fts_q, limit, offset),
            ).fetchall()
            out = [
                {
                    "type": "cluster",
                    "id": str(r["cluster_id"]),
                    "cluster_id": int(r["cluster_id"]),
                    "title": r["title"],
                    "score": round(max(0.0, float(r["score"])), 4),
                    "n_papers": int(r["n_papers"]),
                    "total_citations": int(r["total_citations"]),
                    "categories": safe_json_loads(r["categories_json"], []),
                    "top_concepts": safe_json_loads(r["top_concepts_json"], [])[:8],
                }
                for r in rows
            ]
            return out, total
    return [], 0


def search_entities(
    conn: sqlite3.Connection,
    *,
    entity_type: str,
    query: str,
    limit: int,
    offset: int,
    sort: str = "relevance",
) -> tuple[list[dict[str, Any]], int]:
    q = query.strip().lower()
    like = f"%{q}%"

    if entity_type == "author":
        total = int(conn.execute("SELECT COUNT(*) FROM authors WHERE LOWER(name) LIKE ? AND paper_count > 0", (like,)).fetchone()[0])
        rows = conn.execute(
            """
            SELECT * FROM authors
            WHERE LOWER(name) LIKE ? AND paper_count > 0
            ORDER BY CASE WHEN LOWER(name) = ? THEN 0 WHEN LOWER(name) LIKE ? THEN 1 ELSE 2 END, total_citations DESC, paper_count DESC
            LIMIT ? OFFSET ?
            """,
            (like, q, f"{q}%", limit, offset),
        ).fetchall()
        return [
            {
                "type": "author",
                "id": r["author_id"],
                "name": r["name"],
                "institution": r["last_institution_name"],
                "paper_count": int(r["paper_count"]),
                "total_citations": int(r["total_citations"]),
            }
            for r in rows
        ], total

    if entity_type == "venue":
        total = int(conn.execute("SELECT COUNT(*) FROM venues WHERE LOWER(name) LIKE ? AND paper_count > 0", (like,)).fetchone()[0])
        rows = conn.execute(
            """
            SELECT * FROM venues
            WHERE LOWER(name) LIKE ? AND paper_count > 0
            ORDER BY total_citations DESC, paper_count DESC
            LIMIT ? OFFSET ?
            """,
            (like, limit, offset),
        ).fetchall()
        return [
            {
                "type": "venue",
                "id": r["venue_key"],
                "venue_key": r["venue_key"],
                "name": r["name"],
                "venue_type": r["venue_type"],
                "publisher": r["publisher"],
                "tier": r["tier"],
                "h_index": int(r["h_index"]),
                "paper_count": int(r["paper_count"]),
                "total_citations": int(r["total_citations"]),
            }
            for r in rows
        ], total

    if entity_type == "institution":
        total = int(conn.execute("SELECT COUNT(*) FROM institutions WHERE LOWER(name) LIKE ? AND paper_count > 0", (like,)).fetchone()[0])
        rows = conn.execute(
            """
            SELECT * FROM institutions
            WHERE LOWER(name) LIKE ? AND paper_count > 0
            ORDER BY total_citations DESC, paper_count DESC
            LIMIT ? OFFSET ?
            """,
            (like, limit, offset),
        ).fetchall()
        return [
            {
                "type": "institution",
                "id": r["institution_id"],
                "name": r["name"],
                "country_code": r["country_code"],
                "inst_type": r["inst_type"],
                "paper_count": int(r["paper_count"]),
                "total_citations": int(r["total_citations"]),
            }
            for r in rows
        ], total

    if entity_type == "resource":
        order = "linked_paper_count DESC, title ASC" if sort in ("linked", "popular") else "CASE WHEN LOWER(title) LIKE ? THEN 0 ELSE 1 END, linked_paper_count DESC"
        total = int(
            conn.execute(
                "SELECT COUNT(*) FROM resources WHERE (LOWER(title) LIKE ? OR LOWER(description) LIKE ?) AND linked_paper_count > 0",
                (like, like),
            ).fetchone()[0]
        )
        params: list[Any] = [like, like]
        if sort not in ("linked", "popular"):
            params.append(f"{q}%")
        params.extend([limit, offset])
        rows = conn.execute(
            f"""
            SELECT * FROM resources
            WHERE (LOWER(title) LIKE ? OR LOWER(description) LIKE ?) AND linked_paper_count > 0
            ORDER BY {order}
            LIMIT ? OFFSET ?
            """,
            params,
        ).fetchall()
        return [
            {
                "type": "resource",
                "id": r["resource_id"],
                "kind": r["kind"],
                "provider": r["provider"],
                "provider_key": r["provider_key"],
                "title": r["title"],
                "url": r["url"],
                "description": r["description"],
                "linked_paper_count": int(r["linked_paper_count"]),
            }
            for r in rows
        ], total

    return [], 0


def run_search(
    store: CorpusStore,
    *,
    query: str,
    search_type: str = "all",
    limit: int = 10,
    offset: int = 0,
    author_id: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    venue: str | None = None,
    category: str | None = None,
    sort: str = "relevance",
    ranking_profile: str = "default",
    min_citations: int | None = None,
    has_code: bool = False,
    include_snippet: bool = False,
) -> dict[str, Any]:
    if search_type not in VALID_SEARCH_TYPES:
        raise ValidationError(f"search_type must be one of {sorted(VALID_SEARCH_TYPES)}")
    if ranking_profile not in VALID_PROFILES:
        raise ValidationError(f"ranking_profile must be one of {sorted(VALID_PROFILES)}")
    if sort not in VALID_SORTS:
        raise ValidationError(f"sort must be one of {sorted(VALID_SORTS)}")
    limit = max(1, min(50, int(limit)))
    offset = max(0, int(offset))

    conn = store.get_conn()
    if search_type == "paper":
        return search_papers(
            store,
            query=query,
            limit=limit,
            offset=offset,
            author_id=author_id,
            date_from=date_from,
            date_to=date_to,
            venue=venue,
            category=category,
            sort=sort,
            ranking_profile=ranking_profile,
            min_citations=min_citations,
            has_code=has_code,
            include_snippet=include_snippet,
        )

    if search_type == "cluster":
        if ranking_profile == "semantic":
            raise ValidationError("ranking_profile='semantic' is only supported for paper/all searches.")
        res, total = search_directions(conn, query, limit, offset)
        return {"query": query, "type_filter": "cluster", "total_results": total, "results": res}

    if search_type in ("author", "venue", "institution", "resource"):
        if ranking_profile == "semantic":
            raise ValidationError(f"ranking_profile='semantic' is not supported for search_type={search_type!r}.")
        res, total = search_entities(conn, entity_type=search_type, query=query, limit=limit, offset=offset, sort=sort)
        return {"query": query, "type_filter": search_type, "total_results": total, "results": res}

    # search_type == "all": blend top papers + matching directions + top entities
    paper_res = search_papers(
        store,
        query=query,
        limit=max(4, limit - 3),
        offset=offset,
        author_id=author_id,
        date_from=date_from,
        date_to=date_to,
        venue=venue,
        category=category,
        sort=sort,
        ranking_profile=ranking_profile,
        min_citations=min_citations,
        has_code=has_code,
        include_snippet=include_snippet,
    )
    if offset > 0 or paper_res.get("ranking_profile") == "exact_identifier":
        return paper_res

    dirs, _ = search_directions(conn, query, 2, 0)
    auths, _ = search_entities(conn, entity_type="author", query=query, limit=2, offset=0)
    vens, _ = search_entities(conn, entity_type="venue", query=query, limit=1, offset=0)
    res_list, _ = search_entities(conn, entity_type="resource", query=query, limit=2, offset=0)
    combined = paper_res["results"] + dirs + res_list + auths + vens
    return {
        "query": query,
        "type_filter": "all",
        "ranking_profile": paper_res.get("ranking_profile"),
        "total_results": paper_res["total_results"],
        "results": combined[:limit],
    }
