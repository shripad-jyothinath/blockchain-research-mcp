"""MCP tool implementations for Blockchain Research MCP."""

from __future__ import annotations

import sqlite3
from typing import Any

import numpy as np

from .db import CorpusStore
from .errors import NotFoundError, ValidationError
from .fulltext import fetch_paper_fulltext
from .normalize import parse_paper_lookup, safe_json_loads, truncate_snippet
from .search import _format_paper_row, run_search


def _resolve_paper_row(conn: sqlite3.Connection, identifier: str) -> sqlite3.Row:
    parsed = parse_paper_lookup(identifier)
    kind, val = parsed["kind"], parsed["value"]
    row = None
    if kind == "paper_id":
        row = conn.execute("SELECT * FROM papers WHERE paper_id = ? LIMIT 1", (val,)).fetchone()
    elif kind == "doi":
        row = conn.execute("SELECT * FROM papers WHERE doi = ? LIMIT 1", (val,)).fetchone()
    elif kind == "arxiv":
        row = conn.execute("SELECT * FROM papers WHERE arxiv_id = ? LIMIT 1", (val,)).fetchone()
    elif kind == "iacr":
        row = conn.execute("SELECT * FROM papers WHERE iacr_id = ? LIMIT 1", (val,)).fetchone()
    if row is None:
        raise NotFoundError(f"Paper not found in corpus for identifier: {identifier!r}")
    return row


def search_blockchain(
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
    return run_search(
        store,
        query=query,
        search_type=search_type,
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


def _remote_paper_neighbors(
    store: CorpusStore,
    conn: sqlite3.Connection,
    pid: str,
    k: int,
    seen: set[str],
) -> list[dict[str, Any]]:
    emb_row = conn.execute("SELECT embedding FROM paper_vectors WHERE paper_id = ?", (pid,)).fetchone()
    if emb_row is None:
        return []
    qvec_blob = emb_row["embedding"]
    cand_rows = conn.execute(
        """
        SELECT pv.paper_id AS paper_id, vector_distance_cos(pv.embedding, ?) AS dist
        FROM paper_vectors pv
        WHERE pv.paper_id != ?
        ORDER BY dist ASC
        LIMIT ?
        """,
        (qvec_blob, pid, k + 10),
    ).fetchall()
    cand_ids = [str(r["paper_id"]) for r in cand_rows]
    dist_by_id = {str(r["paper_id"]): float(r["dist"]) for r in cand_rows}
    if not cand_ids:
        return []
    ph = ",".join("?" for _ in cand_ids)
    rows = {
        str(r["paper_id"]): r
        for r in conn.execute(f"SELECT * FROM papers WHERE paper_id IN ({ph})", cand_ids).fetchall()
    }
    out: list[dict[str, Any]] = []
    for cid in cand_ids:
        r = rows.get(cid)
        if r is None or cid in seen:
            continue
        seen.add(cid)
        item = _format_paper_row(r, score=1.0 - dist_by_id.get(cid, 0.0))
        item["relation"] = "semantic_neighbor"
        out.append(item)
        if len(out) >= k:
            break
    return out


def _paper_neighbors(store: CorpusStore, conn: sqlite3.Connection, row: sqlite3.Row, k: int = 10) -> list[dict[str, Any]]:
    pid = row["paper_id"]
    neighbors: list[dict[str, Any]] = []
    seen = {pid}

    # 1. Semantic neighbors if embeddings available
    if store.has_vectors():
        if store.is_remote:
            neighbors.extend(_remote_paper_neighbors(store, conn, pid, k, seen))
            if len(neighbors) >= k:
                return neighbors
        else:
            emb, paper_ids, pid_to_idx = store.load_vectors()
            idx = pid_to_idx.get(pid)
            if idx is not None:
                qvec = np.asarray(emb[idx], dtype=np.float32)
                n = emb.shape[0]
                sims = np.empty(n, dtype=np.float32)
                for start in range(0, n, 50000):
                    end = min(n, start + 50000)
                    sims[start:end] = np.asarray(emb[start:end], dtype=np.float32) @ qvec
                top_idx = np.argpartition(-sims, min(n - 1, k + 15))[: k + 15]
                top_idx = top_idx[np.argsort(-sims[top_idx])]
                cand_ids = [paper_ids[int(i)] for i in top_idx if paper_ids[int(i)] != pid][:k]
                if cand_ids:
                    ph = ",".join("?" for _ in cand_ids)
                    rows = {
                        r["paper_id"]: r
                        for r in conn.execute(f"SELECT * FROM papers WHERE paper_id IN ({ph})", cand_ids).fetchall()
                    }
                    for i in top_idx:
                        cid = paper_ids[int(i)]
                        if cid in rows and cid not in seen:
                            seen.add(cid)
                            item = _format_paper_row(rows[cid], score=float(sims[int(i)]))
                            item["relation"] = "semantic_neighbor"
                            neighbors.append(item)
                            if len(neighbors) >= k:
                                return neighbors

    # 2. Fallback: same cluster or shared citations
    if row["cluster_id"] is not None:
        crows = conn.execute(
            "SELECT * FROM papers WHERE cluster_id = ? AND paper_id != ? ORDER BY citations DESC LIMIT ?",
            (row["cluster_id"], pid, k),
        ).fetchall()
        for r in crows:
            if r["paper_id"] not in seen:
                seen.add(r["paper_id"])
                item = _format_paper_row(r)
                item["relation"] = "same_direction"
                neighbors.append(item)
                if len(neighbors) >= k:
                    break
    return neighbors


async def get_paper(
    store: CorpusStore,
    *,
    paper_id_or_identifier: str,
    view: str = "context",
    include_resources: bool = True,
    max_chars: int = 40000,
    offset: int = 0,
) -> dict[str, Any]:
    valid_views = {"context", "full", "preview", "concepts", "neighbors", "fulltext"}
    if view not in valid_views:
        raise ValidationError(f"view must be one of {sorted(valid_views)}")

    conn = store.get_conn()
    r = _resolve_paper_row(conn, paper_id_or_identifier)
    pid = r["paper_id"]

    if view == "fulltext":
        return await fetch_paper_fulltext(
            config=store.config,
            paper_id=pid,
            arxiv_id=r["arxiv_id"],
            iacr_id=r["iacr_id"],
            pdf_url=r["pdf_url"],
            offset=offset,
            max_chars=max_chars,
        )

    if view == "preview":
        out = _format_paper_row(r, include_snippet=True)
        out["excerpt"] = out.pop("abstract_snippet", "")
        return out

    if view == "concepts":
        direction = None
        if r["cluster_id"] is not None:
            drow = conn.execute("SELECT cluster_id, title FROM directions WHERE cluster_id = ?", (r["cluster_id"],)).fetchone()
            if drow:
                direction = {"cluster_id": int(drow["cluster_id"]), "title": drow["title"]}
        return {
            "paper_id": pid,
            "title": r["title"],
            "categories": safe_json_loads(r["categories_json"], []),
            "concepts": safe_json_loads(r["concepts_json"], []),
            "direction": direction,
        }

    if view == "neighbors":
        return {
            "paper_id": pid,
            "title": r["title"],
            "neighbors": _paper_neighbors(store, conn, r, k=12),
        }

    # "context" or "full"
    authors = safe_json_loads(r["authors_json"], [])
    concepts = safe_json_loads(r["concepts_json"], [])
    cats = safe_json_loads(r["categories_json"], [])

    direction = None
    if r["cluster_id"] is not None:
        drow = conn.execute("SELECT cluster_id, title, n_papers FROM directions WHERE cluster_id = ?", (r["cluster_id"],)).fetchone()
        if drow:
            direction = {"cluster_id": int(drow["cluster_id"]), "title": drow["title"], "n_papers": int(drow["n_papers"])}

    resources: list[dict[str, Any]] = []
    if include_resources:
        res_rows = conn.execute(
            """
            SELECT r.*, pr.relationship, pr.evidence
            FROM paper_resources pr
            JOIN resources r ON r.resource_id = pr.resource_id
            WHERE pr.paper_id = ?
            """,
            (pid,),
        ).fetchall()
        resources = [
            {
                "id": rr["resource_id"],
                "kind": rr["kind"],
                "provider": rr["provider"],
                "title": rr["title"],
                "url": rr["url"],
                "relationship": rr["relationship"],
                "evidence": rr["evidence"],
            }
            for rr in res_rows
        ]

    ref_cap = 25 if view == "full" else 5
    refs = conn.execute(
        """
        SELECT p.paper_id, p.title, p.year, p.venue_name, p.citations
        FROM paper_citations pc
        JOIN papers p ON p.paper_id = pc.cited_paper_id
        WHERE pc.citing_paper_id = ?
        ORDER BY p.citations DESC
        LIMIT ?
        """,
        (pid, ref_cap),
    ).fetchall()
    cited_by = conn.execute(
        """
        SELECT p.paper_id, p.title, p.year, p.venue_name, p.citations
        FROM paper_citations pc
        JOIN papers p ON p.paper_id = pc.citing_paper_id
        WHERE pc.cited_paper_id = ?
        ORDER BY p.citations DESC
        LIMIT ?
        """,
        (pid, ref_cap),
    ).fetchall()

    payload: dict[str, Any] = {
        "type": "paper",
        "id": pid,
        "title": r["title"],
        "year": r["year"],
        "published_date": r["published_date"],
        "work_type": r["work_type"],
        "venue": r["venue_name"] or None,
        "venue_key": r["venue_key"] or None,
        "venue_tier": r["venue_tier"],
        "citations": int(r["citations"] or 0),
        "reputation_score": r["reputation_score"],
        "categories": cats,
        "concepts": concepts,
        "direction": direction,
        "authors": authors if view == "full" else authors[:15],
        "abstract": r["abstract"],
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
        "is_oa": bool(r["is_oa"]),
        "in_corpus_references": [dict(x) for x in refs],
        "in_corpus_cited_by": [dict(x) for x in cited_by],
    }
    if include_resources:
        payload["resources"] = resources
    if view == "full":
        payload["neighbors"] = _paper_neighbors(store, conn, r, k=8)
    return payload


def get_paper_citations(
    store: CorpusStore,
    *,
    paper_id_or_identifier: str,
    direction: str = "both",
    limit: int = 25,
    offset: int = 0,
) -> dict[str, Any]:
    if direction not in ("both", "references", "cited_by"):
        raise ValidationError("direction must be 'both', 'references', or 'cited_by'")
    limit = max(1, min(100, int(limit)))
    offset = max(0, int(offset))

    conn = store.get_conn()
    r = _resolve_paper_row(conn, paper_id_or_identifier)
    pid = r["paper_id"]

    result: dict[str, Any] = {"paper_id": pid, "title": r["title"], "citations": int(r["citations"] or 0)}
    if direction in ("both", "references"):
        tot_ref = int(conn.execute("SELECT COUNT(*) FROM paper_citations WHERE citing_paper_id = ?", (pid,)).fetchone()[0])
        refs = conn.execute(
            """
            SELECT p.* FROM paper_citations pc
            JOIN papers p ON p.paper_id = pc.cited_paper_id
            WHERE pc.citing_paper_id = ?
            ORDER BY p.citations DESC
            LIMIT ? OFFSET ?
            """,
            (pid, limit, offset),
        ).fetchall()
        result["references_total"] = tot_ref
        result["references"] = [_format_paper_row(x) for x in refs]

    if direction in ("both", "cited_by"):
        tot_cb = int(conn.execute("SELECT COUNT(*) FROM paper_citations WHERE cited_paper_id = ?", (pid,)).fetchone()[0])
        cbs = conn.execute(
            """
            SELECT p.* FROM paper_citations pc
            JOIN papers p ON p.paper_id = pc.citing_paper_id
            WHERE pc.cited_paper_id = ?
            ORDER BY p.citations DESC
            LIMIT ? OFFSET ?
            """,
            (pid, limit, offset),
        ).fetchall()
        result["cited_by_total"] = tot_cb
        result["cited_by"] = [_format_paper_row(x) for x in cbs]

    return result


def get_direction(store: CorpusStore, *, cluster_id: int | str, view: str = "context") -> dict[str, Any]:
    if view not in ("context", "full"):
        raise ValidationError("view must be 'context' or 'full'")
    try:
        cid = int(cluster_id)
    except Exception as exc:
        raise ValidationError(f"cluster_id must be an integer (got {cluster_id!r})") from exc

    conn = store.get_conn()
    d = conn.execute("SELECT * FROM directions WHERE cluster_id = ?", (cid,)).fetchone()
    if d is None:
        raise NotFoundError(f"Research direction {cid} not found.")

    top_papers = conn.execute(
        "SELECT * FROM papers WHERE cluster_id = ? ORDER BY citations DESC LIMIT ?",
        (cid, 25 if view == "full" else 8),
    ).fetchall()

    payload: dict[str, Any] = {
        "type": "direction",
        "id": int(d["cluster_id"]),
        "cluster_id": int(d["cluster_id"]),
        "title": d["title"],
        "summary_markdown": d["summary_markdown"],
        "n_papers": int(d["n_papers"]),
        "total_citations": int(d["total_citations"]),
        "categories": safe_json_loads(d["categories_json"], []),
        "top_concepts": safe_json_loads(d["top_concepts_json"], []),
        "top_authors": safe_json_loads(d["top_authors_json"], []),
        "top_venues": safe_json_loads(d["top_venues_json"], []),
        "related_directions": safe_json_loads(d["neighbors_json"], []),
        "papers": [_format_paper_row(p) for p in top_papers],
    }
    if view == "full":
        payload["year_counts"] = safe_json_loads(d["year_counts_json"], {})
    return payload


def get_direction_papers(
    store: CorpusStore,
    *,
    cluster_id: int | str,
    page: int = 1,
    limit: int = 50,
    sort: str = "citations",
    view: str = "compact",
) -> dict[str, Any]:
    if sort not in ("citations", "year_desc", "centrality"):
        raise ValidationError("sort must be 'citations', 'year_desc', or 'centrality'")
    if view not in ("compact", "full"):
        raise ValidationError("view must be 'compact' or 'full'")
    try:
        cid = int(cluster_id)
    except Exception as exc:
        raise ValidationError(f"cluster_id must be an integer (got {cluster_id!r})") from exc

    page = max(1, int(page))
    limit = max(1, min(100, int(limit)))
    offset = (page - 1) * limit

    conn = store.get_conn()
    d = conn.execute("SELECT cluster_id, title, n_papers FROM directions WHERE cluster_id = ?", (cid,)).fetchone()
    if d is None:
        raise NotFoundError(f"Research direction {cid} not found.")

    order = {
        "citations": "citations DESC, year DESC",
        "year_desc": "COALESCE(year, 0) DESC, citations DESC",
        "centrality": "COALESCE(cluster_dist, 0) DESC, citations DESC",
    }[sort]
    rows = conn.execute(
        f"SELECT * FROM papers WHERE cluster_id = ? ORDER BY {order} LIMIT ? OFFSET ?",
        (cid, limit, offset),
    ).fetchall()
    return {
        "cluster_id": cid,
        "title": d["title"],
        "page": page,
        "limit": limit,
        "total_papers": int(d["n_papers"]),
        "papers": [_format_paper_row(r, include_snippet=(view == "full")) for r in rows],
    }


def get_resource(store: CorpusStore, *, resource_id_or_key: str) -> dict[str, Any]:
    conn = store.get_conn()
    key = resource_id_or_key.strip()
    r = conn.execute(
        "SELECT * FROM resources WHERE resource_id = ? OR LOWER(provider_key) = ? OR LOWER(url) = ? LIMIT 1",
        (key, key.lower(), key.lower()),
    ).fetchone()
    if r is None:
        raise NotFoundError(f"Resource not found: {resource_id_or_key!r}")

    pubs = conn.execute(
        """
        SELECT p.paper_id, p.title, p.year, p.venue_name, p.citations, p.cluster_id, pr.relationship, pr.evidence
        FROM paper_resources pr
        JOIN papers p ON p.paper_id = pr.paper_id
        WHERE pr.resource_id = ?
        ORDER BY p.citations DESC
        LIMIT 50
        """,
        (r["resource_id"],),
    ).fetchall()
    return {
        "type": "resource",
        "id": r["resource_id"],
        "kind": r["kind"],
        "provider": r["provider"],
        "provider_key": r["provider_key"],
        "title": r["title"],
        "url": r["url"],
        "description": r["description"],
        "linked_paper_count": int(r["linked_paper_count"]),
        "publications": [dict(p) for p in pubs],
    }


def get_author_context(
    store: CorpusStore,
    *,
    author_id: str,
    view: str = "context",
    include_neighbors: bool = False,
) -> dict[str, Any]:
    if view not in ("context", "full"):
        raise ValidationError("view must be 'context' or 'full'")
    conn = store.get_conn()
    a = conn.execute("SELECT * FROM authors WHERE author_id = ?", (author_id.strip(),)).fetchone()
    if a is None:
        raise NotFoundError(f"Author not found: {author_id!r}")

    cap = 100 if view == "full" else 15
    papers = conn.execute(
        """
        SELECT p.* FROM paper_authors pa
        JOIN papers p ON p.paper_id = pa.paper_id
        WHERE pa.author_id = ?
        ORDER BY p.citations DESC, p.year DESC
        LIMIT ?
        """,
        (a["author_id"], cap),
    ).fetchall()

    dirs = conn.execute(
        """
        SELECT d.cluster_id, d.title, COUNT(*) AS paper_count, SUM(p.citations) AS citations
        FROM paper_authors pa
        JOIN papers p ON p.paper_id = pa.paper_id
        JOIN directions d ON d.cluster_id = p.cluster_id
        WHERE pa.author_id = ?
        GROUP BY d.cluster_id
        ORDER BY paper_count DESC, citations DESC
        LIMIT 12
        """,
        (a["author_id"],),
    ).fetchall()

    payload: dict[str, Any] = {
        "type": "author",
        "id": a["author_id"],
        "name": a["name"],
        "orcid": a["orcid"] or None,
        "institution_id": a["last_institution_id"],
        "institution_name": a["last_institution_name"],
        "paper_count": int(a["paper_count"]),
        "total_citations": int(a["total_citations"]),
        "impact_directions": [dict(d) for d in dirs],
        "papers": [_format_paper_row(p) for p in papers],
    }
    if include_neighbors:
        payload["neighbors"] = get_author_neighbors(store, author_id=a["author_id"], limit=10, offset=0)["neighbors"]
    return payload


def get_author_papers(
    store: CorpusStore, *, author_id: str, limit: int = 50, offset: int = 0, sort: str = "citations"
) -> dict[str, Any]:
    if sort not in ("citations", "year_desc"):
        raise ValidationError("sort must be 'citations' or 'year_desc'")
    limit = max(1, min(100, int(limit)))
    offset = max(0, int(offset))
    conn = store.get_conn()
    a = conn.execute("SELECT * FROM authors WHERE author_id = ?", (author_id.strip(),)).fetchone()
    if a is None:
        raise NotFoundError(f"Author not found: {author_id!r}")
    order = "p.citations DESC, p.year DESC" if sort == "citations" else "COALESCE(p.year, 0) DESC, p.citations DESC"
    rows = conn.execute(
        f"""
        SELECT p.* FROM paper_authors pa
        JOIN papers p ON p.paper_id = pa.paper_id
        WHERE pa.author_id = ?
        ORDER BY {order}
        LIMIT ? OFFSET ?
        """,
        (a["author_id"], limit, offset),
    ).fetchall()
    return {
        "author_id": a["author_id"],
        "name": a["name"],
        "total_papers": int(a["paper_count"]),
        "papers": [_format_paper_row(r) for r in rows],
    }


def get_author_directions(store: CorpusStore, *, author_id: str, limit: int = 25, offset: int = 0) -> dict[str, Any]:
    limit = max(1, min(100, int(limit)))
    offset = max(0, int(offset))
    conn = store.get_conn()
    a = conn.execute("SELECT * FROM authors WHERE author_id = ?", (author_id.strip(),)).fetchone()
    if a is None:
        raise NotFoundError(f"Author not found: {author_id!r}")
    rows = conn.execute(
        """
        SELECT d.cluster_id, d.title, d.n_papers, COUNT(*) AS author_papers, SUM(p.citations) AS author_citations
        FROM paper_authors pa
        JOIN papers p ON p.paper_id = pa.paper_id
        JOIN directions d ON d.cluster_id = p.cluster_id
        WHERE pa.author_id = ?
        GROUP BY d.cluster_id
        ORDER BY author_papers DESC, author_citations DESC
        LIMIT ? OFFSET ?
        """,
        (a["author_id"], limit, offset),
    ).fetchall()
    return {"author_id": a["author_id"], "name": a["name"], "directions": [dict(r) for r in rows]}


def get_author_neighbors(store: CorpusStore, *, author_id: str, limit: int = 10, offset: int = 0) -> dict[str, Any]:
    limit = max(1, min(50, int(limit)))
    offset = max(0, int(offset))
    conn = store.get_conn()
    a = conn.execute("SELECT * FROM authors WHERE author_id = ?", (author_id.strip(),)).fetchone()
    if a is None:
        raise NotFoundError(f"Author not found: {author_id!r}")
    rows = conn.execute(
        """
        SELECT a2.author_id AS id, a2.name, a2.last_institution_name AS institution,
               a2.paper_count, a2.total_citations, COUNT(*) AS coauthored_papers
        FROM paper_authors pa1
        JOIN paper_authors pa2 ON pa1.paper_id = pa2.paper_id AND pa2.author_id != pa1.author_id
        JOIN authors a2 ON a2.author_id = pa2.author_id
        WHERE pa1.author_id = ?
        GROUP BY a2.author_id
        ORDER BY coauthored_papers DESC, a2.total_citations DESC
        LIMIT ? OFFSET ?
        """,
        (a["author_id"], limit, offset),
    ).fetchall()
    return {"author_id": a["author_id"], "name": a["name"], "neighbors": [dict(r) for r in rows]}


def get_venue_context(
    store: CorpusStore, *, venue_key_or_name: str, year: int | None = None, view: str = "context"
) -> dict[str, Any]:
    if view not in ("context", "full"):
        raise ValidationError("view must be 'context' or 'full'")
    conn = store.get_conn()
    q = venue_key_or_name.strip()
    v = conn.execute("SELECT * FROM venues WHERE venue_key = ?", (q,)).fetchone()
    if v is None:
        v = conn.execute(
            "SELECT * FROM venues WHERE LOWER(name) LIKE ? ORDER BY total_citations DESC LIMIT 1",
            (f"%{q.lower()}%",),
        ).fetchone()
    if v is None:
        raise NotFoundError(f"Venue not found: {venue_key_or_name!r}")

    vkey = v["venue_key"]
    y_clause = "AND year = ?" if year is not None else ""
    y_params: list[Any] = [vkey, int(year)] if year is not None else [vkey]

    cap = 40 if view == "full" else 12
    top_papers = conn.execute(
        f"SELECT * FROM papers WHERE venue_key = ? {y_clause} ORDER BY citations DESC LIMIT ?",
        [*y_params, cap],
    ).fetchall()

    top_authors = conn.execute(
        f"""
        SELECT a.author_id AS id, a.name, COUNT(*) AS papers, SUM(p.citations) AS citations
        FROM papers p
        JOIN paper_authors pa ON pa.paper_id = p.paper_id
        JOIN authors a ON a.author_id = pa.author_id
        WHERE p.venue_key = ? {y_clause}
        GROUP BY a.author_id
        ORDER BY papers DESC, citations DESC
        LIMIT ?
        """,
        [*y_params, 20 if view == "full" else 10],
    ).fetchall()

    top_dirs = conn.execute(
        f"""
        SELECT d.cluster_id, d.title, COUNT(*) AS papers
        FROM papers p
        JOIN directions d ON d.cluster_id = p.cluster_id
        WHERE p.venue_key = ? {y_clause}
        GROUP BY d.cluster_id
        ORDER BY papers DESC
        LIMIT 10
        """,
        y_params,
    ).fetchall()

    year_hist = conn.execute(
        "SELECT year, COUNT(*) AS count FROM papers WHERE venue_key = ? AND year IS NOT NULL GROUP BY year ORDER BY year DESC LIMIT ?",
        (vkey, 50 if view == "full" else 8),
    ).fetchall()

    return {
        "type": "venue",
        "venue_key": vkey,
        "name": v["name"],
        "venue_type": v["venue_type"],
        "publisher": v["publisher"],
        "tier": v["tier"],
        "h_index": int(v["h_index"]),
        "two_yr_citedness": float(v["two_yr_citedness"]),
        "paper_count": int(v["paper_count"]),
        "total_citations": int(v["total_citations"]),
        "requested_year": year,
        "recent_activity": [dict(x) for x in year_hist],
        "top_authors": [dict(x) for x in top_authors],
        "top_directions": [dict(x) for x in top_dirs],
        "top_papers": [_format_paper_row(p) for p in top_papers],
    }


def get_institution_context(store: CorpusStore, *, institution_id: str, view: str = "context") -> dict[str, Any]:
    if view not in ("context", "full"):
        raise ValidationError("view must be 'context' or 'full'")
    conn = store.get_conn()
    q = institution_id.strip()
    inst = conn.execute("SELECT * FROM institutions WHERE institution_id = ?", (q,)).fetchone()
    if inst is None:
        inst = conn.execute(
            "SELECT * FROM institutions WHERE LOWER(name) LIKE ? ORDER BY total_citations DESC LIMIT 1",
            (f"%{q.lower()}%",),
        ).fetchone()
    if inst is None:
        raise NotFoundError(f"Institution not found: {institution_id!r}")

    iid = inst["institution_id"]
    top_authors = conn.execute(
        """
        SELECT a.author_id AS id, a.name, COUNT(DISTINCT pa.paper_id) AS institution_papers, a.total_citations
        FROM paper_authors pa
        JOIN authors a ON a.author_id = pa.author_id
        WHERE pa.institution_id = ?
        GROUP BY a.author_id
        ORDER BY institution_papers DESC, a.total_citations DESC
        LIMIT ?
        """,
        (iid, 50 if view == "full" else 15),
    ).fetchall()

    top_papers = conn.execute(
        """
        SELECT DISTINCT p.* FROM paper_authors pa
        JOIN papers p ON p.paper_id = pa.paper_id
        WHERE pa.institution_id = ?
        ORDER BY p.citations DESC
        LIMIT ?
        """,
        (iid, 25 if view == "full" else 10),
    ).fetchall()

    return {
        "type": "institution",
        "id": iid,
        "name": inst["name"],
        "country_code": inst["country_code"],
        "inst_type": inst["inst_type"],
        "paper_count": int(inst["paper_count"]),
        "total_citations": int(inst["total_citations"]),
        "top_authors": [dict(x) for x in top_authors],
        "top_papers": [_format_paper_row(p) for p in top_papers],
    }


def get_institution_authors(store: CorpusStore, *, institution_id: str, limit: int = 50, offset: int = 0) -> dict[str, Any]:
    limit = max(1, min(100, int(limit)))
    offset = max(0, int(offset))
    conn = store.get_conn()
    inst = conn.execute("SELECT * FROM institutions WHERE institution_id = ?", (institution_id.strip(),)).fetchone()
    if inst is None:
        raise NotFoundError(f"Institution not found: {institution_id!r}")
    rows = conn.execute(
        """
        SELECT a.author_id AS id, a.name, COUNT(DISTINCT pa.paper_id) AS institution_papers,
               a.paper_count AS total_papers, a.total_citations
        FROM paper_authors pa
        JOIN authors a ON a.author_id = pa.author_id
        WHERE pa.institution_id = ?
        GROUP BY a.author_id
        ORDER BY institution_papers DESC, a.total_citations DESC
        LIMIT ? OFFSET ?
        """,
        (inst["institution_id"], limit, offset),
    ).fetchall()
    return {
        "institution_id": inst["institution_id"],
        "name": inst["name"],
        "authors": [dict(r) for r in rows],
    }


def get_corpus_overview(store: CorpusStore, *, category: str | None = None) -> dict[str, Any]:
    conn = store.get_conn()
    meta = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM meta").fetchall()}
    tiers = {
        r["venue_tier"]: int(r["cnt"])
        for r in conn.execute("SELECT venue_tier, COUNT(*) AS cnt FROM papers GROUP BY venue_tier").fetchall()
    }
    categories_list = [
        "zkp", "consensus", "smart-contracts", "defi", "mev", "layer2",
        "security", "privacy", "cryptography", "interoperability", "identity-governance", "p2p-networking",
    ]
    cat_counts = safe_json_loads(meta.get("category_counts_json"))
    if not cat_counts:
        cat_counts = {}
        for c in categories_list:
            cat_counts[c] = int(conn.execute("SELECT COUNT(*) FROM papers WHERE categories_json LIKE ?", (f'%"{c}"%',)).fetchone()[0])

    dir_filter = "WHERE categories_json LIKE ?" if category else ""
    dir_params = (f'%"{category.strip().lower()}"%',) if category else ()
    top_dirs = conn.execute(
        f"SELECT cluster_id, title, n_papers, total_citations FROM directions {dir_filter} ORDER BY total_citations DESC LIMIT 15",
        dir_params,
    ).fetchall()
    top_venues = conn.execute(
        "SELECT venue_key, name, tier, h_index, paper_count, total_citations FROM venues WHERE paper_count > 0 ORDER BY total_citations DESC LIMIT 15"
    ).fetchall()

    return {
        "corpus_stats": meta,
        "reputation_tiers": tiers,
        "category_counts": cat_counts,
        "selected_category": category,
        "top_directions": [dict(d) for d in top_dirs],
        "top_venues": [dict(v) for v in top_venues],
    }
