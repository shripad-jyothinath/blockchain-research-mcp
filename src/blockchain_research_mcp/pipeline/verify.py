"""Corpus verification & quality audit report."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from ..config import load_config
from .reputation import BLOCKED_SOURCE_IDS, BLOCKED_VENUE_PATTERNS


def audit_corpus() -> dict[str, object]:
    cfg = load_config()
    if not cfg.db_path.exists():
        raise FileNotFoundError(f"Database not found: {cfg.db_path}")

    conn = sqlite3.connect(f"file:{cfg.db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row

    total_papers = int(conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0])
    tiers = {
        r["venue_tier"]: int(r["cnt"])
        for r in conn.execute("SELECT venue_tier, COUNT(*) AS cnt FROM papers GROUP BY venue_tier").fetchall()
    }
    pools = {
        r["source_pool"]: int(r["cnt"])
        for r in conn.execute("SELECT source_pool, COUNT(*) AS cnt FROM papers GROUP BY source_pool").fetchall()
    }
    with_doi = int(conn.execute("SELECT COUNT(*) FROM papers WHERE doi IS NOT NULL AND doi != ''").fetchone()[0])
    with_arxiv = int(conn.execute("SELECT COUNT(*) FROM papers WHERE arxiv_id IS NOT NULL AND arxiv_id != ''").fetchone()[0])
    with_iacr = int(conn.execute("SELECT COUNT(*) FROM papers WHERE iacr_id IS NOT NULL AND iacr_id != ''").fetchone()[0])
    with_abs = int(conn.execute("SELECT COUNT(*) FROM papers WHERE LENGTH(abstract) >= 80").fetchone()[0])
    zero_authors = int(conn.execute("SELECT COUNT(*) FROM papers WHERE authors_text = '' OR authors_text IS NULL").fetchone()[0])
    cit_edges = int(conn.execute("SELECT COUNT(*) FROM paper_citations").fetchone()[0])
    directions = int(conn.execute("SELECT COUNT(*) FROM directions").fetchone()[0])
    authors = int(conn.execute("SELECT COUNT(*) FROM authors WHERE paper_count > 0").fetchone()[0])
    venues = int(conn.execute("SELECT COUNT(*) FROM venues WHERE paper_count > 0").fetchone()[0])
    institutions = int(conn.execute("SELECT COUNT(*) FROM institutions WHERE paper_count > 0").fetchone()[0])
    resources = int(conn.execute("SELECT COUNT(*) FROM resources WHERE linked_paper_count > 0").fetchone()[0])

    # Check for any accidentally admitted blocked/predatory venues
    bad_venues = 0
    for r in conn.execute("SELECT DISTINCT venue_key, venue_name FROM papers WHERE venue_name IS NOT NULL"):
        if r["venue_key"] in BLOCKED_SOURCE_IDS or BLOCKED_VENUE_PATTERNS.search(r["venue_name"] or ""):
            bad_venues += 1

    top_venues = [
        dict(r)
        for r in conn.execute(
            "SELECT venue_key, name, tier, paper_count, total_citations FROM venues ORDER BY paper_count DESC LIMIT 20"
        ).fetchall()
    ]
    top_cited = [
        dict(r)
        for r in conn.execute(
            "SELECT paper_id, title, year, venue_name, citations FROM papers ORDER BY citations DESC LIMIT 10"
        ).fetchall()
    ]
    conn.close()

    has_embeddings = cfg.embeddings_path.exists() and cfg.paper_ids_path.exists()
    report = {
        "total_papers": total_papers,
        "meets_150k_target": total_papers >= 150000,
        "reputation_tiers": tiers,
        "source_pools": pools,
        "identifiers": {"with_doi": with_doi, "with_arxiv": with_arxiv, "with_iacr": with_iacr},
        "quality_checks": {
            "with_abstract_ge_80": with_abs,
            "zero_authors_count": zero_authors,
            "blocked_predatory_venues_found": bad_venues,
        },
        "graph_entities": {
            "citation_edges": cit_edges,
            "directions": directions,
            "authors": authors,
            "venues": venues,
            "institutions": institutions,
            "resources": resources,
        },
        "has_embeddings": has_embeddings,
        "top_venues_by_count": top_venues,
        "top_cited_papers": top_cited,
    }
    return report


def main() -> None:
    rep = audit_corpus()
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
