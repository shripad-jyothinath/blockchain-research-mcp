"""Comprehensive 2025-2026 catch-up harvester across IACR ePrint, arXiv OAI-PMH, OpenAIRE, and OpenAlex."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import sqlite3
import time
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Any

import httpx

from ..config import load_config
from ..db import connect_rw, rebuild_fts
from ..normalize import (
    clean_doi,
    extract_arxiv_id,
    extract_github_repos,
    extract_iacr_id,
)
from .harvest_recent import harvest_arxiv_oai_recent
from .ingest import (
    DedupIndex,
    OpenAlexShard,
    RateLimiter,
    SourceCache,
    _flush_records,
    insert_openaire_batch,
    insert_openalex_batch,
)
from .reputation import evaluate_paper

OAI_NS = {"oai": "http://www.openarchives.org/OAI/2.0/", "dc": "http://purl.org/dc/elements/1.1/"}


def _stable_id(prefix: str, key: str) -> str:
    return f"{prefix}_{hashlib.sha1(key.encode('utf-8')).hexdigest()[:14]}"


async def harvest_iacr_oai(
    client: httpx.AsyncClient,
    conn: sqlite3.Connection,
    dedup: DedupIndex,
    from_date: str = "2025-01-01",
) -> int:
    """Harvest all 2025-2026 IACR Cryptology ePrint records passing domain/reputation vetting."""
    added = 0
    seen = 0
    token: str | None = None
    page = 0

    while True:
        if token:
            url = f"https://eprint.iacr.org/oai?verb=ListRecords&resumptionToken={urllib.parse.quote(token)}"
        else:
            url = f"https://eprint.iacr.org/oai?verb=ListRecords&metadataPrefix=oai_dc&from={from_date}"

        xml_text = None
        for attempt in range(4):
            try:
                resp = await client.get(url, timeout=45.0)
                if resp.status_code == 200:
                    xml_text = resp.text
                    break
                await asyncio.sleep(2 * (attempt + 1))
            except Exception as e:
                print(f"[IACR-OAI] err: {e}", flush=True)
                await asyncio.sleep(2 * (attempt + 1))
        if not xml_text:
            break

        root = ET.fromstring(xml_text)
        err = root.find(".//oai:error", OAI_NS)
        if err is not None:
            print(f"[IACR-OAI] OAI error: {err.attrib.get('code')} {err.text}", flush=True)
            break

        records = root.findall(".//oai:record", OAI_NS)
        page += 1
        paper_rows, author_upserts, pa_rows, res_rows, pr_rows = [], [], [], [], []

        for rec in records:
            seen += 1
            header_id = (rec.findtext("oai:header/oai:identifier", "", OAI_NS) or "").strip()
            datestamp = (rec.findtext("oai:header/oai:datestamp", "", OAI_NS) or "").strip()
            iacr_id = extract_iacr_id(header_id)
            if not iacr_id:
                for ident_el in rec.findall(".//dc:identifier", OAI_NS):
                    iacr_id = extract_iacr_id(ident_el.text or "")
                    if iacr_id:
                        break
            if not iacr_id:
                continue

            title = re.sub(r"\s+", " ", (rec.findtext(".//dc:title", "", OAI_NS) or "")).strip()
            descs = [re.sub(r"\s+", " ", (d.text or "")).strip() for d in rec.findall(".//dc:description", OAI_NS) if d.text]
            abstract = max(descs, key=len) if descs else ""
            creators = [re.sub(r"\s+", " ", (c.text or "")).strip() for c in rec.findall(".//dc:creator", OAI_NS) if (c.text or "").strip()]
            subjects = [re.sub(r"\s+", " ", (s.text or "")).strip() for s in rec.findall(".//dc:subject", OAI_NS) if (s.text or "").strip()]

            try:
                iacr_year = int(iacr_id.split("/")[0])
            except Exception:
                iacr_year = int(datestamp[:4]) if len(datestamp) >= 4 and datestamp[:4].isdigit() else None
            if iacr_year and iacr_year < 2025:
                continue
            pub_date = datestamp[:10] if len(datestamp) >= 10 else (f"{iacr_year}-01-01" if iacr_year else None)

            decision = evaluate_paper(
                title=title,
                abstract=abstract,
                work_type="preprint",
                language="en",
                is_retracted=False,
                citations=0,
                year=iacr_year,
                authors_count=len(creators),
                source_id="S2764847869",
                source_name="IACR Cryptology ePrint Archive",
                source_type="repository",
                publisher="IACR",
                source_h_index=155,
                source_2yr_citedness=3.2,
                has_blockchain_topic=False,
                iacr_id=iacr_id,
            )
            if not decision.accepted:
                continue
            if dedup.seen_or_add(None, None, title, iacr_id=iacr_id):
                continue

            pid = _stable_id("bcp_iacr", iacr_id)
            authors_list = []
            for pos, aname in enumerate(creators[:30]):
                aid = _stable_id("aut_iacr", aname.lower())
                author_upserts.append((aid, aname, "", None, None))
                pa_rows.append((pid, aid, pos, None))
                authors_list.append({"id": aid, "name": aname, "institution_id": None, "institution_name": None})

            concepts_list = [{"name": s, "score": 0.7} for s in subjects[:6]]
            gh_repos = extract_github_repos(abstract)
            for repo in gh_repos:
                rid = f"res_gh_{repo.lower().replace('/', '__')}"
                res_rows.append((rid, "codebase", "github", repo.lower(), repo, f"https://github.com/{repo}", f"Code repository referenced in '{title[:120]}'"))
                pr_rows.append((pid, rid, "code_for_or_mentioned", f"Extracted from IACR {iacr_id}"))

            paper_rows.append(
                (
                    pid, None, None, None, iacr_id, title, abstract, iacr_year, pub_date, "preprint",
                    0, "S2764847869", "IACR Cryptology ePrint Archive", "flagship", decision.score,
                    json.dumps(decision.categories), json.dumps(concepts_list), " ; ".join(subjects[:6]),
                    json.dumps(authors_list), " , ".join(creators[:30]),
                    f"https://eprint.iacr.org/{iacr_id}", f"https://eprint.iacr.org/{iacr_id}.pdf", 1,
                    1 if gh_repos else 0, "iacr_eprint",
                )
            )
            added += 1

        if paper_rows:
            _flush_records(conn, paper_rows, author_upserts, pa_rows, [], [], res_rows, pr_rows)

        tok_el = root.find(".//oai:resumptionToken", OAI_NS)
        token = (tok_el.text or "").strip() if tok_el is not None and tok_el.text else None
        print(f"[IACR-OAI] page={page} | seen={seen} | added={added} | next={bool(token)}", flush=True)
        if not token:
            break
        await asyncio.sleep(0.5)

    return added


async def harvest_openaire_2025_2026(
    client: httpx.AsyncClient,
    conn: sqlite3.Connection,
    dedup: DedupIndex,
) -> int:
    """Deep sweep OpenAIRE Graph v2 across 2025 & 2026 peer-reviewed and preprint streams."""
    queries = [
        "blockchain",
        '"smart contract"',
        '"zero-knowledge"',
        '"zero knowledge"',
        "ethereum",
        "bitcoin",
        "solana",
        '"decentralized finance"',
        "cryptocurrency",
        '"byzantine fault"',
        '"consensus protocol"',
        "rollup",
        "stablecoin",
        '"maximal extractable value"',
        "x402",
        '"ERC-8004"',
        '"EIP-7702"',
        '"post-quantum"',
        '"threshold signature"',
        '"multi-party computation"',
        '"homomorphic encryption"',
        '"cross-chain"',
        '"decentralized autonomous"',
        '"verifiable credential"',
        '"account abstraction"',
        '"privacy-preserving"',
        '"distributed ledger"',
    ]
    date_windows = [
        ("2025-01-01", "2025-06-30"),
        ("2025-07-01", "2025-12-31"),
        ("2026-01-01", "2026-06-30"),
        ("2026-07-01", "2026-12-31"),
    ]
    stats = {"seen": 0, "rejected": 0, "deduped": 0}
    before = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]

    for q in queries:
        for d_from, d_to in date_windows:
            for peer_only in (True, False):
                if not peer_only and q not in {
                    "blockchain", '"smart contract"', '"zero-knowledge"', "ethereum",
                    '"decentralized finance"', "stablecoin", "x402", '"ERC-8004"', "rollup",
                    '"maximal extractable value"', '"post-quantum"', "cryptocurrency",
                }:
                    continue
                cursor = "*"
                pages = 0
                max_pages = 80 if peer_only else 25
                while cursor and pages < max_pages:
                    peer_qs = "&isPeerReviewed=true" if peer_only else ""
                    url = (
                        "https://api.openaire.eu/graph/v2/researchProducts?"
                        f"search={urllib.parse.quote(q)}&type=publication{peer_qs}"
                        f"&fromPublicationDate={d_from}&toPublicationDate={d_to}"
                        f"&pageSize=100&cursor={urllib.parse.quote(cursor)}"
                    )
                    resp = None
                    for attempt in range(3):
                        try:
                            resp = await client.get(url, timeout=30.0)
                            if resp.status_code == 200:
                                break
                            await asyncio.sleep(1.5 * (attempt + 1))
                        except Exception:
                            await asyncio.sleep(1.5 * (attempt + 1))
                    if resp is None or resp.status_code != 200:
                        break
                    data = resp.json()
                    results = data.get("results") or []
                    if not results:
                        break
                    pool_tag = "openaire_peer_reviewed" if peer_only else "openaire_2025_2026"
                    insert_openaire_batch(conn, dedup, results, pool_tag, stats)
                    cursor = (data.get("header") or {}).get("nextCursor")
                    pages += 1
                    await asyncio.sleep(0.05)

        cur_count = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
        print(f"[OpenAIRE 2025-2026] after q={q}: total={cur_count} (+{cur_count - before})", flush=True)

    after = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    added = after - before
    print(f"[OpenAIRE 2025-2026] finished added={added}, stats={stats}", flush=True)
    return added


async def harvest_openalex_2025_2026(
    client: httpx.AsyncClient,
    conn: sqlite3.Connection,
    dedup: DedupIndex,
    mailto: str,
) -> int:
    """Pull newest & highest-signal 2025-2026 OpenAlex works within free rate budget."""
    cfg = load_config()
    src_cache = SourceCache(cfg.data_dir / "sources_cache.json")
    limiter = RateLimiter(rps=5.0)
    budget = {"remaining": 80}
    stats = {"seen": 0, "rejected": 0, "deduped": 0}
    before = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]

    shards = [
        (
            "t10270_2026_recent",
            "topics.id:T10270,publication_year:2026,type:article|conference-paper|preprint|review,language:en,has_abstract:true,is_retracted:false",
            "publication_date:desc",
            30,
        ),
        (
            "t10270_2025_recent",
            "topics.id:T10270,publication_year:2025,type:article|conference-paper|preprint|review,language:en,has_abstract:true,is_retracted:false",
            "publication_date:desc",
            25,
        ),
        (
            "kw_2025_2026_hot",
            'publication_year:2025-2026,language:en,has_abstract:true,is_retracted:false,title_and_abstract.search:("x402" OR "ERC-8004" OR "EIP-7702" OR "stablecoin" OR "smart contract" OR "decentralized finance" OR "zero-knowledge" OR "rollup" OR "post-quantum")',
            "publication_date:desc",
            25,
        ),
    ]

    select_fields = (
        "id,doi,ids,title,publication_year,publication_date,type,cited_by_count,"
        "primary_location,best_oa_location,authorships,topics,abstract_inverted_index,"
        "referenced_works,open_access,is_retracted,language"
    )

    for sname, filt, sort_expr, max_pages in shards:
        cursor = "*"
        for p in range(1, max_pages + 1):
            if budget["remaining"] <= 10 or not cursor:
                break
            await limiter.wait()
            url = (
                f"https://api.openalex.org/works?filter={urllib.parse.quote(filt, safe=':,|()\"')}"
                f"&sort={sort_expr}&per-page=200&cursor={urllib.parse.quote(cursor)}"
                f"&select={select_fields}&mailto={urllib.parse.quote(mailto)}"
            )
            try:
                resp = await client.get(url, timeout=30.0)
                if "x-ratelimit-remaining" in resp.headers:
                    budget["remaining"] = int(float(resp.headers["x-ratelimit-remaining"]))
                if resp.status_code in (403, 429):
                    print(f"[OpenAlex:{sname}] rate limit HTTP {resp.status_code}", flush=True)
                    budget["remaining"] = 0
                    break
                if resp.status_code != 200:
                    break
                data = resp.json()
            except Exception as e:
                print(f"[OpenAlex:{sname}] err: {e}", flush=True)
                break

            results = data.get("results") or []
            if not results:
                break
            source_ids = set()
            for w in results:
                sid = ((w.get("primary_location") or {}).get("source") or {}).get("id")
                if sid:
                    source_ids.add(sid.split("/")[-1])
            await src_cache.ensure_sources(client, limiter, source_ids, mailto, budget)
            insert_openalex_batch(conn, dedup, results, "oa_2025_2026", src_cache, None, stats)
            cursor = (data.get("meta") or {}).get("next_cursor")
            if p % 10 == 0:
                print(f"[OpenAlex:{sname}] page={p} | total={conn.execute('SELECT COUNT(*) FROM papers').fetchone()[0]}", flush=True)

    src_cache.save()
    after = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    print(f"[OpenAlex 2025-2026] added={after - before}, stats={stats}", flush=True)
    return after - before


async def main_async() -> None:
    cfg = load_config()
    conn = connect_rw(cfg.db_path)
    dedup = DedupIndex(conn)
    before_total = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    print(f"[harvest_2025_2026] Starting DB total: {before_total}", flush=True)

    async with httpx.AsyncClient(headers={"User-Agent": cfg.user_agent}, follow_redirects=True) as client:
        iacr_added = await harvest_iacr_oai(client, conn, dedup, from_date="2025-01-01")
        ax_sub_added = await harvest_arxiv_oai_recent(
            client,
            conn,
            dedup,
            from_date="2025-01-01",
            sets=("cs:cs:CR", "cs:cs:DC", "cs:cs:GT", "cs:cs:SE", "cs:cs:NI", "q-fin"),
        )
        ax_latest_added = await harvest_arxiv_oai_recent(
            client,
            conn,
            dedup,
            from_date="2026-12-10",
            sets=("cs",),
        )
        oa_added = await harvest_openaire_2025_2026(client, conn, dedup)
        alex_added = await harvest_openalex_2025_2026(client, conn, dedup, mailto=cfg.openalex_mailto)

    print(
        f"[harvest_2025_2026] Added summary: iacr={iacr_added}, arxiv_sets={ax_sub_added}, "
        f"arxiv_dec={ax_latest_added}, openaire={oa_added}, openalex={alex_added}",
        flush=True,
    )

    cur = conn.cursor()
    cur.execute("""
        UPDATE authors SET
            paper_count = COALESCE((SELECT COUNT(*) FROM paper_authors pa WHERE pa.author_id = authors.author_id), 0),
            total_citations = COALESCE((SELECT SUM(p.citations) FROM paper_authors pa JOIN papers p ON p.paper_id = pa.paper_id WHERE pa.author_id = authors.author_id), 0)
    """)
    cur.execute("""
        UPDATE venues SET
            paper_count = COALESCE((SELECT COUNT(*) FROM papers p WHERE p.venue_key = venues.venue_key), 0),
            total_citations = COALESCE((SELECT SUM(p.citations) FROM papers p WHERE p.venue_key = venues.venue_key), 0)
    """)
    cur.execute("""
        UPDATE resources SET
            linked_paper_count = COALESCE((SELECT COUNT(*) FROM paper_resources pr WHERE pr.resource_id = resources.resource_id), 0)
    """)
    cats = [
        "zkp", "consensus", "smart-contracts", "defi", "mev", "layer2",
        "security", "privacy", "cryptography", "interoperability", "identity-governance", "p2p-networking",
    ]
    counts = {
        c: int(cur.execute("SELECT COUNT(*) FROM papers WHERE categories_json LIKE ?", (f'%"{c}"%',)).fetchone()[0])
        for c in cats
    }
    after_total = int(cur.execute("SELECT COUNT(*) FROM papers").fetchone()[0])
    cur.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('category_counts_json', ?)", (json.dumps(counts),))
    cur.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('total_papers', ?)", (str(after_total),))
    cur.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('built_at', ?)", (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),))
    conn.commit()
    rebuild_fts(conn)
    conn.close()
    print(f"[harvest_2025_2026] Final DB total: {after_total} (+{after_total - before_total} net new papers)", flush=True)


if __name__ == "__main__":
    asyncio.run(main_async())
