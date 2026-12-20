"""Multi-source, resumable, reputation-gated scholarly corpus ingestor.

Combines three authoritative scholarly sources:
1. OpenAlex (top-cited & flagship blockchain/crypto/consensus works + citation graph)
2. OpenAIRE Graph v2 (peer-reviewed European & global scholarly publications, cursor-paged)
3. DOAJ (Directory of Open Access Journals vetted peer-reviewed articles)
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sqlite3
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from ..config import RuntimeConfig, load_config
from ..db import connect_rw, init_schema, rebuild_fts
from ..normalize import (
    clean_doi,
    extract_arxiv_id,
    extract_github_repos,
    extract_iacr_id,
    normalize_title_key,
    paper_id_from_oa,
    reconstruct_abstract,
    short_openalex_id,
)
from .reputation import evaluate_paper

SELECT_FIELDS = (
    "id,doi,ids,title,publication_year,publication_date,type,cited_by_count,"
    "primary_location,best_oa_location,authorships,topics,abstract_inverted_index,"
    "referenced_works,open_access,is_retracted,language"
)


@dataclass(frozen=True)
class OpenAlexShard:
    name: str
    filter_expr: str
    pool_tag: str
    max_pages: int = 50


def build_openalex_shards() -> list[OpenAlexShard]:
    """Allocate key-free OpenAlex page=1..50 shards sorted by cited_by_count:desc."""
    t10270_base = (
        "topics.id:T10270,"
        "type:article|conference-paper|preprint|review|book-chapter,"
        "language:en,has_abstract:true,is_retracted:false"
    )
    kw_core = (
        '(blockchain OR "smart contract" OR cryptocurrency OR ethereum OR bitcoin OR '
        '"zero-knowledge" OR "zero knowledge" OR zk-SNARK OR zk-STARK OR '
        '"byzantine fault" OR "decentralized finance" OR DeFi OR "distributed ledger" OR '
        'rollup OR solidity OR MEV OR "proof of stake" OR "automated market maker" OR '
        '"threshold signature" OR "multi-party computation")'
    )
    return [
        # Flagship Cryptography & arXiv pools first
        OpenAlexShard(
            "oa_iacr_eprint",
            "primary_location.source.id:S2764847869,language:en,has_abstract:true,is_retracted:false",
            "iacr_eprint",
            max_pages=25,
        ),
        OpenAlexShard(
            "oa_arxiv_bc",
            f"primary_location.source.id:S4306400194,language:en,has_abstract:true,is_retracted:false,title_and_abstract.search:{kw_core}",
            "arxiv",
            max_pages=42,
        ),
        # Core T10270 sharded by year (sorted by citations desc -> captures all top-cited!)
        OpenAlexShard("oa_t10270_pre2020", f"{t10270_base},publication_year:<2020", "t10270", max_pages=50),
        OpenAlexShard("oa_t10270_2020_2021", f"{t10270_base},publication_year:2020-2021", "t10270", max_pages=50),
        OpenAlexShard("oa_t10270_2022", f"{t10270_base},publication_year:2022", "t10270", max_pages=50),
        OpenAlexShard("oa_t10270_2023", f"{t10270_base},publication_year:2023", "t10270", max_pages=50),
        OpenAlexShard("oa_t10270_2024", f"{t10270_base},publication_year:2024", "t10270", max_pages=50),
        OpenAlexShard("oa_t10270_2025_2026", f"{t10270_base},publication_year:2025-2026", "t10270", max_pages=50),
        # Crypto / Distributed Systems / Security / FinTech adjacent
        OpenAlexShard(
            "oa_crypto_distsys",
            f"topics.id:T10237|T10772|T10951|T11995,type:article|conference-paper|preprint|review,language:en,has_abstract:true,is_retracted:false,title_and_abstract.search:{kw_core}",
            "crypto_distsys",
            max_pages=50,
        ),
        # Cross-disciplinary high-impact blockchain papers
        OpenAlexShard(
            "oa_cross_cited",
            f"type:article|conference-paper|preprint|review,language:en,has_abstract:true,is_retracted:false,cited_by_count:>3,title_and_abstract.search:{kw_core}",
            "cross_cited",
            max_pages=50,
        ),
    ]


OPENAIRE_QUERIES: list[tuple[str, str, str | None, str | None, bool]] = [
    ("oaire_smart_contract", '"smart contract"', None, None, True),
    ("oaire_zkp", '"zero-knowledge"', None, None, True),
    ("oaire_zksnark", '"zk-SNARK"', None, None, True),
    ("oaire_byzantine", '"byzantine fault"', None, None, True),
    ("oaire_defi", '"decentralized finance"', None, None, True),
    ("oaire_pos", '"proof of stake"', None, None, True),
    ("oaire_amm", '"automated market maker"', None, None, True),
    ("oaire_solidity", "solidity", None, None, True),
    ("oaire_hyperledger", "hyperledger", None, None, True),
    ("oaire_threshold", '"threshold signature"', None, None, True),
    ("oaire_mpc", '"multi-party computation"', None, None, True),
    ("oaire_ethereum", "ethereum", None, None, True),
    ("oaire_cryptocurrency", "cryptocurrency", None, None, True),
    ("oaire_bitcoin", "bitcoin", None, None, True),
    ("oaire_dlt", '"distributed ledger"', None, None, True),
    ("oaire_consensus", '"consensus protocol"', None, None, True),
    # Shard main blockchain pool by publication date for 10x parallel cursor harvesting
    ("oaire_bc_pre2018", "blockchain", None, "2017-12-31", True),
    ("oaire_bc_2018", "blockchain", "2018-01-01", "2018-12-31", True),
    ("oaire_bc_2019", "blockchain", "2019-01-01", "2019-12-31", True),
    ("oaire_bc_2020", "blockchain", "2020-01-01", "2020-12-31", True),
    ("oaire_bc_2021_h1", "blockchain", "2021-01-01", "2021-06-30", True),
    ("oaire_bc_2021_h2", "blockchain", "2021-07-01", "2021-12-31", True),
    ("oaire_bc_2022_h1", "blockchain", "2022-01-01", "2022-06-30", True),
    ("oaire_bc_2022_h2", "blockchain", "2022-07-01", "2022-12-31", True),
    ("oaire_bc_2023_h1", "blockchain", "2023-01-01", "2023-06-30", True),
    ("oaire_bc_2023_h2", "blockchain", "2023-07-01", "2023-12-31", True),
    ("oaire_bc_2024_h1", "blockchain", "2024-01-01", "2024-06-30", True),
    ("oaire_bc_2024_h2", "blockchain", "2024-07-01", "2024-12-31", True),
    ("oaire_bc_2025", "blockchain", "2025-01-01", "2025-12-31", True),
    ("oaire_bc_2026", "blockchain", "2026-01-01", "2026-12-31", True),
    # Additional peer-reviewed applied-crypto, consensus, Web3 & DeFi pools
    ("oaire_zero_knowledge", '"zero knowledge"', None, None, True),
    ("oaire_dist_consensus", '"distributed consensus"', None, None, True),
    ("oaire_cons_algo", '"consensus algorithm"', None, None, True),
    ("oaire_byzantine_all", '"byzantine"', None, None, True),
    ("oaire_fhe", '"homomorphic encryption"', None, None, True),
    ("oaire_secret_sharing", '"secret sharing"', None, None, True),
    ("oaire_verifiable", '"verifiable"', None, None, True),
    ("oaire_digital_currency", '"digital currency"', None, None, True),
    ("oaire_cbdc", '"central bank digital"', None, None, True),
    ("oaire_nft", '"non-fungible"', None, None, True),
    ("oaire_dao", '"decentralized autonomous"', None, None, True),
    ("oaire_rollup", '"rollup"', None, None, True),
    ("oaire_sharding", '"sharding"', None, None, True),
    ("oaire_cross_chain", '"cross-chain"', None, None, True),
    ("oaire_stablecoin", '"stablecoin"', None, None, True),
    ("oaire_ssi", '"self-sovereign"', None, None, True),
    ("oaire_merkle", '"merkle"', None, None, True),
    ("oaire_ecc", '"elliptic curve"', None, None, True),
    ("oaire_post_quantum", '"post-quantum"', None, None, True),
    ("oaire_lattice", '"lattice-based"', None, None, True),
    ("oaire_cryptographic", '"cryptographic"', None, None, True),
    ("oaire_privacy_pres", '"privacy-preserving"', None, None, True),
    # High-signal peer-reviewed applied cryptography & distributed systems foundations
    ("oaire_digital_sig", '"digital signature"', None, None, True),
    ("oaire_sig_scheme", '"signature scheme"', None, None, True),
    ("oaire_public_key", '"public key"', None, None, True),
    ("oaire_group_sig", '"group signature"', None, None, True),
    ("oaire_blind_sig", '"blind signature"', None, None, True),
    ("oaire_abe", '"attribute-based encryption"', None, None, True),
    ("oaire_key_exchange", '"key exchange"', None, None, True),
    ("oaire_dht", '"distributed hash table"', None, None, True),
    ("oaire_garbled", '"garbled circuit"', None, None, True),
    ("oaire_ecash", '"electronic cash"', None, None, True),
    ("oaire_pir", '"private information retrieval"', None, None, True),
    ("oaire_smc", '"secure multiparty"', None, None, True),
    ("oaire_hash_fn", '"hash function"', None, None, True),
    ("oaire_cryptosystem", '"cryptosystem"', None, None, True),
    ("oaire_paxos", '"paxos"', None, None, True),
    ("oaire_smr", '"state machine replication"', None, None, True),
]

DOAJ_QUERIES: list[tuple[str, str]] = [
    ("doaj_blockchain", "blockchain"),
    ("doaj_cryptocurrency", "cryptocurrency"),
    ("doaj_smart_contract", '"smart contract"'),
    ("doaj_dlt", '"distributed ledger"'),
    ("doaj_zkp", '"zero knowledge"'),
]


class RateLimiter:
    def __init__(self, rps: float = 6.0):
        self._interval = 1.0 / rps
        self._lock = asyncio.Lock()
        self._next_time = 0.0

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            if now < self._next_time:
                await asyncio.sleep(self._next_time - now)
                now = time.monotonic()
            self._next_time = max(now, self._next_time) + self._interval


class SourceCache:
    def __init__(self, cache_path: Path):
        self.cache_path = cache_path
        self.data: dict[str, dict[str, Any]] = {}
        if cache_path.exists():
            try:
                self.data = json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                self.data = {}

    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.data), encoding="utf-8")

    async def ensure_sources(
        self,
        client: httpx.AsyncClient,
        limiter: RateLimiter,
        source_ids: set[str],
        mailto: str,
        budget: dict[str, int],
    ) -> None:
        missing = [sid for sid in source_ids if sid and sid not in self.data]
        if not missing or budget["remaining"] <= 20:
            return
        for i in range(0, len(missing), 50):
            if budget["remaining"] <= 20:
                break
            batch = missing[i : i + 50]
            url = (
                "https://api.openalex.org/sources?filter=openalex:"
                + "|".join(batch)
                + f"&per-page=50&select=id,display_name,type,host_organization_name,is_core,summary_stats&mailto={urllib.parse.quote(mailto)}"
            )
            for attempt in range(3):
                await limiter.wait()
                try:
                    resp = await client.get(url, timeout=25.0)
                    if "x-ratelimit-remaining" in resp.headers:
                        budget["remaining"] = int(float(resp.headers["x-ratelimit-remaining"]))
                    if resp.status_code == 200:
                        for s in resp.json().get("results", []):
                            sid = s["id"].split("/")[-1]
                            ss = s.get("summary_stats") or {}
                            self.data[sid] = {
                                "name": s.get("display_name") or "",
                                "type": s.get("type") or "",
                                "publisher": s.get("host_organization_name") or "",
                                "is_core": bool(s.get("is_core")),
                                "h_index": int(ss.get("h_index") or 0),
                                "two_yr_citedness": float(ss.get("2yr_mean_citedness") or 0.0),
                            }
                        break
                    elif resp.status_code in (429, 500, 502, 503, 504):
                        await asyncio.sleep(1.5 * (attempt + 1))
                except Exception:
                    await asyncio.sleep(1.0 * (attempt + 1))
            for sid in batch:
                self.data.setdefault(
                    sid,
                    {"name": "", "type": "", "publisher": "", "is_core": False, "h_index": 0, "two_yr_citedness": 0.0},
                )


class DedupIndex:
    """In-memory deduplication across OpenAlex, OpenAIRE, and DOAJ."""

    def __init__(self, conn: sqlite3.Connection):
        self.dois: set[str] = set()
        self.arxivs: set[str] = set()
        self.iacrs: set[str] = set()
        self.titles: set[str] = set()
        for r in conn.execute("SELECT doi, arxiv_id, iacr_id, title FROM papers"):
            if r["doi"]:
                self.dois.add(r["doi"].lower())
            if r["arxiv_id"]:
                self.arxivs.add(r["arxiv_id"].lower())
            if r["iacr_id"]:
                self.iacrs.add(r["iacr_id"].lower())
            tk = normalize_title_key(r["title"])
            if tk:
                self.titles.add(tk)

    def seen_or_add(
        self,
        doi: str | None,
        arxiv_id: str | None,
        title: str,
        iacr_id: str | None = None,
    ) -> bool:
        d = doi.lower() if doi else None
        a = arxiv_id.lower() if arxiv_id else None
        i = iacr_id.lower() if iacr_id else None
        tk = normalize_title_key(title)
        if (
            (d and d in self.dois)
            or (a and a in self.arxivs)
            or (i and i in self.iacrs)
            or (tk and tk in self.titles)
        ):
            return True
        if d:
            self.dois.add(d)
        if a:
            self.arxivs.add(a)
        if i:
            self.iacrs.add(i)
        if tk:
            self.titles.add(tk)
        return False


def _flush_records(
    conn: sqlite3.Connection,
    paper_rows: list[tuple[Any, ...]],
    author_upserts: list[tuple[Any, ...]],
    pa_rows: list[tuple[Any, ...]],
    inst_upserts: list[tuple[Any, ...]],
    venue_upserts: list[tuple[Any, ...]],
    res_rows: list[tuple[Any, ...]],
    pr_rows: list[tuple[Any, ...]],
) -> None:
    cur = conn.cursor()
    if paper_rows:
        cur.executemany(
            """
            INSERT INTO papers (
                paper_id, openalex_id, doi, arxiv_id, iacr_id, title, abstract,
                year, published_date, work_type, citations, venue_key, venue_name,
                venue_tier, reputation_score, categories_json, concepts_json, concepts_text,
                authors_json, authors_text, primary_url, pdf_url, is_oa, has_code, source_pool
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(paper_id) DO UPDATE SET
                citations = MAX(papers.citations, excluded.citations),
                reputation_score = MAX(papers.reputation_score, excluded.reputation_score),
                pdf_url = COALESCE(papers.pdf_url, excluded.pdf_url),
                arxiv_id = COALESCE(papers.arxiv_id, excluded.arxiv_id),
                iacr_id = COALESCE(papers.iacr_id, excluded.iacr_id)
            """,
            paper_rows,
        )
    if author_upserts:
        cur.executemany(
            """
            INSERT INTO authors (author_id, name, orcid, last_institution_id, last_institution_name)
            VALUES (?,?,?,?,?)
            ON CONFLICT(author_id) DO UPDATE SET
                last_institution_id = COALESCE(excluded.last_institution_id, authors.last_institution_id),
                last_institution_name = COALESCE(excluded.last_institution_name, authors.last_institution_name)
            """,
            author_upserts,
        )
    if pa_rows:
        cur.executemany(
            "INSERT OR IGNORE INTO paper_authors (paper_id, author_id, position, institution_id) VALUES (?,?,?,?)",
            pa_rows,
        )
    if inst_upserts:
        cur.executemany(
            "INSERT OR IGNORE INTO institutions (institution_id, name, country_code, inst_type) VALUES (?,?,?,?)",
            inst_upserts,
        )
    if venue_upserts:
        cur.executemany(
            """
            INSERT INTO venues (venue_key, name, venue_type, publisher, tier, h_index, two_yr_citedness)
            VALUES (?,?,?,?,?,?,?)
            ON CONFLICT(venue_key) DO UPDATE SET
                h_index = MAX(venues.h_index, excluded.h_index),
                two_yr_citedness = MAX(venues.two_yr_citedness, excluded.two_yr_citedness)
            """,
            venue_upserts,
        )
    if res_rows:
        cur.executemany(
            """
            INSERT INTO resources (resource_id, kind, provider, provider_key, title, url, description)
            VALUES (?,?,?,?,?,?,?)
            ON CONFLICT(resource_id) DO NOTHING
            """,
            res_rows,
        )
    if pr_rows:
        cur.executemany(
            "INSERT OR IGNORE INTO paper_resources (paper_id, resource_id, relationship, evidence) VALUES (?,?,?,?)",
            pr_rows,
        )
    conn.commit()


def _extract_oa_identifiers(work: dict[str, Any]) -> tuple[str | None, str | None, str | None, str | None, str | None]:
    ids = work.get("ids") or {}
    doi = clean_doi(work.get("doi") or ids.get("doi"))
    prim = work.get("primary_location") or {}
    best_oa = work.get("best_oa_location") or {}
    oa = work.get("open_access") or {}

    landing = prim.get("landing_page_url") or best_oa.get("landing_page_url") or work.get("id")
    pdf_url = best_oa.get("pdf_url") or prim.get("pdf_url") or oa.get("oa_url")

    arxiv_id = extract_arxiv_id(ids.get("arxiv"))
    if not arxiv_id and doi and "arxiv." in doi:
        arxiv_id = extract_arxiv_id(doi.split("arxiv.", 1)[-1])
    if not arxiv_id:
        for candidate in (landing, pdf_url):
            if candidate and "arxiv.org" in candidate.lower():
                arxiv_id = extract_arxiv_id(candidate)
                if arxiv_id:
                    break

    iacr_id = None
    for candidate in (landing, pdf_url):
        if candidate and "eprint.iacr.org" in candidate.lower():
            iacr_id = extract_iacr_id(candidate)
            if iacr_id:
                break

    if arxiv_id and not pdf_url:
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
    if iacr_id and not pdf_url:
        pdf_url = f"https://eprint.iacr.org/{iacr_id}.pdf"
    return doi, arxiv_id, iacr_id, landing, pdf_url


def insert_openalex_batch(
    conn: sqlite3.Connection,
    dedup: DedupIndex,
    works: list[dict[str, Any]],
    pool_tag: str,
    source_cache: SourceCache,
    raw_refs_file: Any,
    stats: dict[str, int],
) -> None:
    paper_rows, author_upserts, pa_rows, inst_upserts, venue_upserts, res_rows, pr_rows = [], [], [], [], [], [], []

    for w in works:
        stats["seen"] += 1
        oa_id = short_openalex_id(w.get("id"))
        if not oa_id:
            continue
        pid = paper_id_from_oa(oa_id)
        title = (w.get("title") or "").strip()
        abstract = reconstruct_abstract(w.get("abstract_inverted_index"))
        work_type = w.get("type") or ""
        lang = w.get("language")
        is_retracted = bool(w.get("is_retracted"))
        citations = int(w.get("cited_by_count") or 0)
        year = w.get("publication_year")
        pub_date = w.get("publication_date") or (f"{year}-01-01" if year else None)

        prim = w.get("primary_location") or {}
        src = prim.get("source") or {}
        src_id = short_openalex_id(src.get("id"))
        src_meta = source_cache.data.get(src_id or "", {})
        src_name = src.get("display_name") or src_meta.get("name") or ""
        src_type = src.get("type") or src_meta.get("type") or ""
        publisher = src.get("host_organization_name") or src_meta.get("publisher") or ""
        h_idx = int(src_meta.get("h_index") or 0)
        c2 = float(src_meta.get("two_yr_citedness") or 0.0)

        topics = w.get("topics") or []
        has_bc_topic = any((t.get("id") or "").endswith("/T10270") for t in topics)
        doi, arxiv_id, iacr_id, primary_url, pdf_url = _extract_oa_identifiers(w)
        authorships = w.get("authorships") or []

        decision = evaluate_paper(
            title=title,
            abstract=abstract,
            work_type=work_type,
            language=lang,
            is_retracted=is_retracted,
            citations=citations,
            year=year,
            authors_count=len(authorships),
            source_id=src_id,
            source_name=src_name,
            source_type=src_type,
            publisher=publisher,
            source_h_index=h_idx,
            source_2yr_citedness=c2,
            has_blockchain_topic=has_bc_topic,
            doi=doi,
            arxiv_id=arxiv_id,
            iacr_id=iacr_id,
        )
        if not decision.accepted:
            stats["rejected"] += 1
            continue

        # Record identifiers in dedup index (if duplicate across pools with lower citation, still skip)
        existing_row = conn.execute("SELECT 1 FROM papers WHERE paper_id = ?", (pid,)).fetchone()
        if not existing_row and dedup.seen_or_add(doi, arxiv_id, title):
            stats["deduped"] += 1
            continue

        authors_list, author_names = [], []
        for pos, au in enumerate(authorships):
            a_obj = au.get("author") or {}
            a_short = short_openalex_id(a_obj.get("id"))
            a_name = (a_obj.get("display_name") or "").strip()
            if not a_short or not a_name:
                continue
            aid = f"aut_{a_short}"
            insts = au.get("institutions") or []
            inst_id = None
            inst_name = None
            if insts:
                i0 = insts[0]
                i_short = short_openalex_id(i0.get("id"))
                i_name = (i0.get("display_name") or "").strip()
                if i_short and i_name:
                    inst_id = f"ins_{i_short}"
                    inst_name = i_name
                    inst_upserts.append((inst_id, i_name, i0.get("country_code") or "", i0.get("type") or ""))
            author_upserts.append((aid, a_name, a_obj.get("orcid") or "", inst_id, inst_name))
            pa_rows.append((pid, aid, pos, inst_id))
            authors_list.append({"id": aid, "name": a_name, "institution_id": inst_id, "institution_name": inst_name})
            author_names.append(a_name)

        if not authors_list:
            stats["rejected"] += 1
            continue

        concepts_list, concept_names = [], []
        for t in topics[:6]:
            tname = (t.get("display_name") or "").strip()
            if tname:
                concepts_list.append({"name": tname, "score": round(float(t.get("score") or 0.0), 4)})
                concept_names.append(tname)

        gh_repos = extract_github_repos(f"{abstract} {primary_url or ''}")
        for repo in gh_repos:
            rid = f"res_gh_{repo.lower().replace('/', '__')}"
            res_rows.append((rid, "codebase", "github", repo.lower(), repo, f"https://github.com/{repo}", f"Code repository referenced in '{title[:120]}'"))
            pr_rows.append((pid, rid, "code_for_or_mentioned", f"Extracted from paper abstract/metadata ({year or 'n/a'})"))

        venue_key = src_id or ""
        if venue_key and src_name:
            venue_upserts.append((venue_key, src_name, src_type, publisher, decision.tier, h_idx, c2))

        is_oa = 1 if ((w.get("open_access") or {}).get("is_oa") or arxiv_id or iacr_id) else 0
        paper_rows.append(
            (
                pid, oa_id, doi, arxiv_id, iacr_id, title, abstract, year, pub_date, work_type,
                citations, venue_key, src_name, decision.tier, decision.score,
                json.dumps(decision.categories), json.dumps(concepts_list), " ; ".join(concept_names),
                json.dumps(authors_list[:30]), " , ".join(author_names[:30]),
                primary_url, pdf_url, is_oa, 1 if gh_repos else 0, pool_tag,
            )
        )
        refs = [short_openalex_id(r) for r in (w.get("referenced_works") or []) if r]
        refs = [r for r in refs if r]
        if refs and raw_refs_file is not None:
            raw_refs_file.write(json.dumps({"p": pid, "r": refs}) + "\n")

    _flush_records(conn, paper_rows, author_upserts, pa_rows, inst_upserts, venue_upserts, res_rows, pr_rows)


def _stable_id(prefix: str, key: str) -> str:
    return f"{prefix}_{hashlib.sha1(key.encode('utf-8')).hexdigest()[:14]}"


def insert_openaire_batch(
    conn: sqlite3.Connection,
    dedup: DedupIndex,
    results: list[dict[str, Any]],
    pool_tag: str,
    stats: dict[str, int],
) -> None:
    paper_rows, author_upserts, pa_rows, inst_upserts, venue_upserts, res_rows, pr_rows = [], [], [], [], [], [], []

    for r in results:
        stats["seen"] += 1
        title = (r.get("mainTitle") or "").strip()
        descs = [d for d in (r.get("descriptions") or []) if isinstance(d, str) and len(d.strip()) > 30]
        abstract = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", " ".join(descs))).strip()
        lang_code = ((r.get("language") or {}).get("code") or "").lower()

        # Extract DOI / arXiv / URL / PDF / peer-reviewed instance info
        doi = None
        arxiv_id = None
        iacr_id = None
        for p in (r.get("pids") or []):
            sc = (p.get("scheme") or "").lower()
            val = p.get("value") or ""
            if sc == "doi" and not doi:
                doi = clean_doi(val)
            elif sc == "arxiv" and not arxiv_id:
                arxiv_id = extract_arxiv_id(val)

        instances = r.get("instances") or []
        is_peer_rev = any(ins.get("refereed") == "peerReviewed" for ins in instances)
        primary_url = None
        pdf_url = None
        hosted_by = ""
        is_oa = 0
        for ins in instances:
            for ai in (ins.get("alternateIdentifiers") or []):
                if (ai.get("scheme") or "").lower() == "doi" and not doi:
                    doi = clean_doi(ai.get("value"))
            urls = ins.get("urls") or []
            for u in urls:
                if not primary_url:
                    primary_url = u
                if "arxiv.org" in u.lower() and not arxiv_id:
                    arxiv_id = extract_arxiv_id(u)
                if "eprint.iacr.org" in u.lower() and not iacr_id:
                    iacr_id = extract_iacr_id(u)
                if u.lower().endswith(".pdf") and not pdf_url:
                    pdf_url = u
            hb = (ins.get("hostedBy") or {}).get("value") or ""
            if hb == "Unknown Repository":
                hb = ""
            if hb and not hosted_by:
                hosted_by = hb
            if ((ins.get("accessRight") or {}).get("label") or "").upper() == "OPEN":
                is_oa = 1

        if arxiv_id and not pdf_url:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
        if iacr_id and not pdf_url:
            pdf_url = f"https://eprint.iacr.org/{iacr_id}.pdf"
        if not primary_url and doi:
            primary_url = f"https://doi.org/{doi}"

        container = (r.get("container") or {}).get("name") or ""
        publisher = (r.get("publisher") or "").strip()
        venue_name = container or hosted_by or publisher
        cites = int(((r.get("indicators") or {}).get("citationImpact") or {}).get("citationCount") or 0)
        pub_date = (r.get("publicationDate") or "")[:10]
        year = int(pub_date[:4]) if len(pub_date) >= 4 and pub_date[:4].isdigit() else None
        authors_raw = r.get("authors") or []

        # Strict reputation gate: require DOI or named container/venue, plus peer_reviewed/trusted/cited
        if not doi and not container and not arxiv_id and not iacr_id:
            stats["rejected"] += 1
            continue

        work_type = "article"
        if any("conference" in ((ins.get("type") or "").lower()) for ins in instances):
            work_type = "conference-paper"
        elif arxiv_id or iacr_id:
            work_type = "preprint"

        # If OpenAIRE marked peerReviewed and has container/DOI, provide baseline trusted signal via source_2yr_citedness proxy
        decision = evaluate_paper(
            title=title,
            abstract=abstract,
            work_type=work_type,
            language=lang_code or "en",
            is_retracted=False,
            citations=max(cites, 1 if (is_peer_rev and (doi or container)) else 0),
            year=year,
            authors_count=len(authors_raw),
            source_id="S4306400194" if arxiv_id and not container else ("S2764847869" if iacr_id else None),
            source_name=venue_name,
            source_type="conference" if work_type == "conference-paper" else "journal",
            publisher=publisher,
            source_h_index=20 if is_peer_rev else 0,
            source_2yr_citedness=2.0 if (is_peer_rev and container and doi) else 0.0,
            has_blockchain_topic=False,
            doi=doi,
            arxiv_id=arxiv_id,
            iacr_id=iacr_id,
        )
        if not decision.accepted:
            stats["rejected"] += 1
            continue

        if dedup.seen_or_add(doi, arxiv_id, title):
            stats["deduped"] += 1
            continue

        oaire_id = str(r.get("id") or f"{title}:{year}")
        pid = _stable_id("bcp_oa", oaire_id)

        authors_list, author_names = [], []
        for pos, au in enumerate(authors_raw[:30]):
            aname = (au.get("fullName") or "").strip()
            if not aname:
                continue
            orcid = ((au.get("pid") or {}).get("value") or "") if isinstance(au.get("pid"), dict) else ""
            aid = _stable_id("aut_oa", orcid or aname.lower())
            author_upserts.append((aid, aname, orcid, None, None))
            pa_rows.append((pid, aid, pos, None))
            authors_list.append({"id": aid, "name": aname, "institution_id": None, "institution_name": None})
            author_names.append(aname)

        if not authors_list:
            stats["rejected"] += 1
            continue

        subjects = []
        for s in (r.get("subjects") or [])[:6]:
            val = ((s.get("subject") or {}).get("value") or "").strip()
            if val:
                subjects.append(val)
        concepts_list = [{"name": s, "score": 0.5} for s in subjects]

        gh_text = f"{abstract} {r.get('codeRepositoryUrl') or ''} {primary_url or ''}"
        gh_repos = extract_github_repos(gh_text)
        for repo in gh_repos:
            rid = f"res_gh_{repo.lower().replace('/', '__')}"
            res_rows.append((rid, "codebase", "github", repo.lower(), repo, f"https://github.com/{repo}", f"Code repository referenced in '{title[:120]}'"))
            pr_rows.append((pid, rid, "code_for_or_mentioned", f"Extracted from OpenAIRE record ({year or 'n/a'})"))

        venue_key = _stable_id("ven", venue_name.lower()) if venue_name else ""
        if venue_key and venue_name:
            venue_upserts.append((venue_key, venue_name, work_type, publisher, decision.tier, 0, 0.0))

        paper_rows.append(
            (
                pid, None, doi, arxiv_id, iacr_id, title, abstract, year, pub_date or None, work_type,
                cites, venue_key, venue_name, decision.tier, decision.score,
                json.dumps(decision.categories), json.dumps(concepts_list), " ; ".join(subjects),
                json.dumps(authors_list), " , ".join(author_names),
                primary_url, pdf_url, is_oa, 1 if gh_repos else 0, pool_tag,
            )
        )

    _flush_records(conn, paper_rows, author_upserts, pa_rows, inst_upserts, venue_upserts, res_rows, pr_rows)


def insert_doaj_batch(
    conn: sqlite3.Connection,
    dedup: DedupIndex,
    results: list[dict[str, Any]],
    stats: dict[str, int],
) -> None:
    paper_rows, author_upserts, pa_rows, inst_upserts, venue_upserts, res_rows, pr_rows = [], [], [], [], [], [], []

    for item in results:
        stats["seen"] += 1
        bj = item.get("bibjson") or {}
        title = (bj.get("title") or "").strip()
        abstract = (bj.get("abstract") or "").strip()
        journal = bj.get("journal") or {}
        langs = [l.lower() for l in (journal.get("language") or ["en"])]
        if langs and not any(l in ("en", "eng", "english") for l in langs):
            stats["rejected"] += 1
            continue

        doi = None
        for ident in (bj.get("identifier") or []):
            if (ident.get("type") or "").lower() == "doi":
                doi = clean_doi(ident.get("id"))
                break
        primary_url = None
        for lk in (bj.get("link") or []):
            if lk.get("url"):
                primary_url = lk["url"]
                break

        year_raw = bj.get("year")
        year = int(year_raw) if str(year_raw or "").isdigit() else None
        venue_name = (journal.get("title") or "").strip()
        publisher = (journal.get("publisher") or "").strip()
        authors_raw = bj.get("author") or []

        # DOAJ journals are peer-reviewed open-access journals; still apply domain + blocklist + English gate
        decision = evaluate_paper(
            title=title,
            abstract=abstract,
            work_type="article",
            language="en",
            is_retracted=False,
            citations=1,
            year=year,
            authors_count=len(authors_raw),
            source_id=None,
            source_name=venue_name,
            source_type="journal",
            publisher=publisher or "DOAJ",
            source_h_index=20,
            source_2yr_citedness=1.8,
            has_blockchain_topic=False,
            doi=doi,
        )
        if not decision.accepted:
            stats["rejected"] += 1
            continue

        if dedup.seen_or_add(doi, None, title):
            stats["deduped"] += 1
            continue

        pid = _stable_id("bcp_dj", str(item.get("id") or doi or title))
        authors_list, author_names = [], []
        for pos, au in enumerate(authors_raw[:30]):
            aname = (au.get("name") or "").strip()
            if not aname:
                continue
            aid = _stable_id("aut_dj", aname.lower())
            author_upserts.append((aid, aname, "", None, None))
            pa_rows.append((pid, aid, pos, None))
            authors_list.append({"id": aid, "name": aname, "institution_id": None, "institution_name": None})
            author_names.append(aname)
        if not authors_list:
            continue

        kws = [k.strip() for k in (bj.get("keywords") or []) if isinstance(k, str) and k.strip()][:6]
        concepts_list = [{"name": k, "score": 0.5} for k in kws]
        gh_repos = extract_github_repos(f"{abstract} {primary_url or ''}")
        for repo in gh_repos:
            rid = f"res_gh_{repo.lower().replace('/', '__')}"
            res_rows.append((rid, "codebase", "github", repo.lower(), repo, f"https://github.com/{repo}", f"Code repository referenced in '{title[:120]}'"))
            pr_rows.append((pid, rid, "code_for_or_mentioned", f"Extracted from DOAJ paper ({year or 'n/a'})"))

        venue_key = _stable_id("ven", venue_name.lower()) if venue_name else ""
        if venue_key and venue_name:
            venue_upserts.append((venue_key, venue_name, "journal", publisher, decision.tier, 0, 0.0))

        paper_rows.append(
            (
                pid, None, doi, None, None, title, abstract, year, f"{year}-01-01" if year else None, "article",
                0, venue_key, venue_name, decision.tier, decision.score,
                json.dumps(decision.categories), json.dumps(concepts_list), " ; ".join(kws),
                json.dumps(authors_list), " , ".join(author_names),
                primary_url, None, 1, 1 if gh_repos else 0, "doaj",
            )
        )

    _flush_records(conn, paper_rows, author_upserts, pa_rows, inst_upserts, venue_upserts, res_rows, pr_rows)


async def run_openalex_phase(
    client: httpx.AsyncClient,
    conn: sqlite3.Connection,
    dedup: DedupIndex,
    source_cache: SourceCache,
    state: dict[str, Any],
    state_path: Path,
    raw_refs_file: Any,
    mailto: str,
    stats: dict[str, int],
    max_pages_override: int | None = None,
) -> None:
    limiter = RateLimiter(rps=6.5)
    budget = {"remaining": 480}
    shards = build_openalex_shards()

    for sh in shards:
        sstate = state.setdefault(sh.name, {"page": 1, "done": False})
        if sstate.get("done") or budget["remaining"] <= 20:
            continue
        max_p = min(sh.max_pages, max_pages_override) if max_pages_override else sh.max_pages
        page = int(sstate.get("page") or 1)

        while page <= max_p and budget["remaining"] > 20:
            url = (
                f"https://api.openalex.org/works?"
                f"filter={urllib.parse.quote(sh.filter_expr)}"
                f"&sort=cited_by_count:desc&per-page=200&page={page}"
                f"&select={SELECT_FIELDS}&mailto={urllib.parse.quote(mailto)}"
            )
            data = None
            for attempt in range(4):
                await limiter.wait()
                try:
                    resp = await client.get(url, timeout=35.0)
                    if "x-ratelimit-remaining" in resp.headers:
                        budget["remaining"] = int(float(resp.headers["x-ratelimit-remaining"]))
                    if resp.status_code == 200:
                        data = resp.json()
                        break
                    if resp.status_code == 429:
                        print(f"[OpenAlex] Rate limit hit (remaining={budget['remaining']}); moving to OpenAIRE/DOAJ.", flush=True)
                        budget["remaining"] = 0
                        break
                    if resp.status_code in (500, 502, 503, 504):
                        await asyncio.sleep(2.0 * (attempt + 1))
                    else:
                        print(f"[{sh.name}] HTTP {resp.status_code}: {resp.text[:160]}", flush=True)
                        break
                except Exception as e:
                    print(f"[{sh.name}] err: {e}", flush=True)
                    await asyncio.sleep(2.0 * (attempt + 1))

            if not data or budget["remaining"] <= 20:
                break

            results = data.get("results") or []
            if not results:
                sstate["done"] = True
                break

            sids = {short_openalex_id(((w.get("primary_location") or {}).get("source") or {}).get("id")) for w in results}
            sids.discard(None)
            await source_cache.ensure_sources(client, limiter, sids, mailto, budget)  # type: ignore[arg-type]

            insert_openalex_batch(conn, dedup, results, sh.pool_tag, source_cache, raw_refs_file, stats)
            total_avail = int((data.get("meta") or {}).get("count") or 0)
            if page * 200 >= total_avail or page >= max_p:
                sstate["done"] = True
            page += 1
            sstate["page"] = page
            state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

            if page % 10 == 1:
                cnt = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
                print(
                    f"[{sh.name}] page={page-1}/{max_p} | papers={cnt} | oa_rem={budget['remaining']} | rej={stats['rejected']} | dedup={stats['deduped']}",
                    flush=True,
                )
        source_cache.save()


async def run_openaire_phase(
    client: httpx.AsyncClient,
    conn: sqlite3.Connection,
    dedup: DedupIndex,
    state: dict[str, Any],
    state_path: Path,
    stats: dict[str, int],
    target_papers: int,
    max_pages_per_query: int | None = None,
    concurrency: int = 10,
) -> None:
    db_lock = asyncio.Lock()
    sem = asyncio.Semaphore(concurrency)

    async def worker(qname: str, qexpr: str, d_from: str | None, d_to: str | None, peer_only: bool) -> None:
        async with sem:
            sstate = state.setdefault(qname, {"cursor": "*", "done": False, "pages": 0})
            if sstate.get("done"):
                return
            cursor = sstate.get("cursor") or "*"
            pages = int(sstate.get("pages") or 0)

            while cursor:
                if max_pages_per_query is not None and pages >= max_pages_per_query:
                    break
                async with db_lock:
                    cur_count = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
                if cur_count >= target_papers:
                    break

                date_qs = ""
                if d_from:
                    date_qs += f"&fromPublicationDate={d_from}"
                if d_to:
                    date_qs += f"&toPublicationDate={d_to}"
                peer_qs = "&isPeerReviewed=true" if peer_only else ""

                url = (
                    "https://api.openaire.eu/graph/v2/researchProducts?"
                    f"search={urllib.parse.quote(qexpr)}&type=publication{peer_qs}"
                    f"{date_qs}&pageSize=100&cursor={urllib.parse.quote(cursor)}"
                )
                data = None
                for attempt in range(4):
                    try:
                        resp = await client.get(url, timeout=35.0)
                        if resp.status_code == 200:
                            data = resp.json()
                            break
                        if resp.status_code in (429, 500, 502, 503, 504):
                            await asyncio.sleep(2.0 * (attempt + 1))
                        else:
                            print(f"[{qname}] HTTP {resp.status_code}: {resp.text[:160]}", flush=True)
                            break
                    except Exception as e:
                        print(f"[{qname}] err: {e}", flush=True)
                        await asyncio.sleep(2.0 * (attempt + 1))

                if not data:
                    break
                results = data.get("results") or []
                if not results:
                    async with db_lock:
                        sstate["done"] = True
                        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
                    break

                async with db_lock:
                    insert_openaire_batch(conn, dedup, results, "openaire_peer_reviewed", stats)
                    pages += 1
                    next_cursor = (data.get("header") or {}).get("nextCursor")
                    sstate["cursor"] = next_cursor
                    sstate["pages"] = pages
                    if not next_cursor:
                        sstate["done"] = True
                    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
                    if pages % 25 == 0:
                        cnt = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
                        print(
                            f"[{qname}] page={pages} | papers={cnt}/{target_papers} | rej={stats['rejected']} | dedup={stats['deduped']}",
                            flush=True,
                        )
                cursor = next_cursor

    await asyncio.gather(*(worker(qn, qe, df, dt, po) for qn, qe, df, dt, po in OPENAIRE_QUERIES))


async def run_doaj_phase(
    client: httpx.AsyncClient,
    conn: sqlite3.Connection,
    dedup: DedupIndex,
    state: dict[str, Any],
    state_path: Path,
    stats: dict[str, int],
    target_papers: int,
    max_pages_per_query: int | None = None,
) -> None:
    for qname, qexpr in DOAJ_QUERIES:
        cur_count = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
        if cur_count >= target_papers:
            break
        sstate = state.setdefault(qname, {"page": 1, "done": False})
        if sstate.get("done"):
            continue
        page = int(sstate.get("page") or 1)
        while True:
            if max_pages_per_query is not None and page > max_pages_per_query:
                break
            cur_count = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
            if cur_count >= target_papers:
                break
            url = f"https://doaj.org/api/search/articles/{urllib.parse.quote(qexpr)}?pageSize=100&page={page}"
            data = None
            for attempt in range(4):
                try:
                    resp = await client.get(url, timeout=30.0)
                    if resp.status_code == 200:
                        data = resp.json()
                        break
                    await asyncio.sleep(2.0 * (attempt + 1))
                except Exception:
                    await asyncio.sleep(2.0 * (attempt + 1))
            if not data:
                break
            results = data.get("results") or []
            if not results:
                sstate["done"] = True
                break
            insert_doaj_batch(conn, dedup, results, stats)
            total = int(data.get("total") or 0)
            if page * 100 >= total or page >= 100:
                sstate["done"] = True
            page += 1
            sstate["page"] = page
            state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
            if page % 15 == 1:
                cnt = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
                print(f"[{qname}] page={page-1} | papers={cnt}/{target_papers}", flush=True)
            if sstate.get("done"):
                break
            await asyncio.sleep(0.15)


def finalize_graph_and_counts(conn: sqlite3.Connection, refs_jsonl: Path) -> None:
    print("Building in-corpus citation graph...", flush=True)
    cur = conn.cursor()
    oa_to_pid = dict(cur.execute("SELECT openalex_id, paper_id FROM papers WHERE openalex_id IS NOT NULL").fetchall())

    if refs_jsonl.exists():
        edge_batch = []
        with open(refs_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                citing = rec["p"]
                for r_oa in rec["r"]:
                    cited = oa_to_pid.get(r_oa)
                    if cited and cited != citing:
                        edge_batch.append((citing, cited))
                if len(edge_batch) >= 50000:
                    cur.executemany("INSERT OR IGNORE INTO paper_citations (citing_paper_id, cited_paper_id) VALUES (?,?)", edge_batch)
                    edge_batch.clear()
        if edge_batch:
            cur.executemany("INSERT OR IGNORE INTO paper_citations (citing_paper_id, cited_paper_id) VALUES (?,?)", edge_batch)
        conn.commit()

    print("Updating aggregate author/venue/institution/resource counts...", flush=True)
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
        UPDATE institutions SET
            paper_count = COALESCE((SELECT COUNT(DISTINCT pa.paper_id) FROM paper_authors pa WHERE pa.institution_id = institutions.institution_id), 0),
            total_citations = COALESCE((
                SELECT SUM(p.citations) FROM papers p WHERE p.paper_id IN (
                    SELECT DISTINCT pa.paper_id FROM paper_authors pa WHERE pa.institution_id = institutions.institution_id
                )
            ), 0)
    """)
    cur.execute("""
        UPDATE resources SET
            linked_paper_count = COALESCE((SELECT COUNT(*) FROM paper_resources pr WHERE pr.resource_id = resources.resource_id), 0)
    """)
    conn.commit()

    print("Rebuilding FTS5 indexes...", flush=True)
    rebuild_fts(conn)

    meta_items = {
        "total_papers": str(cur.execute("SELECT COUNT(*) FROM papers").fetchone()[0]),
        "total_citation_edges": str(cur.execute("SELECT COUNT(*) FROM paper_citations").fetchone()[0]),
        "total_authors": str(cur.execute("SELECT COUNT(*) FROM authors WHERE paper_count > 0").fetchone()[0]),
        "total_venues": str(cur.execute("SELECT COUNT(*) FROM venues WHERE paper_count > 0").fetchone()[0]),
        "total_institutions": str(cur.execute("SELECT COUNT(*) FROM institutions WHERE paper_count > 0").fetchone()[0]),
        "total_resources": str(cur.execute("SELECT COUNT(*) FROM resources WHERE linked_paper_count > 0").fetchone()[0]),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    cur.executemany("INSERT OR REPLACE INTO meta (key, value) VALUES (?,?)", list(meta_items.items()))
    conn.commit()
    print(f"FINALIZED CORPUS: {meta_items}", flush=True)


async def run_ingest(
    config: RuntimeConfig,
    target_papers: int = 165000,
    max_pages_per_shard: int | None = None,
    skip_openalex: bool = False,
) -> None:
    config.data_dir.mkdir(parents=True, exist_ok=True)
    conn = connect_rw(config.db_path)
    init_schema(conn)
    dedup = DedupIndex(conn)

    state_path = config.data_dir / "ingest_state.json"
    state: dict[str, Any] = {}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            state = {}

    source_cache = SourceCache(config.data_dir / "sources_cache.json")
    refs_jsonl = config.data_dir / "raw_refs.jsonl"
    raw_refs_file = open(refs_jsonl, "a", encoding="utf-8")
    stats = {"seen": 0, "rejected": 0, "deduped": 0}

    async with httpx.AsyncClient(headers={"User-Agent": config.user_agent}) as client:
        if not skip_openalex:
            await run_openalex_phase(
                client, conn, dedup, source_cache, state, state_path, raw_refs_file, config.openalex_mailto, stats,
                max_pages_override=max_pages_per_shard,
            )
        await run_openaire_phase(
            client, conn, dedup, state, state_path, stats, target_papers=target_papers,
            max_pages_per_query=max_pages_per_shard,
        )
        await run_doaj_phase(
            client, conn, dedup, state, state_path, stats, target_papers=target_papers,
            max_pages_per_query=max_pages_per_shard,
        )

    raw_refs_file.close()
    finalize_graph_and_counts(conn, refs_jsonl)
    conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest 150k+ reputed blockchain research papers.")
    parser.add_argument("--target", type=int, default=165000)
    parser.add_argument("--max-pages-per-shard", type=int, default=None)
    parser.add_argument("--skip-openalex", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    asyncio.run(
        run_ingest(
            cfg,
            target_papers=args.target,
            max_pages_per_shard=args.max_pages_per_shard,
            skip_openalex=args.skip_openalex,
        )
    )


if __name__ == "__main__":
    main()
