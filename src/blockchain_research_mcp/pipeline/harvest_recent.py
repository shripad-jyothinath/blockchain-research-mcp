"""Harvest all Nov-Dec 2026 blockchain/crypto/consensus/DeFi papers via arXiv OAI-PMH and OpenAIRE."""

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
from ..normalize import clean_doi, extract_arxiv_id, extract_github_repos
from .ingest import DedupIndex, _flush_records, insert_openaire_batch
from .reputation import evaluate_paper

NS = {"oai": "http://www.openarchives.org/OAI/2.0/", "ax": "http://arxiv.org/OAI/arXiv/"}
ALLOWED_ARXIV_CATS = (
    "cs.cr", "cs.dc", "cs.gt", "cs.se", "cs.db", "cs.ni", "cs.ce", "cs.ai", "cs.lg", "cs.cy", "cs.ds", "q-fin"
)


def _stable_id(prefix: str, key: str) -> str:
    return f"{prefix}_{hashlib.sha1(key.encode('utf-8')).hexdigest()[:14]}"


async def harvest_arxiv_oai_recent(
    client: httpx.AsyncClient,
    conn: sqlite3.Connection,
    dedup: DedupIndex,
    from_date: str = "2026-11-01",
    sets: tuple[str, ...] = ("cs", "q-fin"),
) -> int:
    added_total = 0
    seen_total = 0

    for oai_set in sets:
        token: str | None = None
        page = 0
        while True:
            if token:
                url = f"https://export.arxiv.org/oai2?verb=ListRecords&resumptionToken={urllib.parse.quote(token)}"
            else:
                url = f"https://export.arxiv.org/oai2?verb=ListRecords&metadataPrefix=arXiv&set={oai_set}&from={from_date}"

            xml_text = None
            for attempt in range(5):
                try:
                    resp = await client.get(url, timeout=45.0)
                    if resp.status_code == 200:
                        xml_text = resp.text
                        break
                    if resp.status_code == 503:
                        wait_s = int(resp.headers.get("Retry-After", "10"))
                        print(f"[arXiv-OAI:{oai_set}] 503 Retry-After={wait_s}s", flush=True)
                        await asyncio.sleep(wait_s + 1)
                    else:
                        print(f"[arXiv-OAI:{oai_set}] HTTP {resp.status_code}", flush=True)
                        await asyncio.sleep(3 * (attempt + 1))
                except Exception as e:
                    print(f"[arXiv-OAI:{oai_set}] err: {e}", flush=True)
                    await asyncio.sleep(3 * (attempt + 1))

            if not xml_text:
                break

            root = ET.fromstring(xml_text)
            err = root.find(".//oai:error", NS)
            if err is not None:
                print(f"[arXiv-OAI:{oai_set}] OAI error: {err.attrib.get('code')} {err.text}", flush=True)
                break

            records = root.findall(".//oai:record", NS)
            page += 1
            paper_rows, author_upserts, pa_rows, res_rows, pr_rows = [], [], [], [], []

            for rec in records:
                seen_total += 1
                meta = rec.find(".//ax:arXiv", NS)
                if meta is None:
                    continue
                raw_id = (meta.findtext("ax:id", "", NS) or "").strip()
                ax_id = extract_arxiv_id(raw_id) or raw_id
                if not ax_id:
                    continue

                cats = (meta.findtext("ax:categories", "", NS) or "").lower()
                if not any(c in cats for c in ALLOWED_ARXIV_CATS):
                    continue

                created = (meta.findtext("ax:created", "", NS) or "").strip()
                # Infer true submission month for 2611.*/2612.* IDs if created is close
                pub_date = created[:10] if len(created) >= 10 else ""
                year = int(pub_date[:4]) if len(pub_date) >= 4 and pub_date[:4].isdigit() else None
                if ax_id.startswith("2611."):
                    year = 2026
                    if not pub_date.startswith("2026-11"):
                        pub_date = "2026-11-15"
                elif ax_id.startswith("2612."):
                    year = 2026
                    if not pub_date.startswith("2026-12"):
                        pub_date = "2026-12-07"

                title = re.sub(r"\s+", " ", (meta.findtext("ax:title", "", NS) or "")).strip()
                abstract = re.sub(r"\s+", " ", (meta.findtext("ax:abstract", "", NS) or "")).strip()
                doi = clean_doi(meta.findtext("ax:doi", "", NS)) or f"10.48550/arxiv.{ax_id}"

                authors_raw = []
                for au in meta.findall(".//ax:author", NS):
                    fn = (au.findtext("ax:forenames", "", NS) or "").strip()
                    kn = (au.findtext("ax:keyname", "", NS) or "").strip()
                    full = f"{fn} {kn}".strip()
                    if full:
                        authors_raw.append(full)

                decision = evaluate_paper(
                    title=title,
                    abstract=abstract,
                    work_type="preprint",
                    language="en",
                    is_retracted=False,
                    citations=0,
                    year=year,
                    authors_count=len(authors_raw),
                    source_id="S4306400194",
                    source_name="arXiv",
                    source_type="repository",
                    publisher="arXiv",
                    source_h_index=941,
                    source_2yr_citedness=5.9,
                    has_blockchain_topic=False,
                    doi=doi,
                    arxiv_id=ax_id,
                )
                if not decision.accepted:
                    continue

                if dedup.seen_or_add(doi, ax_id, title):
                    continue

                pid = _stable_id("bcp_ax", ax_id)
                authors_list = []
                for pos, aname in enumerate(authors_raw[:30]):
                    aid = _stable_id("aut_ax", aname.lower())
                    author_upserts.append((aid, aname, "", None, None))
                    pa_rows.append((pid, aid, pos, None))
                    authors_list.append({"id": aid, "name": aname, "institution_id": None, "institution_name": None})

                cat_tags = cats.split()
                concepts_list = [{"name": ct, "score": 0.6} for ct in cat_tags[:6]]
                gh_repos = extract_github_repos(abstract)
                for repo in gh_repos:
                    rid = f"res_gh_{repo.lower().replace('/', '__')}"
                    res_rows.append((rid, "codebase", "github", repo.lower(), repo, f"https://github.com/{repo}", f"Code repository referenced in '{title[:120]}'"))
                    pr_rows.append((pid, rid, "code_for_or_mentioned", f"Extracted from arXiv {ax_id}"))

                paper_rows.append(
                    (
                        pid, None, doi, ax_id, None, title, abstract, year, pub_date or None, "preprint",
                        0, "S4306400194", "arXiv", "flagship", decision.score,
                        json.dumps(decision.categories), json.dumps(concepts_list), " ; ".join(cat_tags[:6]),
                        json.dumps(authors_list), " , ".join(authors_raw[:30]),
                        f"https://arxiv.org/abs/{ax_id}", f"https://arxiv.org/pdf/{ax_id}", 1,
                        1 if gh_repos else 0, "arxiv_oai_novdec2026",
                    )
                )
                added_total += 1

            if paper_rows:
                _flush_records(conn, paper_rows, author_upserts, pa_rows, [], [], res_rows, pr_rows)

            tok_el = root.find(".//oai:resumptionToken", NS)
            token = (tok_el.text or "").strip() if tok_el is not None and tok_el.text else None
            print(f"[arXiv-OAI:{oai_set}] page={page} | seen={seen_total} | added={added_total} | next={bool(token)}", flush=True)
            if not token:
                break
            await asyncio.sleep(1.5)

    return added_total


async def harvest_openaire_nov_dec(
    client: httpx.AsyncClient,
    conn: sqlite3.Connection,
    dedup: DedupIndex,
) -> int:
    queries = [
        "blockchain",
        '"smart contract"',
        '"zero-knowledge"',
        "ethereum",
        '"decentralized finance"',
        '"byzantine fault"',
        "cryptocurrency",
        '"maximal extractable value"',
        "rollup",
    ]
    stats = {"seen": 0, "rejected": 0, "deduped": 0}
    before = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]

    for q in queries:
        for peer_only in (True, False):
            cursor = "*"
            pages = 0
            while cursor and pages < 40:
                peer_qs = "&isPeerReviewed=true" if peer_only else ""
                url = (
                    "https://api.openaire.eu/graph/v2/researchProducts?"
                    f"search={urllib.parse.quote(q)}&type=publication{peer_qs}"
                    f"&fromPublicationDate=2026-11-01&toPublicationDate=2026-12-31"
                    f"&pageSize=100&cursor={urllib.parse.quote(cursor)}"
                )
                try:
                    resp = await client.get(url, timeout=30.0)
                    if resp.status_code != 200:
                        break
                    data = resp.json()
                except Exception:
                    break
                results = data.get("results") or []
                if not results:
                    break
                insert_openaire_batch(conn, dedup, results, "openaire_novdec2026", stats)
                cursor = (data.get("header") or {}).get("nextCursor")
                pages += 1
                await asyncio.sleep(0.05)

    after = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    added = after - before
    print(f"[OpenAIRE Nov-Dec 2026] added={added}, stats={stats}", flush=True)
    return added


async def main_async() -> None:
    cfg = load_config()
    conn = connect_rw(cfg.db_path)
    dedup = DedupIndex(conn)

    async with httpx.AsyncClient(headers={"User-Agent": cfg.user_agent}, follow_redirects=True) as client:
        ax_added = await harvest_arxiv_oai_recent(client, conn, dedup, from_date="2026-11-01")
        oa_added = await harvest_openaire_nov_dec(client, conn, dedup)

    print(f"Total new Nov-Dec 2026 papers added: arXiv={ax_added}, OpenAIRE={oa_added}", flush=True)

    # Refresh counts & FTS5
    cur = conn.cursor()
    cur.execute("""
        UPDATE authors SET
            paper_count = COALESCE((SELECT COUNT(*) FROM paper_authors pa WHERE pa.author_id = authors.author_id), 0),
            total_citations = COALESCE((SELECT SUM(p.citations) FROM paper_authors pa JOIN papers p ON p.paper_id = pa.paper_id WHERE pa.author_id = authors.author_id), 0)
        WHERE author_id IN (SELECT author_id FROM paper_authors WHERE paper_id LIKE 'bcp_ax_%' OR paper_id IN (SELECT paper_id FROM papers WHERE source_pool IN ('arxiv_oai_novdec2026', 'openaire_novdec2026')))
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
    cats = ["zkp", "consensus", "smart-contracts", "defi", "mev", "layer2", "security", "privacy", "cryptography", "interoperability", "identity-governance", "p2p-networking"]
    counts = {c: int(cur.execute("SELECT COUNT(*) FROM papers WHERE categories_json LIKE ?", (f'%"{c}"%',)).fetchone()[0]) for c in cats}
    cur.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('category_counts_json', ?)", (json.dumps(counts),))
    cur.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('total_papers', ?)", (str(cur.execute("SELECT COUNT(*) FROM papers").fetchone()[0]),))
    cur.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('built_at', ?)", (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),))
    conn.commit()
    rebuild_fts(conn)
    conn.close()


if __name__ == "__main__":
    asyncio.run(main_async())
