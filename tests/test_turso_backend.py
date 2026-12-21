"""Tests for the remote Turso/libSQL backend adapter and vector queries."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from blockchain_research_mcp import tools
from blockchain_research_mcp.config import RuntimeConfig
from blockchain_research_mcp.db import SCHEMA_SQL, CorpusStore, _RemoteConnection


@pytest.fixture
def remote_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CorpusStore:
    db_file = tmp_path / "remote.db"
    conn = _RemoteConnection(str(db_file), None)
    conn.executescript(SCHEMA_SQL)

    papers = [
        (
            "bcp_W1", "W1", "10.1109/sp.2014.36", None, None,
            "Zerocash: Decentralized Anonymous Payments from Bitcoin",
            "We construct a decentralized anonymous payment scheme using zk-SNARKs and commitments.",
            2014, "2014-05-01", "conference-paper", 2597, "S4210233669",
            "IEEE Symposium on Security and Privacy (S&P)", "flagship", 9.5,
            json.dumps(["zkp", "privacy"]),
            json.dumps([{"name": "Zero-knowledge proof", "score": 0.99}]),
            "Zero-knowledge proof",
            json.dumps([{"id": "aut_A1", "name": "Eli Ben-Sasson", "institution_id": "ins_I1", "institution_name": "Technion"}]),
            "Eli Ben-Sasson",
            "https://doi.org/10.1109/sp.2014.36", None, 1, 1, "t10270",
        ),
        (
            "bcp_W2", "W2", "10.1145/3293611.3331591", "1803.05069", None,
            "HotStuff: BFT Consensus with Linearity and Responsiveness",
            "We present HotStuff, a leader-based Byzantine fault-tolerant state machine replication protocol.",
            2019, "2019-07-01", "conference-paper", 1640, "S7407086807",
            "ACM Symposium on Principles of Distributed Computing (PODC)", "flagship", 8.9,
            json.dumps(["consensus"]),
            json.dumps([{"name": "Byzantine fault tolerance", "score": 0.98}]),
            "Byzantine fault tolerance",
            json.dumps([{"id": "aut_A2", "name": "Maofan Yin", "institution_id": "ins_I2", "institution_name": "Cornell University"}]),
            "Maofan Yin",
            "https://arxiv.org/abs/1803.05069", "https://arxiv.org/pdf/1803.05069", 1, 0, "t10270",
        ),
    ]
    conn.executemany(
        """
        INSERT INTO papers (
            paper_id, openalex_id, doi, arxiv_id, iacr_id, title, abstract,
            year, published_date, work_type, citations, venue_key, venue_name,
            venue_tier, reputation_score, categories_json, concepts_json, concepts_text,
            authors_json, authors_text, primary_url, pdf_url, is_oa, has_code, source_pool
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        papers,
    )
    conn.execute("INSERT INTO authors VALUES (?,?,?,?,?,?,?)", ("aut_A1", "Eli Ben-Sasson", "", "ins_I1", "Technion", 1, 2597))
    conn.execute("INSERT INTO venues VALUES (?,?,?,?,?,?,?,?,?)", ("S4210233669", "IEEE Symposium on Security and Privacy (S&P)", "conference", "IEEE", "flagship", 264, 10.5, 1, 2597))
    conn.execute("INSERT INTO paper_authors VALUES (?,?,?,?)", ("bcp_W1", "aut_A1", 0, "ins_I1"))
    conn.execute("INSERT INTO directions VALUES (1, 'Zero-Knowledge Payments', '# ZKP', '[\"zk-SNARK\"]', 'zk-SNARK', '[\"zkp\"]', 1, 2597, '[]', '[]', '{\"2014\":1}', '[]')")
    conn.execute("INSERT INTO meta VALUES ('total_papers', '2')")
    conn.execute("INSERT INTO papers_fts(papers_fts) VALUES('rebuild')")
    conn.execute("CREATE TABLE paper_vectors (paper_id TEXT PRIMARY KEY, embedding F32_BLOB(4) NOT NULL)")
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype="<f4").tobytes()
    v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype="<f4").tobytes()
    conn.executemany("INSERT INTO paper_vectors VALUES (?, ?)", [("bcp_W1", v1), ("bcp_W2", v2)])
    conn.commit()
    conn.close()

    cfg = RuntimeConfig(
        data_dir=tmp_path,
        db_path=tmp_path / "unused.db",
        embeddings_path=tmp_path / "embeddings.f16.npy",
        paper_ids_path=tmp_path / "paper_ids.json",
        pdf_cache_dir=tmp_path / "pdf_cache",
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        http_timeout=10.0,
        user_agent="test/0.1",
        openalex_mailto="test@example.org",
        log_level="WARNING",
        turso_database_url=str(db_file),
    )
    store = CorpusStore(cfg)
    monkeypatch.setattr(CorpusStore, "embed_query", lambda self, query: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    yield store
    store.close()


def test_turso_remote_fts_and_semantic(remote_store: CorpusStore):
    bm25 = tools.search_blockchain(remote_store, query="zk-SNARK", search_type="paper", ranking_profile="bm25")
    assert bm25["total_results"] == 1
    assert bm25["results"][0]["id"] == "bcp_W1"

    sem = tools.search_blockchain(remote_store, query="anonymous payments", search_type="paper", ranking_profile="semantic")
    assert sem["results"][0]["id"] == "bcp_W1"
    assert sem["results"][0]["score"] > sem["results"][1]["score"]

    hybrid = tools.search_blockchain(remote_store, query="Zerocash anonymous", search_type="paper")
    assert hybrid["results"][0]["id"] == "bcp_W1"


def test_turso_remote_tools_and_row_adapter(remote_store: CorpusStore):
    paper = asyncio.run(tools.get_paper(remote_store, paper_id_or_identifier="bcp_W1", view="context"))
    assert paper["title"].startswith("Zerocash")
    assert paper["authors"][0]["name"] == "Eli Ben-Sasson"

    neighbors = asyncio.run(tools.get_paper(remote_store, paper_id_or_identifier="bcp_W1", view="neighbors"))
    assert neighbors["neighbors"][0]["id"] == "bcp_W2"
    assert neighbors["neighbors"][0]["relation"] == "semantic_neighbor"

    direction = tools.get_direction(remote_store, cluster_id=1)
    assert direction["title"] == "Zero-Knowledge Payments"

    overview = tools.get_corpus_overview(remote_store)
    assert overview["corpus_stats"]["total_papers"] == "2"

    assert remote_store.is_remote is True
    assert remote_store.has_vectors() is True
