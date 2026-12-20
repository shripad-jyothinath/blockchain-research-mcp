"""Integration tests for search, tools, citation graph, clustering, and MCPServer."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from blockchain_research_mcp import tools
from blockchain_research_mcp.config import RuntimeConfig
from blockchain_research_mcp.db import CorpusStore, connect_rw, init_schema, rebuild_fts
from blockchain_research_mcp.errors import NotFoundError, ValidationError
from blockchain_research_mcp.server import create_mcp


@pytest.fixture
def sample_store(tmp_path: Path) -> CorpusStore:
    cfg = RuntimeConfig(
        data_dir=tmp_path,
        db_path=tmp_path / "test.db",
        embeddings_path=tmp_path / "embeddings.f16.npy",
        paper_ids_path=tmp_path / "paper_ids.json",
        pdf_cache_dir=tmp_path / "pdf_cache",
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        http_timeout=10.0,
        user_agent="test/0.1",
        openalex_mailto="test@example.org",
        log_level="WARNING",
    )
    conn = connect_rw(cfg.db_path)
    init_schema(conn)

    papers = [
        (
            "bcp_W1", "W1", "10.1109/sp.2014.36", None, None,
            "Zerocash: Decentralized Anonymous Payments from Bitcoin",
            "We construct a decentralized anonymous payment scheme using zk-SNARKs and cryptographic commitments. Code at https://github.com/Electric-Coin-Company/libsnark",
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
            "We present HotStuff, a leader-based Byzantine fault-tolerant state machine replication protocol with optimistic responsiveness and linear view-change.",
            2019, "2019-07-01", "conference-paper", 1640, "S7407086807",
            "ACM Symposium on Principles of Distributed Computing (PODC)", "flagship", 8.9,
            json.dumps(["consensus"]),
            json.dumps([{"name": "Byzantine fault tolerance", "score": 0.98}]),
            "Byzantine fault tolerance",
            json.dumps([{"id": "aut_A2", "name": "Maofan Yin", "institution_id": "ins_I2", "institution_name": "Cornell University"}]),
            "Maofan Yin",
            "https://arxiv.org/abs/1803.05069", "https://arxiv.org/pdf/1803.05069", 1, 0, "t10270",
        ),
        (
            "bcp_W3", "W3", "10.1145/3558535.3559780", "2101.08778", "2021/100",
            "SoK: Decentralized Finance (DeFi)",
            "Systematization of knowledge for decentralized finance protocols, automated market makers, flash loans, and MEV arbitrage.",
            2022, "2022-09-01", "conference-paper", 774, "S7407105243",
            "ACM Conference on Advances in Financial Technologies (AFT)", "flagship", 8.2,
            json.dumps(["defi", "mev"]),
            json.dumps([{"name": "Decentralized finance", "score": 0.97}]),
            "Decentralized finance",
            json.dumps([{"id": "aut_A3", "name": "Sam Werner", "institution_id": "ins_I3", "institution_name": "Imperial College London"}]),
            "Sam Werner",
            "https://arxiv.org/abs/2101.08778", "https://arxiv.org/pdf/2101.08778", 1, 0, "t10270",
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
    conn.execute("UPDATE papers SET cluster_id = 1, cluster_dist = 0.95 WHERE paper_id = 'bcp_W1'")
    conn.execute("UPDATE papers SET cluster_id = 2, cluster_dist = 0.94 WHERE paper_id IN ('bcp_W2', 'bcp_W3')")

    conn.executemany(
        "INSERT INTO authors VALUES (?,?,?,?,?,?,?)",
        [
            ("aut_A1", "Eli Ben-Sasson", "", "ins_I1", "Technion", 1, 2597),
            ("aut_A2", "Maofan Yin", "", "ins_I2", "Cornell University", 1, 1640),
            ("aut_A3", "Sam Werner", "", "ins_I3", "Imperial College London", 1, 774),
        ],
    )
    conn.executemany(
        "INSERT INTO paper_authors VALUES (?,?,?,?)",
        [("bcp_W1", "aut_A1", 0, "ins_I1"), ("bcp_W2", "aut_A2", 0, "ins_I2"), ("bcp_W3", "aut_A3", 0, "ins_I3")],
    )
    conn.executemany(
        "INSERT INTO institutions VALUES (?,?,?,?,?,?)",
        [
            ("ins_I1", "Technion", "IL", "education", 1, 2597),
            ("ins_I2", "Cornell University", "US", "education", 1, 1640),
            ("ins_I3", "Imperial College London", "GB", "education", 1, 774),
        ],
    )
    conn.executemany(
        "INSERT INTO venues VALUES (?,?,?,?,?,?,?,?,?)",
        [
            ("S4210233669", "IEEE Symposium on Security and Privacy (S&P)", "conference", "IEEE", "flagship", 264, 10.5, 1, 2597),
            ("S7407086807", "ACM Symposium on Principles of Distributed Computing (PODC)", "conference", "ACM", "flagship", 129, 4.0, 1, 1640),
            ("S7407105243", "ACM Conference on Advances in Financial Technologies (AFT)", "conference", "ACM", "flagship", 39, 5.2, 1, 774),
        ],
    )
    conn.execute("INSERT INTO paper_citations VALUES ('bcp_W3', 'bcp_W1')")
    conn.execute(
        """
        INSERT INTO directions VALUES (1, 'Zero-Knowledge Anonymous Payments', '# ZKP', '["zk-SNARK"]', 'zk-SNARK', '["zkp","privacy"]', 1, 2597, '[{"id":"aut_A1","name":"Eli Ben-Sasson","papers":1,"citations":2597}]', '[]', '{"2014":1}', '[]')
        """
    )
    conn.execute(
        """
        INSERT INTO directions VALUES (2, 'Consensus and DeFi Protocols', '# BFT', '["BFT","DeFi"]', 'BFT DeFi', '["consensus","defi"]', 2, 2414, '[{"id":"aut_A2","name":"Maofan Yin","papers":1,"citations":1640}]', '[]', '{"2019":1,"2022":1}', '[]')
        """
    )
    conn.execute(
        "INSERT INTO resources VALUES ('res_gh_ecc__libsnark', 'codebase', 'github', 'electric-coin-company/libsnark', 'Electric-Coin-Company/libsnark', 'https://github.com/Electric-Coin-Company/libsnark', 'zk-SNARK library', 1)"
    )
    conn.execute(
        "INSERT INTO paper_resources VALUES ('bcp_W1', 'res_gh_ecc__libsnark', 'code_for_or_mentioned', 'Abstract link')"
    )
    conn.execute("INSERT INTO meta VALUES ('total_papers', '3')")
    conn.commit()
    rebuild_fts(conn)
    conn.close()

    # Save deterministic fake unit-norm embeddings so semantic & neighbor paths are exercised
    rng = np.random.default_rng(7)
    vecs = rng.normal(size=(3, 384)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    np.save(str(cfg.embeddings_path), vecs.astype(np.float16))
    cfg.paper_ids_path.write_text(json.dumps(["bcp_W1", "bcp_W2", "bcp_W3"]), encoding="utf-8")

    store = CorpusStore(cfg)
    yield store
    store.close()


def test_search_bm25_and_exact_id(sample_store: CorpusStore):
    res = tools.search_blockchain(sample_store, query="zk-SNARK", search_type="paper", ranking_profile="bm25")
    assert res["total_results"] == 1
    assert res["results"][0]["id"] == "bcp_W1"

    exact_doi = tools.search_blockchain(sample_store, query="10.1145/3293611.3331591", search_type="paper")
    assert exact_doi["ranking_profile"] == "exact_identifier"
    assert exact_doi["results"][0]["id"] == "bcp_W2"

    exact_arxiv = tools.search_blockchain(sample_store, query="https://arxiv.org/abs/2101.08778", search_type="paper")
    assert exact_arxiv["results"][0]["id"] == "bcp_W3"


def test_get_paper_and_citations(sample_store: CorpusStore):
    p = asyncio.run(tools.get_paper(sample_store, paper_id_or_identifier="bcp_W1", view="context"))
    assert p["title"].startswith("Zerocash")
    assert len(p["resources"]) == 1
    assert len(p["in_corpus_cited_by"]) == 1

    cits = tools.get_paper_citations(sample_store, paper_id_or_identifier="bcp_W3", direction="both")
    assert cits["references_total"] == 1
    assert cits["references"][0]["id"] == "bcp_W1"


def test_directions_authors_venues_institutions_resources(sample_store: CorpusStore):
    d = tools.get_direction(sample_store, cluster_id=1)
    assert d["n_papers"] == 1
    dp = tools.get_direction_papers(sample_store, cluster_id=2)
    assert len(dp["papers"]) == 2

    au = tools.get_author_context(sample_store, author_id="aut_A1")
    assert au["name"] == "Eli Ben-Sasson"
    ven = tools.get_venue_context(sample_store, venue_key_or_name="PODC")
    assert ven["tier"] == "flagship"
    inst = tools.get_institution_context(sample_store, institution_id="ins_I2")
    assert inst["name"] == "Cornell University"
    res = tools.get_resource(sample_store, resource_id_or_key="electric-coin-company/libsnark")
    assert res["linked_paper_count"] == 1
    ov = tools.get_corpus_overview(sample_store)
    assert ov["corpus_stats"]["total_papers"] == "3"


def test_validation_and_not_found(sample_store: CorpusStore):
    with pytest.raises(ValidationError):
        tools.search_blockchain(sample_store, query="zk", search_type="invalid")
    with pytest.raises(NotFoundError):
        asyncio.run(tools.get_paper(sample_store, paper_id_or_identifier="bcp_DOES_NOT_EXIST"))


def test_mcp_server_registers_all_tools(sample_store: CorpusStore):
    srv = create_mcp(sample_store.config)
    tool_names = {t.name for t in asyncio.run(srv.list_tools())}
    assert {
        "search_blockchain",
        "get_paper",
        "get_paper_citations",
        "get_direction",
        "get_direction_papers",
        "get_resource",
        "get_author_context",
        "get_author_papers",
        "get_author_directions",
        "get_author_neighbors",
        "get_venue_context",
        "get_institution_context",
        "get_institution_authors",
        "get_corpus_overview",
    }.issubset(tool_names)


def test_mcp_stdio_roundtrip(sample_store: CorpusStore):
    import os
    import sys
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    env = dict(os.environ)
    env["BLOCKCHAIN_MCP_DATA_DIR"] = str(sample_store.config.data_dir)
    env["BLOCKCHAIN_MCP_DB_PATH"] = str(sample_store.config.db_path)
    env["BLOCKCHAIN_MCP_EMBEDDINGS_PATH"] = str(sample_store.config.embeddings_path)
    env["BLOCKCHAIN_MCP_PAPER_IDS_PATH"] = str(sample_store.config.paper_ids_path)

    async def _run():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "blockchain_research_mcp.server"],
            env=env,
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools_resp = await session.list_tools()
                assert len(tools_resp.tools) == 14
                res = await session.call_tool(
                    "search_blockchain",
                    {"query": "HotStuff", "search_type": "paper", "ranking_profile": "bm25"},
                )
                assert not res.is_error
                payload = json.loads(res.content[0].text)
                assert payload["results"][0]["id"] == "bcp_W2"

                prompts_resp = await session.list_prompts()
                prompt_names = {p.name for p in prompts_resp.prompts}
                assert {
                    "prior_work_check",
                    "code_to_paper_trace",
                    "security_audit_brief",
                    "hackathon_radar",
                    "researcher_dossier",
                }.issubset(prompt_names)
                prompt_res = await session.get_prompt("prior_work_check", {"topic": "mev", "category": "mev"})
                assert "mev" in prompt_res.messages[0].content.text

                resources_resp = await session.list_resources()
                assert {str(r.uri) for r in resources_resp.resources} >= {
                    "blockchain://overview",
                    "blockchain://categories",
                }
                templates_resp = await session.list_resource_templates()
                assert {t.uri_template for t in templates_resp.resource_templates} >= {
                    "blockchain://paper/{identifier}",
                    "blockchain://direction/{cluster_id}",
                }
                ov_res = await session.read_resource("blockchain://overview")
                ov_data = json.loads(ov_res.contents[0].text)
                assert ov_data["corpus_stats"]["total_papers"] == "3"

                cats_res = await session.read_resource("blockchain://categories")
                cats_data = json.loads(cats_res.contents[0].text)
                assert "defi" in cats_data and "zkp" in cats_data

                paper_res = await session.read_resource("blockchain://paper/bcp_W1")
                paper_data = json.loads(paper_res.contents[0].text)
                assert paper_data["title"].startswith("Zerocash")

    asyncio.run(_run())


def test_setup_cli_harness_installers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from blockchain_research_mcp import setup_cli

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.chdir(proj)

    for h in setup_cli.HARNESS_CHOICES:
        res = setup_cli.install_harness(
            h,
            cmd="uvx",
            args=["blockchain-research-mcp"],
            env={"BLOCKCHAIN_MCP_DATA_DIR": str(tmp_path / "data")},
            project_dir=None,
            with_skills=True,
        )
        assert Path(res["config_path"]).exists()

    assert (proj / ".vscode" / "mcp.json").exists()

    oc = json.loads((tmp_path / ".config" / "opencode" / "opencode.json").read_text(encoding="utf-8"))
    assert oc["mcp"]["servers"]["blockchain-research"]["type"] == "local"
    assert oc["mcp"]["servers"]["blockchain-research"]["command"] == ["uvx", "blockchain-research-mcp"]

    cc = json.loads((tmp_path / ".claude.json").read_text(encoding="utf-8"))
    assert cc["mcpServers"]["blockchain-research"]["type"] == "stdio"

    ag = json.loads((tmp_path / ".gemini" / "config" / "mcp_config.json").read_text(encoding="utf-8"))
    assert ag["mcpServers"]["blockchain-research"]["command"] == "uvx"

    codex_toml = (tmp_path / ".codex" / "config.toml").read_text(encoding="utf-8")
    assert "[mcp_servers.blockchain-research]" in codex_toml

    # Re-running codex install replaces existing block rather than duplicating it
    setup_cli.install_harness("codex", cmd="blockchain-research-mcp", args=[], env={}, project_dir=None, with_skills=False)
    codex_toml_2 = (tmp_path / ".codex" / "config.toml").read_text(encoding="utf-8")
    assert codex_toml_2.count("[mcp_servers.blockchain-research]") == 1


def test_disable_vectors_mode_and_health_route(sample_store: CorpusStore, monkeypatch: pytest.MonkeyPatch):
    from starlette.testclient import TestClient
    from blockchain_research_mcp.config import load_config
    from blockchain_research_mcp.server import create_mcp

    monkeypatch.setenv("BLOCKCHAIN_MCP_DATA_DIR", str(sample_store.config.data_dir))
    monkeypatch.setenv("BLOCKCHAIN_MCP_DB_PATH", str(sample_store.config.db_path))
    monkeypatch.setenv("BLOCKCHAIN_MCP_EMBEDDINGS_PATH", str(sample_store.config.embeddings_path))
    monkeypatch.setenv("BLOCKCHAIN_MCP_PAPER_IDS_PATH", str(sample_store.config.paper_ids_path))
    monkeypatch.setenv("BLOCKCHAIN_MCP_DISABLE_VECTORS", "1")

    cfg = load_config()
    assert cfg.disable_vectors is True
    low_mem_store = CorpusStore(cfg)
    assert low_mem_store.has_vectors() is False
    res = tools.search_blockchain(low_mem_store, query="HotStuff", search_type="paper", limit=3)
    assert res["total_results"] >= 1
    low_mem_store.close()

    srv = create_mcp(cfg, host="0.0.0.0", port=8000)
    with TestClient(srv.streamable_http_app(), headers={"Host": "example.koyeb.app"}) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["vectors_enabled"] is False

