"""MCPServer app creation, tool registration, and CLI entrypoint (stdio & streamable-http)."""

from __future__ import annotations

import argparse
import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from mcp.server.mcpserver import Context, MCPServer
from mcp.types import ToolAnnotations
from starlette.requests import Request
from starlette.responses import JSONResponse

from . import tools as impl
from .config import RuntimeConfig, load_config
from .db import CorpusStore

BLOCKCHAIN_CATEGORIES: dict[str, str] = {
    "zkp": "Zero-knowledge proofs, zk-SNARKs, zk-STARKs, zkVMs, folding schemes, lookup arguments.",
    "consensus": "Byzantine fault tolerance (BFT), Nakamoto consensus, PoS, DAG protocols, finality, ordering.",
    "smart-contracts": "Solidity, EVM, Move, Vyper, fuzzing, symbolic execution, formal verification, gas.",
    "defi": "Decentralized finance, AMMs, lending/borrowing, stablecoins, perpetuals, RWAs, agentic payments.",
    "mev": "Maximal extractable value, PBS, Flashbots, arbitrage, sandwich attacks, order-flow auctions.",
    "layer2": "Rollups (optimistic & ZK), Validiums, data availability sampling, sequencers, BitVM.",
    "security": "Protocol exploits, rug pulls, access control, bridge hacks, incident response, auditing.",
    "privacy": "Anonymous payments, RingCT, mixers, confidential ERC-20s, FHE/MPC privacy layers.",
    "cryptography": "Post-quantum signatures (ML-DSA/Falcon/SLH-DSA), threshold signatures, pairings, commitments.",
    "interoperability": "Cross-chain bridges, atomic swaps, light clients, IBC, messaging routers (LayerZero/CCIP/Wormhole).",
    "identity-governance": "DIDs, verifiable credentials, ERC-8004, DAOs, liquid democracy, Sybil resistance.",
    "p2p-networking": "GossipSub, libp2p, eclipse attacks, mempool propagation, block relay networks.",
}

INSTRUCTIONS = """\
Blockchain Research MCP is a read-only scholarly knowledge graph for blockchain, \
cryptography, consensus, smart contract security, DeFi, MEV, and Layer-2 research.
Workflow: call search_blockchain first, then pass returned IDs (or DOIs / arXiv IDs / \
IACR ePrint IDs) to detail tools.
- Known paper (bcp_..., DOI, arXiv ID, IACR ID): call get_paper directly (view='context' \
for metadata/abstract, view='fulltext' to read arXiv HTML or OA/IACR PDF text).
- Literature discovery: search_blockchain(search_type='paper') with optional category \
('zkp', 'consensus', 'smart-contracts', 'defi', 'mev', 'layer2', 'security', 'privacy', \
'cryptography', 'interoperability', 'identity-governance', 'p2p-networking').
- Prior work & follow-ups: get_paper_citations traces in-corpus references and citing papers.
- Research directions: search_blockchain(search_type='cluster'), then get_direction / \
get_direction_papers.
- Code repositories: search_blockchain(search_type='resource'), then get_resource.
- Authors, venues, institutions: get_author_context, get_venue_context, get_institution_context.
- Field overview & MCP resources: read blockchain://overview, blockchain://categories, \
blockchain://paper/{identifier}, or blockchain://direction/{cluster_id}.
- Guided workflows (MCP prompts): prior_work_check, code_to_paper_trace, security_audit_brief, \
hackathon_radar, researcher_dossier.
All tools, resources, and prompts are read-only."""

READONLY_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)


def create_mcp(
    config: RuntimeConfig | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> MCPServer:
    cfg = config or load_config()
    logging.basicConfig(level=getattr(logging, cfg.log_level, logging.WARNING))

    active_store: CorpusStore | None = None
    fallback_store: CorpusStore | None = None

    @asynccontextmanager
    async def lifespan(_server: MCPServer) -> AsyncIterator[dict[str, Any]]:
        nonlocal active_store
        active_store = CorpusStore(cfg)
        try:
            yield {"store": active_store}
        finally:
            active_store.close()
            active_store = None

    mcp = MCPServer(
        name="blockchain-research",
        instructions=INSTRUCTIONS,
        lifespan=lifespan,
        log_level=cfg.log_level if cfg.log_level in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"} else "WARNING",
    )

    def _store(ctx: Context[Any, Any] | None = None) -> CorpusStore:
        nonlocal fallback_store
        if ctx is not None:
            try:
                lc = ctx.request_context.lifespan_context
                if isinstance(lc, dict) and "store" in lc:
                    return lc["store"]
            except Exception:
                pass
        if active_store is not None:
            return active_store
        if fallback_store is None:
            fallback_store = CorpusStore(cfg)
        return fallback_store

    @mcp.tool(annotations=READONLY_ANNOTATIONS)
    def search_blockchain(
        ctx: Context[Any, Any],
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
        """Search the curated 150k+ blockchain research corpus for papers, directions, authors, venues, institutions, and code resources.

        search_type: 'all' (default), 'paper', 'cluster' (research direction), 'author', 'venue', 'institution', 'resource'.
        ranking_profile: 'default' (hybrid lexical BM25 + semantic + reputation), 'semantic', 'bm25', 'bm25_title_abstract'.
        sort: 'relevance' (default), 'citations', 'year_desc', 'year_asc', or 'linked' (for resources).
        category: optional blockchain domain filter ('zkp', 'consensus', 'smart-contracts', 'defi', 'mev', 'layer2', 'security', 'privacy', 'cryptography', 'interoperability', 'identity-governance', 'p2p-networking').
        A query that is a bcp_... ID, DOI, arXiv ID, or IACR ePrint ID returns that exact paper.
        """
        return impl.search_blockchain(
            _store(ctx),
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

    @mcp.tool(annotations=READONLY_ANNOTATIONS)
    async def get_paper(
        ctx: Context[Any, Any],
        paper_id_or_identifier: str,
        view: str = "context",
        include_resources: bool = True,
        max_chars: int = 40000,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Fetch one paper by bcp_... ID, OpenAlex ID, DOI, arXiv ID, or IACR ePrint ID.

        view: 'context' (default, summary + metadata + citations + resources), 'full', 'preview', 'concepts', 'neighbors', or 'fulltext' (paged arXiv HTML or OA/IACR PDF extraction).
        """
        return await impl.get_paper(
            _store(ctx),
            paper_id_or_identifier=paper_id_or_identifier,
            view=view,
            include_resources=include_resources,
            max_chars=max_chars,
            offset=offset,
        )

    @mcp.tool(annotations=READONLY_ANNOTATIONS)
    def get_paper_citations(
        ctx: Context[Any, Any],
        paper_id_or_identifier: str,
        direction: str = "both",
        limit: int = 25,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Trace a paper's in-corpus citation graph: prior references and follow-up citing papers."""
        return impl.get_paper_citations(
            _store(ctx),
            paper_id_or_identifier=paper_id_or_identifier,
            direction=direction,
            limit=limit,
            offset=offset,
        )

    @mcp.tool(annotations=READONLY_ANNOTATIONS)
    def get_direction(
        ctx: Context[Any, Any],
        cluster_id: int | str,
        view: str = "context",
    ) -> dict[str, Any]:
        """Describe one blockchain research direction (cluster): summary, leading authors, top venues, key papers, and adjacent directions."""
        return impl.get_direction(_store(ctx), cluster_id=cluster_id, view=view)

    @mcp.tool(annotations=READONLY_ANNOTATIONS)
    def get_direction_papers(
        ctx: Context[Any, Any],
        cluster_id: int | str,
        page: int = 1,
        limit: int = 50,
        sort: str = "citations",
        view: str = "compact",
    ) -> dict[str, Any]:
        """Paginate papers belonging to a research direction cluster (sort: 'citations', 'year_desc', 'centrality')."""
        return impl.get_direction_papers(
            _store(ctx), cluster_id=cluster_id, page=page, limit=limit, sort=sort, view=view
        )

    @mcp.tool(annotations=READONLY_ANNOTATIONS)
    def get_resource(ctx: Context[Any, Any], resource_id_or_key: str) -> dict[str, Any]:
        """Fetch a code repository resource and all papers linked to it."""
        return impl.get_resource(_store(ctx), resource_id_or_key=resource_id_or_key)

    @mcp.tool(annotations=READONLY_ANNOTATIONS)
    def get_author_context(
        ctx: Context[Any, Any],
        author_id: str,
        view: str = "context",
        include_neighbors: bool = False,
    ) -> dict[str, Any]:
        """Profile a blockchain/cryptography researcher: papers, active directions, institution, and optional co-authors."""
        return impl.get_author_context(
            _store(ctx), author_id=author_id, view=view, include_neighbors=include_neighbors
        )

    @mcp.tool(annotations=READONLY_ANNOTATIONS)
    def get_author_papers(
        ctx: Context[Any, Any],
        author_id: str,
        limit: int = 50,
        offset: int = 0,
        sort: str = "citations",
    ) -> dict[str, Any]:
        """Paginate papers authored by a researcher."""
        return impl.get_author_papers(_store(ctx), author_id=author_id, limit=limit, offset=offset, sort=sort)

    @mcp.tool(annotations=READONLY_ANNOTATIONS)
    def get_author_directions(
        ctx: Context[Any, Any], author_id: str, limit: int = 25, offset: int = 0
    ) -> dict[str, Any]:
        """List research directions shaped by an author."""
        return impl.get_author_directions(_store(ctx), author_id=author_id, limit=limit, offset=offset)

    @mcp.tool(annotations=READONLY_ANNOTATIONS)
    def get_author_neighbors(
        ctx: Context[Any, Any], author_id: str, limit: int = 10, offset: int = 0
    ) -> dict[str, Any]:
        """Find frequent co-authors and collaborating researchers for an author."""
        return impl.get_author_neighbors(_store(ctx), author_id=author_id, limit=limit, offset=offset)

    @mcp.tool(annotations=READONLY_ANNOTATIONS)
    def get_venue_context(
        ctx: Context[Any, Any],
        venue_key_or_name: str,
        year: int | None = None,
        view: str = "context",
    ) -> dict[str, Any]:
        """Describe a conference or journal: reputation tier, top authors, top directions, and top papers (optionally filtered by year)."""
        return impl.get_venue_context(
            _store(ctx), venue_key_or_name=venue_key_or_name, year=year, view=view
        )

    @mcp.tool(annotations=READONLY_ANNOTATIONS)
    def get_institution_context(
        ctx: Context[Any, Any], institution_id: str, view: str = "context"
    ) -> dict[str, Any]:
        """Describe the blockchain research output of a university, lab, or organization."""
        return impl.get_institution_context(_store(ctx), institution_id=institution_id, view=view)

    @mcp.tool(annotations=READONLY_ANNOTATIONS)
    def get_institution_authors(
        ctx: Context[Any, Any], institution_id: str, limit: int = 50, offset: int = 0
    ) -> dict[str, Any]:
        """Paginate authors affiliated with an institution."""
        return impl.get_institution_authors(_store(ctx), institution_id=institution_id, limit=limit, offset=offset)

    @mcp.tool(annotations=READONLY_ANNOTATIONS)
    def get_corpus_overview(ctx: Context[Any, Any], category: str | None = None) -> dict[str, Any]:
        """Inspect corpus statistics, reputation tier counts, blockchain category breakdown, top directions, and flagship venues."""
        return impl.get_corpus_overview(_store(ctx), category=category)

    # ---- MCP Resources ----

    @mcp.resource(
        "blockchain://overview",
        name="corpus_overview",
        title="Blockchain Research Corpus Overview",
        description="Live summary of corpus size, reputation tiers, domain categories, top directions, and flagship venues.",
        mime_type="application/json",
    )
    def resource_overview() -> str:
        return json.dumps(impl.get_corpus_overview(_store()), indent=2)

    @mcp.resource(
        "blockchain://categories",
        name="domain_categories",
        title="Blockchain Domain Categories",
        description="The 12 curated blockchain, cryptography, and Web3 domain category filters.",
        mime_type="application/json",
    )
    def resource_categories() -> str:
        return json.dumps(BLOCKCHAIN_CATEGORIES, indent=2)

    @mcp.resource(
        "blockchain://paper/{identifier}",
        name="paper_context",
        title="Paper Context by Identifier",
        description="Fetch structured context, metadata, citations, and code links for a bcp_..., DOI, arXiv, or IACR ID.",
        mime_type="application/json",
    )
    async def resource_paper(identifier: str, ctx: Context[Any, Any]) -> str:
        data = await impl.get_paper(_store(ctx), paper_id_or_identifier=identifier, view="context")
        return json.dumps(data, indent=2)

    @mcp.resource(
        "blockchain://direction/{cluster_id}",
        name="direction_briefing",
        title="Research Direction Briefing",
        description="Summary, leading authors, top venues, and key papers for a clustered research direction.",
        mime_type="application/json",
    )
    def resource_direction(cluster_id: str, ctx: Context[Any, Any]) -> str:
        return json.dumps(impl.get_direction(_store(ctx), cluster_id=cluster_id, view="context"), indent=2)

    # ---- MCP Prompts ----

    @mcp.prompt(
        name="prior_work_check",
        title="Check Blockchain Prior Work",
        description="Run a thorough literature and citation check before designing a protocol, EIP, or ZKP.",
    )
    def prompt_prior_work_check(topic: str, category: str = "") -> str:
        cat_clause = f' with `category="{category}"`' if category.strip() else ""
        return (
            f"Research prior academic and cryptographic work for: {topic}\n\n"
            f"Steps:\n"
            f"1. Call `search_blockchain(query={topic!r}, search_type='paper'{cat_clause}, limit=12)`.\n"
            f"2. Call `search_blockchain(query={topic!r}, search_type='cluster', limit=5)` and inspect key clusters via `get_direction`.\n"
            f"3. For the top 3-5 papers, call `get_paper(view='context')` and `get_paper_citations(direction='both')` to trace foundational predecessors and follow-up attacks/optimizations.\n"
            f"4. Fetch `view='fulltext'` when exact security assumptions, gas benchmarks, or formulas matter.\n"
            f"5. Cite every referenced paper by `paper_id`, DOI/arXiv/IACR ID, venue, and year. Never claim novelty from missing results alone."
        )

    @mcp.prompt(
        name="code_to_paper_trace",
        title="Trace Codebase to Papers",
        description="Map a blockchain repository, client, or protocol name to its introducing and auditing papers.",
    )
    def prompt_code_to_paper_trace(repo_or_protocol: str) -> str:
        return (
            f"Trace the implementation `{repo_or_protocol}` to its academic specifications and security literature:\n\n"
            f"1. Call `search_blockchain(query={repo_or_protocol!r}, search_type='resource', sort='linked')`.\n"
            f"2. Call `get_resource` on matching repositories to retrieve linked publications.\n"
            f"3. Complement with `search_blockchain(query={repo_or_protocol!r}, search_type='paper', has_code=True)`.\n"
            f"4. Read `get_paper(view='context')` and `get_paper_citations(direction='cited_by')` to find follow-up benchmarks or vulnerabilities.\n"
            f"5. Distinguish verified official repositories from third-party citations."
        )

    @mcp.prompt(
        name="security_audit_brief",
        title="Blockchain Security & Audit Brief",
        description="Gather attack patterns, formal verification tools, and exploit benchmarks for a smart contract or protocol.",
    )
    def prompt_security_audit_brief(protocol_or_attack: str) -> str:
        return (
            f"Compile an actionable security research brief for `{protocol_or_attack}`:\n\n"
            f"1. Search recent attacks and mitigations: `search_blockchain(query={protocol_or_attack!r}, category='security', sort='year_desc', limit=15)` and `category='smart-contracts'` / `'defi'` / `'mev'` as applicable.\n"
            f"2. Check foundational exploit benchmarks via `search_blockchain(..., sort='citations', min_citations=10)`.\n"
            f"3. Read `get_paper(view='fulltext')` for empirical loss numbers, detection gaps, and verified countermeasures.\n"
            f"4. Output concrete threat classes, measurable historical failure rates, and open-source verification tools."
        )

    @mcp.prompt(
        name="hackathon_radar",
        title="Industry & Hackathon Paper Radar",
        description="Surface recent high-leverage blockchain papers with simple pitches and massive industry applicability.",
    )
    def prompt_hackathon_radar(track_or_theme: str, date_from: str = "2026-01-01") -> str:
        return (
            f"Find the highest-leverage hackathon and product ideas for `{track_or_theme}` since `{date_from}`:\n\n"
            f"1. Call `search_blockchain(query={track_or_theme!r}, search_type='paper', date_from={date_from!r}, sort='year_desc', limit=20)`.\n"
            f"2. Also inspect relevant research clusters via `search_blockchain(query={track_or_theme!r}, search_type='cluster')`.\n"
            f"3. Read top papers via `get_paper(view='context')` and summarize only verified empirical metrics, open gaps, and realistic 24-48h MVP designs."
        )

    @mcp.prompt(
        name="researcher_dossier",
        title="Researcher or Institution Dossier",
        description="Profile a cryptographer, blockchain researcher, or lab across publications, co-authors, and directions.",
    )
    def prompt_researcher_dossier(researcher_or_institution: str) -> str:
        return (
            f"Build a verified publication dossier for `{researcher_or_institution}`:\n\n"
            f"1. Search `search_blockchain(query={researcher_or_institution!r}, search_type='author')` and `'institution'`.\n"
            f"2. Call `get_author_context(include_neighbors=True)`, `get_author_papers`, and `get_author_directions` (or `get_institution_context` / `get_institution_authors`).\n"
            f"3. Summarize primary research directions, top-cited papers, flagship venues, and active collaborators."
        )

    @mcp.custom_route("/health", methods=["GET"])
    async def health_check(_request: Request) -> JSONResponse:
        remote = bool(cfg.turso_database_url)
        return JSONResponse(
            {
                "status": "ok",
                "server": "blockchain-research",
                "backend": "turso" if remote else "sqlite",
                "db_present": remote or cfg.db_path.exists(),
                "vectors_enabled": (not cfg.disable_vectors) and (remote or cfg.embeddings_path.exists()),
            }
        )

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Blockchain Research MCP server.")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "sse"],
        default=os.environ.get("BLOCKCHAIN_MCP_TRANSPORT", "stdio"),
    )
    parser.add_argument("--host", default=os.environ.get("BLOCKCHAIN_MCP_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument(
        "--auto-download",
        action="store_true",
        default=os.environ.get("BLOCKCHAIN_MCP_AUTO_DOWNLOAD", "").strip().lower() in {"1", "true", "yes"},
        help="Automatically download the prebuilt GitHub Release corpus if missing.",
    )
    args = parser.parse_args()

    cfg = load_config()
    if args.auto_download and not cfg.turso_database_url and not cfg.db_path.exists():
        from .setup_cli import download_release_data

        download_release_data(data_dir=cfg.data_dir)
        cfg = load_config()

    server = create_mcp(cfg, host=args.host, port=args.port)
    if args.transport == "stdio":
        server.run(transport="stdio")
    elif args.transport == "streamable-http":
        server.run(
            transport="streamable-http",
            host=args.host,
            port=args.port,
            stateless_http=True,
            json_response=True,
        )
    else:
        server.run(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
