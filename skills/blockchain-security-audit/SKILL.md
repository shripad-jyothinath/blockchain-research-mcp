---
name: blockchain-security-audit
description: Research smart-contract, DeFi, bridge, zkVM, and agentic-wallet vulnerability classes and verified countermeasures using the Blockchain Research MCP before auditing code or writing mitigations.
---

# Blockchain Security Research & Audit Brief

1. Identify the protocol surface (e.g., ERC-20/EIP-7702 authorizations, AMM/lending oracle math, cross-chain bridge verification, `x402` payment bounds, or zkVM prover/compiler pipeline).
2. Query `search_blockchain(query=..., category="security", sort="year_desc", limit=15)` and also check `"smart-contracts"`, `"defi"`, `"zkp"`, or `"interoperability"` depending on target surface.
3. Pull high-citation exploit taxonomies via `search_blockchain(..., sort="citations", min_citations=10)` and inspect cited benchmarks/datasets using `get_resource`.
4. Read relevant papers with `get_paper(..., view="fulltext")` to extract exact attack invariants, gas/detection gaps, and published countermeasures.
5. Cite exact paper IDs (`bcp_...`), arXiv/IACR IDs, or DOIs alongside every recommended check or invariant test.
