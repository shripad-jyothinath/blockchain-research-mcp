---
name: blockchain-prior-work
description: Search and compare prior blockchain, cryptography, consensus, DeFi, MEV, or smart-contract security research using the Blockchain Research MCP. Use before designing a protocol, proving a construction, or writing an EIP/audit mitigation.
---

# Check Blockchain Prior Work

1. Identify the protocol mechanism, security model, cryptographic primitive, or economic invariant.
2. Start with `search_blockchain(query=..., search_type="paper")` using hybrid ranking (and optionally `category` such as `"zkp"`, `"consensus"`, `"defi"`, `"mev"`, `"smart-contracts"`, `"layer2"`).
3. Broaden via research directions: `search_blockchain(query=..., search_type="cluster")`, then `get_direction(cluster_id=...)` and `get_direction_papers(cluster_id=...)`.
4. Trace evolution with `get_paper_citations(paper_id_or_identifier=..., direction="both")` to inspect both foundational predecessors and follow-up attacks/optimizations.
5. Read key papers with `get_paper(..., view="context")` and fetch `view="fulltext"` when exact definitions, gas benchmarks, or proof assumptions matter.
6. Report queries, filters, paper IDs/DOIs/arXiv IDs, and key tradeoffs; missing matches never establish novelty.
