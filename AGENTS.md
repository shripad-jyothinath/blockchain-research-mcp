# Agent Instructions — Blockchain Research MCP

This repository provides a **read-only MCP knowledge graph** over **165,588+ vetted blockchain, cryptography, DeFi, MEV, consensus, ZKP, and smart-contract papers**.

## Preferred MCP Workflow
1. **Discovery:** Call `search_blockchain` first (`search_type="paper" | "cluster" | "resource" | "author" | "venue" | "institution"`). Use `category` filters (`zkp`, `consensus`, `smart-contracts`, `defi`, `mev`, `layer2`, `security`, `privacy`, `cryptography`, `interoperability`, `identity-governance`, `p2p-networking`) to stay high-signal.
2. **Reading & Verification:** Pass returned IDs (`bcp_...`), DOIs, arXiv IDs, or IACR ePrint IDs to `get_paper(view="context")` and fetch `get_paper(view="fulltext")` when exact proofs, bounds, or benchmarks matter.
3. **Citation Graph & Clusters:** Use `get_paper_citations` (`references` / `cited_by`) and `get_direction` / `get_direction_papers` to map research lineages cleanly.
4. **Resources & Guided Prompts:** Use `blockchain://overview`, `blockchain://categories`, `blockchain://paper/{identifier}`, `blockchain://direction/{cluster_id}`, or MCP prompts (`prior_work_check`, `code_to_paper_trace`, `security_audit_brief`, `hackathon_radar`, `researcher_dossier`).

Never fabricate paper titles, IDs, or metrics that were not observed in MCP tool outputs.
