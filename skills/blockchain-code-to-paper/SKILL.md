---
name: blockchain-code-to-paper
description: Trace a blockchain repository, protocol, or client codebase to its linked academic papers and formal specifications using the Blockchain Research MCP.
---

# Trace Blockchain Code to Papers

1. Identify the repository slug or protocol name (e.g., `owner/repo` or protocol mechanism).
2. Query `search_blockchain(query=..., search_type="resource", sort="linked")` and inspect matches with `get_resource(resource_id_or_key=...)`.
3. Follow `publications[].paper_id` with `get_paper(..., view="context")` and trace follow-up security audits or improvements with `get_paper_citations`.
4. Always verify repository identity and recorded relationship labels (`code_for_or_mentioned`) against the paper text before attributing an implementation.
