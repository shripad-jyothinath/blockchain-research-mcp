# CLAUDE.md

See `AGENTS.md` for MCP usage conventions.

## Quick Commands (Local Repo Development)
- Run test suite: `.venv/bin/pytest -v` (or `uv run pytest -v`)
- Verify database & index integrity: `.venv/bin/python -m blockchain_research_mcp.pipeline.verify`
- Run stdio MCP server: `.venv/bin/blockchain-research-mcp`
- Configure local harnesses or download release dataset: `.venv/bin/blockchain-research-setup --help`
