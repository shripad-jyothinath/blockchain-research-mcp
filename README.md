# Blockchain Research MCP

A **Lacuna-style scholarly knowledge graph and Model Context Protocol (MCP) server** built for **blockchain developers, protocol engineers, security auditors, DeFi researchers, and AI coding agents**.

Curated from **OpenAlex**, **OpenAIRE Graph**, **IACR Cryptology ePrint Archive**, **arXiv**, and **DOAJ**, the corpus contains **165,588 vetted scholarly papers** spanning consensus & BFT, zero-knowledge proofs (`zkp`), smart contract security (`smart-contracts`), DeFi (`defi`), MEV (`mev`), Layer-2 scaling (`layer2`), post-quantum cryptography (`cryptography`), privacy (`privacy`), cross-chain interoperability (`interoperability`), identity/governance (`identity-governance`), and P2P networking (`p2p-networking`) — strictly gated to exclude predatory paper-mills, retracted articles, and unreviewed spam.

---

## Full MCP Capabilities (`Tools` + `Resources` + `Prompts` + `Skills`)

- **14 Read-Only MCP Tools (`server.py`):**
  - `search_blockchain`: Hybrid lexical **SQLite FTS5 BM25** + **384-d dense vector semantic search** + reputation scoring across papers, direction clusters, codebases, authors, venues, and institutions, with filtering by `category`, `date_from`/`date_to`, `venue`, `author_id`, `min_citations`, and `has_code`.
  - `get_paper`: Resolve internal `bcp_...` IDs, OpenAlex IDs, DOIs, arXiv IDs/URLs, or IACR ePrint IDs/URLs (`context`, `full`, `preview`, `concepts`, `neighbors`, and live paged `fulltext` via arXiv HTML / OA & IACR PDF extraction).
  - `get_paper_citations`: Trace in-corpus foundational references (`references`) and follow-up works (`cited_by`).
  - `get_direction` & `get_direction_papers`: Inspect **578** semantic research direction clusters with key authors, venues, summaries, and adjacent directions.
  - `get_resource`: Map GitHub repositories back to their introducing and citing research papers.
  - `get_author_context`, `get_author_papers`, `get_author_directions`, `get_author_neighbors`, `get_venue_context`, `get_institution_context`, `get_institution_authors`, `get_corpus_overview`.
- **4 MCP Resources:**
  - `blockchain://overview` (`application/json`) — Corpus stats, tier counts, top directions, flagship venues.
  - `blockchain://categories` (`application/json`) — All 12 blockchain domain category filters.
  - `blockchain://paper/{identifier}` (`application/json`) — Instant structured context for any DOI, arXiv, IACR, or `bcp_...` ID.
  - `blockchain://direction/{cluster_id}` (`application/json`) — Research direction briefing.
- **5 MCP Prompts (Slash Commands in Claude Code / OpenCode / Cursor / Antigravity):**
  - `prior_work_check` · `code_to_paper_trace` · `security_audit_brief` · `hackathon_radar` · `researcher_dossier`
- **3 Agent Skills (`skills/`):**
  - `blockchain-prior-work` · `blockchain-code-to-paper` · `blockchain-security-audit`

---

## Quick Start (Download the 160k Corpus + Install into Your Coding Harness)

Because SQLite (`~880 MB`) + `float16` embeddings (`~118 MB`) exceed Git's file limit, the prebuilt **160,547-paper dataset** is hosted on **GitHub Releases (`v0.1.0`)**.

### Option 1: One-Command Install Across All Coding Harnesses (`uv` / `uvx`)

Requires Python `3.11+` and [`uv`](https://docs.astral.sh/uv/getting-started/installation/).

```bash
# 1. Download the prebuilt 160,547-paper corpus (~400-500 MB compressed) into ~/.local/share/blockchain-research-mcp/data
uvx --from git+https://github.com/shripad-jyothinath/blockchain-research-mcp.git \
  blockchain-research-setup --download-data

# 2. Configure Claude Code, Antigravity, OpenCode, Codex, Cursor, and VS Code (+ skills)
uvx --from git+https://github.com/shripad-jyothinath/blockchain-research-mcp.git \
  blockchain-research-setup --install-harness all --uvx
```

Or configure specific harnesses only: `--install-harness claude-code antigravity opencode`.

### Option 2: Zero-Download Hosted Server (`$0` Remote Streamable HTTP)

**Live hosted endpoint (no signup, no local storage):**

```text
https://blockchain-research-mcp.onrender.com/mcp
```

It serves the full **165,588-paper** corpus from **Turso Cloud** (libSQL, 5 GB free tier) with hybrid **FTS5 BM25 + 384-d semantic vector search**. The Render free instance sleeps after 15 minutes idle, so the first request after a quiet period takes ~50 seconds to wake. Health check: `curl https://blockchain-research-mcp.onrender.com/health`.

Anyone connects in one command:

```bash
# Claude Code
claude mcp add --transport http blockchain-research https://blockchain-research-mcp.onrender.com/mcp

# OpenCode
opencode mcp add blockchain-research --url https://blockchain-research-mcp.onrender.com/mcp

# Codex
codex mcp add blockchain-research --url https://blockchain-research-mcp.onrender.com/mcp
```

Or in Antigravity (`~/.gemini/config/mcp_config.json`) / Cursor:

```json
{
  "mcpServers": {
    "blockchain-research": {
      "url": "https://blockchain-research-mcp.onrender.com/mcp"
    }
  }
}
```

#### Deploy Your Own Hosted Instance (`$0` Turso + Render)

The included `Dockerfile` + `render.yaml` deploy the streamable-HTTP server to Render's free 512 MB instance backed by a Turso libSQL database:

```bash
# 1. Build a Turso-ready SQLite file (adds a paper_vectors F32_BLOB(384) table from embeddings.f16.npy)
uv run python -m blockchain_research_mcp.pipeline.export_turso --out data/turso_upload.db

# 2. Create a Turso group + database and upload the file (requires the Turso CLI)
turso group create blockchain-research --location aws-ap-southeast-1 --wait
turso db create blockchain-research --group blockchain-research --from-file data/turso_upload.db --wait

# 3. Create a read-only database token for the server
turso db tokens create blockchain-research --read-only
```

Then create a Blueprint from this repository in Render (`render.yaml`), and set the two `sync: false` environment variables: `TURSO_DATABASE_URL` (`turso db show blockchain-research --url`) and `TURSO_AUTH_TOKEN`.

| Hosting Option | Free Tier Specs | Recommended Mode | Notes |
| :--- | :--- | :--- | :--- |
| **Turso Cloud + Render Free (`render.yaml`)** | **5 GB DB** + **512 MB RAM** | Full Hybrid (**BM25 + Semantic Vectors** via Turso) | `24/7` free; Render sleeps after 15 min idle and wakes on HTTP requests |
| **Oracle Cloud Always Free (`ARM Ampere`)** | **2 OCPUs · 12 GB RAM · 200 GB disk** | Full Hybrid (**BM25 + Semantic Vectors**, `~499 MB` RSS) | Best `24/7` never-sleeps free server (`$0/mo`; card verification required at signup) |
| **Cloudflare Tunnel (`cloudflared`)** | Your local hardware (`$0`) | Full Hybrid (**BM25 + Semantic Vectors**) | Instant zero-cloud setup exposing `http://127.0.0.1:8000/mcp` at an HTTPS URL |
| **Google Cloud Run (`Always Free`)** | **360k GiB-s/mo** + **2M reqs/mo** | Full Hybrid (`1–2 GiB`) or `~90 MB` BM25 mode | Scales to `0` on idle cleanly |

Once deployed at `https://<your-hosted-url>/mcp`, anyone connects in one command with **zero local storage**:

```bash
# Claude Code
claude mcp add --transport http blockchain-research https://<your-hosted-url>/mcp

# OpenCode
opencode mcp add blockchain-research --url https://<your-hosted-url>/mcp

# Codex
codex mcp add blockchain-research --url https://<your-hosted-url>/mcp
```

Or in Antigravity (`~/.gemini/config/mcp_config.json`) / Cursor:

```json
{
  "mcpServers": {
    "blockchain-research": {
      "url": "https://<your-hosted-url>/mcp"
    }
  }
}
```

---

## Harness-by-Harness Setup

### Claude Code
Project-level `.mcp.json` is already committed in the repository root. To add globally for all projects:

```bash
claude mcp add --scope user blockchain-research -- \
  uvx --from git+https://github.com/shripad-jyothinath/blockchain-research-mcp.git blockchain-research-mcp
```

Or merge `harnesses/claude-code.mcp.json` into `~/.claude.json`. Verify with `claude mcp get blockchain-research`.

### Antigravity
Run `blockchain-research-setup --install-harness antigravity --uvx` (or merge `harnesses/antigravity.mcp_config.json` into `~/.gemini/config/mcp_config.json`).  
Agent Plugin manifest (`plugin.json`), `mcp.json`, and `skills/` are included in the repo root.

### OpenCode
Project-level `opencode.json` is included in the repository root. To configure globally in `~/.config/opencode/opencode.json`, either run:

```bash
opencode mcp add --global blockchain-research -- \
  uvx --from git+https://github.com/shripad-jyothinath/blockchain-research-mcp.git blockchain-research-mcp
```

Or merge `harnesses/opencode.json` (OpenCode V2 `mcp.servers` format with `type: "local"`). MCP prompts automatically surface as `/blockchain_research:*` slash commands.

### Codex CLI / App / IDE
```bash
codex mcp add blockchain-research -- \
  uvx --from git+https://github.com/shripad-jyothinath/blockchain-research-mcp.git blockchain-research-mcp
```
Or append `harnesses/codex.config.toml` to `~/.codex/config.toml`.

### Cursor & VS Code
- **Cursor:** Merge `harnesses/cursor.mcp.json` into `~/.cursor/mcp.json` or `.cursor/mcp.json`, or install as a local Agent Plugin (`plugin.json` + `mcp.json` + `skills/`).
- **VS Code:** Merge `harnesses/vscode.mcp.json` into `.vscode/mcp.json`.

### Local Clone / Development Mode
```bash
git clone https://github.com/shripad-jyothinath/blockchain-research-mcp.git
cd blockchain-research-mcp
uv sync --extra dev

# Download prebuilt 160k corpus into ./data/
uv run blockchain-research-setup --download-data --data-dir ./data

# Or run tests cleanly against the fixture store
uv run pytest -v

# Run stdio or Streamable HTTP transport manually
uv run blockchain-research-mcp
uv run blockchain-research-mcp --transport streamable-http --host 127.0.0.1 --port 8000
```

---

## Corpus Curation & Rebuilding From Source

Every paper passes `blockchain_research_mcp.pipeline.reputation.evaluate_paper`:
1. **Scholarly Hygiene:** English-language `article` / `conference-paper` / `preprint` / `review` / `book-chapter` with non-retracted status, complete title & abstract (`>= 80` chars), and author metadata.
2. **Predatory & Noise Filtering:** Blocks paper-mill / vanity domains and uncited unreviewed repository drops.
3. **Tiered Acceptance:** `flagship` (`IACR ePrint`, `arXiv`, `IEEE S&P`, `ACM CCS`, `USENIX Security`, `NDSS`, `PODC`, `DISC`, `FC`, `AFT`, `CRYPTO`/`EUROCRYPT`/`ASIACRYPT`, `IEEE TDSC`, `IEEE TIFS`, `>= 25` citations), `peer_reviewed` (IEEE, ACM, Springer, Elsevier, Wiley, Oxford, Cambridge, Nature, USENIX, SIAM, MIT Press, DOAJ, OpenAIRE peer-reviewed), and `cited_scholarly`.

To rebuild or incrementally update with the newest arXiv + OpenAIRE papers:

```bash
# Harvest multi-year 160k+ corpus (or delta update recent Nov-Dec papers)
uv run python -m blockchain_research_mcp.pipeline.ingest --target 168000
uv run python -m blockchain_research_mcp.pipeline.harvest_recent

# Generate incremental embeddings (auto-selects OpenVINO GPU when available) & cluster directions
uv run python -m blockchain_research_mcp.pipeline.cluster

# Audit DB counts and quality invariants
uv run python -m blockchain_research_mcp.pipeline.verify
```

## License

MIT — see [pyproject.toml](pyproject.toml).
