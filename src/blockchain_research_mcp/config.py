"""Runtime configuration for Blockchain Research MCP."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GITHUB_REPO = "shripad-jyothinath/blockchain-research-mcp"
DEFAULT_RELEASE_TAG = "v0.1.0"
DEFAULT_DATA_ASSET = f"blockchain-research-data-{DEFAULT_RELEASE_TAG}.tar.gz"


def user_cache_data_dir() -> Path:
    """Return the per-user default data directory for wheel/uvx installs."""
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "blockchain-research-mcp" / "data"


def resolve_default_data_dir() -> Path:
    """Locate the active data directory across cloned repos, editable venvs, and uvx installs."""
    cwd_data = Path.cwd() / "data"
    if (cwd_data / "blockchain_research.db").exists():
        return cwd_data
    pkg_data = PACKAGE_ROOT / "data"
    if (pkg_data / "blockchain_research.db").exists():
        return pkg_data
    xdg_data = user_cache_data_dir()
    if (xdg_data / "blockchain_research.db").exists():
        return xdg_data
    return pkg_data if (PACKAGE_ROOT / "pyproject.toml").exists() else xdg_data


DEFAULT_DATA_DIR = resolve_default_data_dir()


@dataclass(frozen=True)
class RuntimeConfig:
    data_dir: Path
    db_path: Path
    embeddings_path: Path
    paper_ids_path: Path
    pdf_cache_dir: Path
    embedding_model: str
    http_timeout: float
    user_agent: str
    openalex_mailto: str
    log_level: str
    disable_vectors: bool = False
    turso_database_url: str | None = None
    turso_auth_token: str | None = None
    turso_vector_index: str = "paper_vectors_vec_idx"
    fastembed_cache_dir: str | None = None


def load_config() -> RuntimeConfig:
    default_dir = resolve_default_data_dir()
    data_dir = Path(os.environ.get("BLOCKCHAIN_MCP_DATA_DIR", str(default_dir))).expanduser().resolve()
    db_path = Path(os.environ.get("BLOCKCHAIN_MCP_DB_PATH", str(data_dir / "blockchain_research.db"))).expanduser().resolve()
    embeddings_path = Path(
        os.environ.get("BLOCKCHAIN_MCP_EMBEDDINGS_PATH", str(data_dir / "embeddings.f16.npy"))
    ).expanduser().resolve()
    paper_ids_path = Path(
        os.environ.get("BLOCKCHAIN_MCP_PAPER_IDS_PATH", str(data_dir / "paper_ids.json"))
    ).expanduser().resolve()
    pdf_cache_dir = Path(
        os.environ.get("BLOCKCHAIN_MCP_PDF_CACHE_DIR", str(data_dir / "pdf_cache"))
    ).expanduser().resolve()

    disable_vec_raw = os.environ.get("BLOCKCHAIN_MCP_DISABLE_VECTORS", "").strip().lower()
    disable_vectors = disable_vec_raw in {"1", "true", "yes", "on"}

    turso_database_url = os.environ.get("TURSO_DATABASE_URL", "").strip() or None
    turso_auth_token = os.environ.get("TURSO_AUTH_TOKEN", "").strip() or None
    fastembed_cache_dir = os.environ.get("BLOCKCHAIN_MCP_FASTEMBED_CACHE_DIR", "").strip() or None

    return RuntimeConfig(
        data_dir=data_dir,
        db_path=db_path,
        embeddings_path=embeddings_path,
        paper_ids_path=paper_ids_path,
        pdf_cache_dir=pdf_cache_dir,
        embedding_model=os.environ.get("BLOCKCHAIN_MCP_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        http_timeout=float(os.environ.get("BLOCKCHAIN_MCP_TIMEOUT", "30")),
        user_agent=os.environ.get(
            "BLOCKCHAIN_MCP_USER_AGENT",
            f"blockchain-research-mcp/0.1.0 (https://github.com/{DEFAULT_GITHUB_REPO})",
        ),
        openalex_mailto=os.environ.get("OPENALEX_MAILTO", "research@blockchain-mcp.org"),
        log_level=os.environ.get("BLOCKCHAIN_MCP_LOG_LEVEL", "WARNING").upper(),
        disable_vectors=disable_vectors,
        turso_database_url=turso_database_url,
        turso_auth_token=turso_auth_token,
        turso_vector_index=os.environ.get("BLOCKCHAIN_MCP_TURSO_VECTOR_INDEX", "paper_vectors_vec_idx").strip()
        or "paper_vectors_vec_idx",
        fastembed_cache_dir=fastembed_cache_dir,
    )
