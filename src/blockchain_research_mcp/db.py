"""SQLite + FTS5 + memory-mapped embedding store for Blockchain Research MCP."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from .config import RuntimeConfig

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA temp_store=MEMORY;

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS papers (
    paper_id TEXT PRIMARY KEY,
    openalex_id TEXT UNIQUE,
    doi TEXT,
    arxiv_id TEXT,
    iacr_id TEXT,
    title TEXT NOT NULL,
    abstract TEXT NOT NULL,
    year INTEGER,
    published_date TEXT,
    work_type TEXT,
    citations INTEGER NOT NULL DEFAULT 0,
    venue_key TEXT,
    venue_name TEXT,
    venue_tier TEXT,
    reputation_score REAL NOT NULL DEFAULT 0.0,
    categories_json TEXT NOT NULL DEFAULT '[]',
    concepts_json TEXT NOT NULL DEFAULT '[]',
    concepts_text TEXT NOT NULL DEFAULT '',
    authors_json TEXT NOT NULL DEFAULT '[]',
    authors_text TEXT NOT NULL DEFAULT '',
    primary_url TEXT,
    pdf_url TEXT,
    is_oa INTEGER NOT NULL DEFAULT 0,
    cluster_id INTEGER,
    cluster_dist REAL,
    has_code INTEGER NOT NULL DEFAULT 0,
    source_pool TEXT DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_papers_doi ON papers(doi);
CREATE INDEX IF NOT EXISTS idx_papers_arxiv ON papers(arxiv_id);
CREATE INDEX IF NOT EXISTS idx_papers_iacr ON papers(iacr_id);
CREATE INDEX IF NOT EXISTS idx_papers_year ON papers(year);
CREATE INDEX IF NOT EXISTS idx_papers_citations ON papers(citations DESC);
CREATE INDEX IF NOT EXISTS idx_papers_venue ON papers(venue_key);
CREATE INDEX IF NOT EXISTS idx_papers_cluster ON papers(cluster_id);

CREATE VIRTUAL TABLE IF NOT EXISTS papers_fts USING fts5(
    title,
    concepts_text,
    abstract,
    venue_name,
    authors_text,
    content='papers',
    content_rowid='rowid',
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS authors (
    author_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    orcid TEXT,
    last_institution_id TEXT,
    last_institution_name TEXT,
    paper_count INTEGER NOT NULL DEFAULT 0,
    total_citations INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_authors_name ON authors(name);
CREATE INDEX IF NOT EXISTS idx_authors_citations ON authors(total_citations DESC);

CREATE TABLE IF NOT EXISTS paper_authors (
    paper_id TEXT NOT NULL,
    author_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    institution_id TEXT,
    PRIMARY KEY (paper_id, author_id)
);
CREATE INDEX IF NOT EXISTS idx_pa_author ON paper_authors(author_id, paper_id);
CREATE INDEX IF NOT EXISTS idx_pa_inst ON paper_authors(institution_id, author_id);

CREATE TABLE IF NOT EXISTS venues (
    venue_key TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    venue_type TEXT,
    publisher TEXT,
    tier TEXT,
    h_index INTEGER NOT NULL DEFAULT 0,
    two_yr_citedness REAL NOT NULL DEFAULT 0.0,
    paper_count INTEGER NOT NULL DEFAULT 0,
    total_citations INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_venues_name ON venues(name);
CREATE INDEX IF NOT EXISTS idx_venues_citations ON venues(total_citations DESC);

CREATE TABLE IF NOT EXISTS institutions (
    institution_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    country_code TEXT,
    inst_type TEXT,
    paper_count INTEGER NOT NULL DEFAULT 0,
    total_citations INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_inst_name ON institutions(name);
CREATE INDEX IF NOT EXISTS idx_inst_citations ON institutions(total_citations DESC);

CREATE TABLE IF NOT EXISTS paper_citations (
    citing_paper_id TEXT NOT NULL,
    cited_paper_id TEXT NOT NULL,
    PRIMARY KEY (citing_paper_id, cited_paper_id)
);
CREATE INDEX IF NOT EXISTS idx_pc_cited ON paper_citations(cited_paper_id, citing_paper_id);

CREATE TABLE IF NOT EXISTS directions (
    cluster_id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    summary_markdown TEXT NOT NULL,
    top_concepts_json TEXT NOT NULL DEFAULT '[]',
    top_concepts_text TEXT NOT NULL DEFAULT '',
    categories_json TEXT NOT NULL DEFAULT '[]',
    n_papers INTEGER NOT NULL DEFAULT 0,
    total_citations INTEGER NOT NULL DEFAULT 0,
    top_authors_json TEXT NOT NULL DEFAULT '[]',
    top_venues_json TEXT NOT NULL DEFAULT '[]',
    year_counts_json TEXT NOT NULL DEFAULT '{}',
    neighbors_json TEXT NOT NULL DEFAULT '[]'
);

CREATE VIRTUAL TABLE IF NOT EXISTS directions_fts USING fts5(
    title,
    top_concepts_text,
    summary_markdown,
    content='directions',
    content_rowid='rowid',
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS resources (
    resource_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    provider TEXT NOT NULL,
    provider_key TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    url TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    linked_paper_count INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_resources_linked ON resources(linked_paper_count DESC);

CREATE TABLE IF NOT EXISTS paper_resources (
    paper_id TEXT NOT NULL,
    resource_id TEXT NOT NULL,
    relationship TEXT NOT NULL,
    evidence TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (paper_id, resource_id)
);
CREATE INDEX IF NOT EXISTS idx_pr_resource ON paper_resources(resource_id, paper_id);
"""


def connect_rw(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=60.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA cache_size=-131072")  # ~128MB page cache during build
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA_SQL)
    conn.commit()


def rebuild_fts(conn: sqlite3.Connection) -> None:
    conn.execute("INSERT INTO papers_fts(papers_fts) VALUES('rebuild')")
    conn.execute("INSERT INTO directions_fts(directions_fts) VALUES('rebuild')")
    conn.commit()


class CorpusStore:
    """Read-only runtime store used by MCP tools."""

    def __init__(self, config: RuntimeConfig):
        self.config = config
        self._conn: sqlite3.Connection | None = None
        self._embeddings: np.ndarray | None = None
        self._paper_ids: list[str] | None = None
        self._paper_id_to_idx: dict[str, int] | None = None
        self._embedder: Any = None

    def get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            if not self.config.db_path.exists():
                raise FileNotFoundError(
                    f"Corpus database not found at {self.config.db_path}. "
                    "Run `blockchain-research-setup --download-data` to fetch the prebuilt 160k+ corpus "
                    "or run the ingestion pipeline (`python -m blockchain_research_mcp.pipeline.ingest`)."
                )
            uri = f"file:{self.config.db_path}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA cache_size=-65536")
            conn.execute("PRAGMA temp_store=MEMORY")
            self._conn = conn
        return self._conn

    def has_vectors(self) -> bool:
        if self.config.disable_vectors:
            return False
        return self.config.embeddings_path.exists() and self.config.paper_ids_path.exists()

    def load_vectors(self) -> tuple[np.ndarray, list[str], dict[str, int]]:
        if self._embeddings is None or self._paper_ids is None or self._paper_id_to_idx is None:
            self._embeddings = np.load(str(self.config.embeddings_path), mmap_mode="r")
            with open(self.config.paper_ids_path, "r", encoding="utf-8") as f:
                self._paper_ids = json.load(f)
            self._paper_id_to_idx = {pid: i for i, pid in enumerate(self._paper_ids)}
        return self._embeddings, self._paper_ids, self._paper_id_to_idx

    def embed_query(self, query: str) -> np.ndarray:
        if self._embedder is None:
            from fastembed import TextEmbedding
            self._embedder = TextEmbedding(model_name=self.config.embedding_model, threads=4)
        vec = next(self._embedder.embed([query]))
        arr = np.asarray(vec, dtype=np.float32)
        norm = np.linalg.norm(arr)
        if norm > 0:
            arr /= norm
        return arr

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        self._embeddings = None
        self._embedder = None
