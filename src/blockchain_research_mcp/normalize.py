"""Identifier normalization and text reconstruction helpers."""

from __future__ import annotations

import re
from typing import Any

ARXIV_RE = re.compile(r"(?:arxiv\.org/(?:abs|pdf|html)/|arxiv:)?(\d{4}\.\d{4,5}(?:v\d+)?)", re.I)
ARXIV_OLD_RE = re.compile(r"(?:arxiv\.org/(?:abs|pdf)/|arxiv:)?([a-z\-]+(?:\.[a-z\-]+)?/\d{7}(?:v\d+)?)", re.I)
IACR_RE = re.compile(r"(?:eprint\.iacr\.org/)?(\d{4}/\d{3,5})", re.I)
DOI_RE = re.compile(r"(?:https?://(?:dx\.)?doi\.org/|doi:)?(10\.\d{4,9}/[^\s\"<>]+)", re.I)
OPENALEX_ID_RE = re.compile(r"(?:https?://openalex\.org/)?([WASITC]\d+)", re.I)
GITHUB_RE = re.compile(r"https?://(?:www\.)?github\.com/([A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+)", re.I)
HF_RE = re.compile(r"https?://(?:www\.)?huggingface\.co/((?:datasets/|spaces/)?[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+)", re.I)


def reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """Reconstruct plain text abstract from OpenAlex inverted index."""
    if not inverted_index:
        return ""
    max_pos = -1
    for positions in inverted_index.values():
        if positions:
            m = max(positions)
            if m > max_pos:
                max_pos = m
    if max_pos < 0 or max_pos > 15000:
        return ""
    words = [""] * (max_pos + 1)
    for token, positions in inverted_index.items():
        for p in positions:
            if 0 <= p <= max_pos:
                words[p] = token
    text = " ".join(w for w in words if w).strip()
    return re.sub(r"\s+", " ", text)


def clean_doi(raw: str | None) -> str | None:
    if not raw:
        return None
    m = DOI_RE.search(raw.strip())
    if not m:
        return None
    return m.group(1).rstrip(".,;)").lower()


def extract_arxiv_id(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip()
    m = ARXIV_RE.search(s)
    if m:
        return re.sub(r"v\d+$", "", m.group(1))
    m2 = ARXIV_OLD_RE.search(s)
    if m2:
        return re.sub(r"v\d+$", "", m2.group(1).lower())
    return None


def extract_iacr_id(raw: str | None) -> str | None:
    if not raw:
        return None
    m = IACR_RE.search(raw.strip())
    return m.group(1) if m else None


def short_openalex_id(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip()
    if s.startswith("bcp_"):
        return "W" + s[4:]
    m = OPENALEX_ID_RE.search(s)
    return m.group(1).upper() if m else None


def paper_id_from_oa(oa_id: str) -> str:
    short = short_openalex_id(oa_id) or oa_id
    return f"bcp_{short}" if not short.startswith("bcp_") else short


def parse_paper_lookup(identifier: str) -> dict[str, str]:
    """Identify whether an input string is a bcp_ ID, OpenAlex ID, DOI, arXiv ID, or IACR ID."""
    s = identifier.strip()
    if s.startswith("bcp_"):
        return {"kind": "paper_id", "value": s}
    if re.fullmatch(r"W\d+", s, re.I) or "openalex.org/W" in s:
        short = short_openalex_id(s)
        if short:
            return {"kind": "paper_id", "value": f"bcp_{short}"}
    if "eprint.iacr.org" in s or re.fullmatch(r"\d{4}/\d{3,5}", s):
        iacr = extract_iacr_id(s)
        if iacr:
            return {"kind": "iacr", "value": iacr}
    if "arxiv" in s.lower() or re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", s):
        ax = extract_arxiv_id(s)
        if ax:
            return {"kind": "arxiv", "value": ax}
    doi = clean_doi(s)
    if doi:
        return {"kind": "doi", "value": doi}
    return {"kind": "paper_id", "value": s}


def parse_date_bound(value: str | None, is_end: bool = False) -> str | None:
    """Normalize YYYY, YYYY-MM, or YYYY-MM-DD into ISO YYYY-MM-DD."""
    if not value:
        return None
    v = value.strip()
    if re.fullmatch(r"\d{4}", v):
        return f"{v}-12-31" if is_end else f"{v}-01-01"
    if re.fullmatch(r"\d{4}-\d{2}", v):
        year, month = int(v[:4]), int(v[5:7])
        if not (1 <= month <= 12):
            raise ValueError(f"Invalid month in date bound: {value}")
        if not is_end:
            return f"{v}-01"
        days = [31, 29 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        return f"{v}-{days[month - 1]:02d}"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
        return v
    raise ValueError(f"Date bound must be YYYY, YYYY-MM, or YYYY-MM-DD (got {value!r})")


def extract_github_repos(text: str) -> list[str]:
    """Extract normalized owner/repo pairs from URLs in text."""
    seen: list[str] = []
    for m in GITHUB_RE.finditer(text or ""):
        slug = m.group(1).rstrip(".,;:)]}\"'")
        # Strip trailing .git or common non-repo suffixes
        if slug.endswith(".git"):
            slug = slug[:-4]
        parts = slug.split("/")
        if len(parts) == 2 and parts[0].lower() not in {"orgs", "topics", "features", "search", "sponsors", "settings"}:
            norm = f"{parts[0]}/{parts[1]}"
            if norm not in seen:
                seen.append(norm)
    return seen


def truncate_snippet(text: str, max_len: int = 320) -> str:
    if not text:
        return ""
    if len(text) <= max_len:
        return text
    cut = text[: max_len - 1].rsplit(" ", 1)[0]
    return (cut or text[: max_len - 1]) + "…"


NON_ENGLISH_STOPWORDS = frozenset({
    "analisis", "perbandingan", "keamanan", "berbasis", "penggunaan", "penerapan",
    "implementasi", "teknologi", "pada", "untuk", "dengan", "dalam", "sebagai",
    "análisis", "desarrollo", "implementación", "mediante", "basado", "sistema",
    "seguridad", "para", "sobre", "desde", "entre", "análise", "desenvolvimento",
    "segurança", "estudo", "baseado", "étude", "développement", "sécurité", "système",
    "avec", "dans", "pour", "sur", "entwicklung", "sicherheit", "untersuchung",
    "für", "und", "mit", "von", "der", "die", "das", "исследование", "анализ",
})


def is_likely_english(title: str, abstract: str) -> bool:
    """Reject non-Latin scripts and common non-English titles mislabeled as English/und."""
    text = f"{title} {abstract[:300]}"
    if not text.strip():
        return False
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    if ascii_chars / max(1, len(text)) < 0.90:
        return False
    title_words = re.findall(r"[a-zA-Z\u00C0-\u024F]+", title.lower())
    if not title_words:
        return False
    non_en_hits = sum(1 for w in title_words if w in NON_ENGLISH_STOPWORDS)
    if non_en_hits >= 2 or (len(title_words) <= 6 and non_en_hits >= 1):
        return False
    return True


def normalize_title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (title or "").lower())


def safe_json_loads(raw: Any, default: Any = None) -> Any:
    import json
    if raw is None or raw == "":
        return default
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(raw)
    except Exception:
        return default
