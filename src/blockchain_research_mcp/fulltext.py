"""On-demand full-text fetcher and local disk cache for arXiv, IACR ePrint, and OA PDFs."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import pymupdf
import httpx

from .config import RuntimeConfig


def _clean_html_text(html_body: str) -> str:
    # Strip scripts/styles and collapse tags into readable paragraphs
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html_body, flags=re.S | re.I)
    text = re.sub(r"</?(p|div|section|h[1-6]|li|br|tr)[^>]*>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    parts: list[str] = []
    for page_idx, page in enumerate(doc):
        txt = page.get_text("text")
        if txt:
            parts.append(f"--- Page {page_idx + 1} ---\n{txt.strip()}")
    doc.close()
    return "\n\n".join(parts).strip()


async def fetch_paper_fulltext(
    *,
    config: RuntimeConfig,
    paper_id: str,
    arxiv_id: str | None,
    iacr_id: str | None,
    pdf_url: str | None,
    offset: int = 0,
    max_chars: int = 40000,
) -> dict[str, Any]:
    """Fetch, cache, and paginate full text for a paper."""
    max_chars = max(1000, min(100000, int(max_chars or 40000)))
    offset = max(0, int(offset or 0))

    config.pdf_cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.sha256(f"{paper_id}:{arxiv_id}:{iacr_id}:{pdf_url}".encode()).hexdigest()[:24]
    cache_txt = config.pdf_cache_dir / f"{cache_key}.txt"
    cache_meta = config.pdf_cache_dir / f"{cache_key}.fmt"

    full_text = ""
    fmt = "unavailable"
    source_url = None

    if cache_txt.exists():
        full_text = cache_txt.read_text(encoding="utf-8", errors="replace")
        fmt = cache_meta.read_text(encoding="utf-8").strip() if cache_meta.exists() else "pdf_text"
    else:
        candidates: list[tuple[str, str]] = []
        if arxiv_id:
            candidates.append(("html", f"https://arxiv.org/html/{arxiv_id}"))
            candidates.append(("pdf", f"https://arxiv.org/pdf/{arxiv_id}"))
        if iacr_id:
            candidates.append(("pdf", f"https://eprint.iacr.org/{iacr_id}.pdf"))
        if pdf_url and pdf_url not in {u for _, u in candidates}:
            candidates.append(("pdf", pdf_url))

        async with httpx.AsyncClient(
            headers={"User-Agent": config.user_agent},
            follow_redirects=True,
            timeout=config.http_timeout,
        ) as client:
            for kind, url in candidates:
                try:
                    resp = await client.get(url)
                    if resp.status_code != 200:
                        continue
                    ctype = resp.headers.get("content-type", "").lower()
                    if kind == "html" and "text/html" in ctype and len(resp.text) > 2000:
                        extracted = _clean_html_text(resp.text)
                        if len(extracted) > 1500:
                            full_text = extracted
                            fmt = "arxiv_html"
                            source_url = url
                            break
                    elif "pdf" in ctype or resp.content[:4] == b"%PDF":
                        extracted = _extract_pdf_text(resp.content)
                        if len(extracted) > 500:
                            full_text = extracted
                            fmt = "pdf_text"
                            source_url = url
                            break
                except Exception:
                    continue

        if full_text:
            cache_txt.write_text(full_text, encoding="utf-8")
            cache_meta.write_text(fmt, encoding="utf-8")

    if not full_text:
        return {
            "paper_id": paper_id,
            "available": False,
            "format": "unavailable",
            "note": "No open-access PDF or arXiv HTML full text could be retrieved for this paper.",
            "pdf_url": pdf_url,
        }

    total_chars = len(full_text)
    slice_text = full_text[offset : offset + max_chars]
    next_offset = offset + len(slice_text) if (offset + len(slice_text)) < total_chars else None

    return {
        "paper_id": paper_id,
        "available": True,
        "format": fmt,
        "source_url": source_url or pdf_url,
        "offset": offset,
        "max_chars": max_chars,
        "total_chars": total_chars,
        "next_offset": next_offset,
        "text": slice_text,
    }
