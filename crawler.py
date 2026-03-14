"""
Web crawler that fetches pages from a target URL, staying within the same domain.
Extracts visible text content and metadata from each page.

Features:
- Domain-scoped crawling (won't follow external links)
- Configurable depth and page limits
- Skips binary files, scripts, styles
- Polite delay between requests
- Handles errors gracefully without stopping the whole crawl
"""
import hashlib
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Generator, List, Set
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from config import CRAWL_DELAY, MAX_DEPTH, MAX_PAGES, TARGET_URL

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Identifies the crawler to web servers
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; QABot/1.0; "
        "Retrieval-Augmented Generation crawler)"
    )
}

# File extensions that are not useful HTML pages
EXCLUDED_EXTENSIONS = {
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    ".zip", ".tar", ".gz", ".rar", ".7z",
    ".jpg", ".jpeg", ".png", ".gif", ".svg", ".ico", ".webp",
    ".mp3", ".mp4", ".avi", ".mov", ".wav",
    ".css", ".js", ".json", ".xml", ".rss",
}

# HTML tags whose content should be stripped before extracting text
NOISE_TAGS = [
    "script", "style", "nav", "footer", "header",
    "aside", "noscript", "form", "button", "iframe",
]


@dataclass
class Page:
    """Represents a single crawled page with its extracted text."""
    url: str
    title: str
    text: str
    doc_id: str = field(init=False)

    def __post_init__(self):
        # Stable ID derived from the URL
        self.doc_id = hashlib.md5(self.url.encode()).hexdigest()


# ── Helper functions ─────────────────────────────────────────────────────────

def _same_domain(url: str, base_url: str) -> bool:
    """Return True if both URLs share the same network location."""
    return urlparse(url).netloc == urlparse(base_url).netloc


def _excluded(url: str) -> bool:
    """Return True if the URL points to a binary/non-HTML resource."""
    path = urlparse(url).path.lower()
    return any(path.endswith(ext) for ext in EXCLUDED_EXTENSIONS)


def _normalise(url: str) -> str:
    """Strip fragment identifiers and trailing slashes for deduplication."""
    return url.split("#")[0].rstrip("/")


def _extract_text(soup: BeautifulSoup) -> str:
    """
    Remove navigation / boilerplate elements and return visible page text
    with normalised whitespace.
    """
    for tag in soup(NOISE_TAGS):
        tag.decompose()
    raw = soup.get_text(separator=" ", strip=True)
    return re.sub(r"\s+", " ", raw).strip()


# ── Main crawler ─────────────────────────────────────────────────────────────

def crawl(
    start_url: str = TARGET_URL,
    max_pages: int = MAX_PAGES,
    max_depth: int = MAX_DEPTH,
) -> List[Page]:
    """
    Crawl pages starting from *start_url* using a BFS strategy.

    Stays within the same domain, respects depth and page limits, and
    yields :class:`Page` objects for each successfully processed page.

    Args:
        start_url:  The URL to start crawling from.
        max_pages:  Maximum number of pages to collect.
        max_depth:  Maximum link-depth from the start URL.

    Returns:
        A list of :class:`Page` objects.
    """
    visited: Set[str] = set()
    # BFS queue: (url, depth)
    queue: List[tuple] = [(_normalise(start_url), 0)]
    pages: List[Page] = []

    session = requests.Session()
    session.headers.update(HEADERS)

    while queue and len(pages) < max_pages:
        url, depth = queue.pop(0)

        if not url or url in visited or _excluded(url):
            continue

        visited.add(url)

        try:
            logger.info(
                "[%d/%d] depth=%d  %s",
                len(pages) + 1, max_pages, depth, url,
            )
            resp = session.get(url, timeout=10, allow_redirects=True)
            resp.raise_for_status()

            content_type = resp.headers.get("Content-Type", "")
            if "text/html" not in content_type:
                logger.debug("Skipping non-HTML content: %s", url)
                continue

            soup = BeautifulSoup(resp.text, "lxml")
            title = (
                soup.title.string.strip()
                if soup.title and soup.title.string
                else url
            )
            text = _extract_text(soup)

            if len(text) < 100:
                logger.debug("Skipping thin page (<100 chars): %s", url)
                continue

            pages.append(Page(url=url, title=title, text=text))

            # Only discover new links if we have not hit the depth limit
            if depth < max_depth:
                for a_tag in soup.find_all("a", href=True):
                    candidate = _normalise(urljoin(url, a_tag["href"]))
                    if (
                        candidate not in visited
                        and candidate.startswith("http")
                        and _same_domain(candidate, start_url)
                        and not _excluded(candidate)
                    ):
                        queue.append((candidate, depth + 1))

            time.sleep(CRAWL_DELAY)

        except requests.RequestException as exc:
            logger.warning("Request failed for %s: %s", url, exc)
        except Exception as exc:
            logger.warning("Error processing %s: %s", url, exc)

    logger.info("Crawl finished. Collected %d pages.", len(pages))
    return pages
