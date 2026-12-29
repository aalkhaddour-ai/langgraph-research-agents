"""Merge screened search lists without treating retrieval order as evidence."""

from dataclasses import dataclass
from math import fsum
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Hit:
    """One result at its original 1-based position, before provider filtering."""

    title: str
    url: str
    excerpt: str
    provider: str
    rank: int


def fuse(batches: list[list[Hit]], limit: int = 12) -> list[dict]:
    """Reciprocal rank fusion across query/provider lists, with auditable positions.

    Each list contributes at most once per document. Preserve paths and query
    strings (e.g. revision IDs). Fragment aliases refer to the same download.
    The constant 60 dampens small rank changes. A downstream model separately
    judges which sources can establish the requested facts.
    """
    groups = {}
    for query, hits in enumerate(batches, 1):
        for hit in hits:
            parts = urlsplit(hit.url)
            url = parts._replace(netloc=parts.netloc.lower(), fragment="").geturl()
            ranks = groups.setdefault(url, {})
            key = (query, hit.provider)
            if key not in ranks or hit.rank < ranks[key].rank:
                ranks[key] = hit

    candidates = []
    for url, hits in groups.items():
        # Keep the title and excerpt from the same observation.
        best = min(hits.values(), key=lambda h: (not h.excerpt, h.rank))
        ranks = [dict(query=q, provider=p, rank=h.rank) for (q, p), h in hits.items()]
        score = fsum(1 / (60 + h.rank) for h in hits.values())
        candidates.append(dict(title=best.title, url=url, excerpt=best.excerpt, rrf=score, ranks=ranks))
    # Python's stable sort breaks ties in submitted query order, never completion order.
    return sorted(candidates, key=lambda row: -row["rrf"])[:max(0, limit)]
