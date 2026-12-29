"""Screen hosted web searches before a response can enter either graph."""

from .integrity import check_query, check_search

# Request the consulted sources as well as the citations in the displayed text.
SEARCH_SOURCES = "web_search_call.action.sources"


def checked_citations(text: str, blocks: list[dict]) -> tuple[list[str], list[str]]:
    """Validate a whole model turn. Keep citations distinct from consulted pages.

    The SDK nests text blocks inside messages. LangChain flattens those messages.
    A source used in an intermediate search can influence the answer even when
    the model omits it from the final citations.
    """
    consulted, citations = [], []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "web_search_call":
            action = block.get("action") or {}
            if action.get("query"):
                check_query(action["query"])
            for query in action.get("queries") or []:
                check_query(query)
            if action.get("url"):
                consulted.append(action["url"])
            consulted.extend(s["url"] for s in action.get("sources") or [] if s.get("url"))
        parts = block["content"] if block.get("type") == "message" else [block]
        for part in parts:
            for note in part.get("annotations") or []:
                if note.get("type") == "url_citation":
                    check_search(note.get("title") or "")
                    citations.append(note["url"])
    check_search(text, consulted + citations)
    return list(dict.fromkeys(citations)), list(dict.fromkeys(consulted))
