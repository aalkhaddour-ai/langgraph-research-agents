"""The main loop uses LangGraph's MessagesState. The page graph needs four fields."""

from typing import NotRequired, TypedDict


class PageState(TypedDict):
    """Start with a URL and query. The downloader adds text, then the reader adds a fact."""

    url: str
    query: str
    text: NotRequired[str]
    fact: NotRequired[str]
