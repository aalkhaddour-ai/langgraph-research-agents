"""Assemble the LangGraph agent and convert final replies into course predictions."""

from contextvars import ContextVar
from functools import cache, partial

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError
from openai import OpenAI

from ... import config
from ...benchmark.attachments import attachment_input
from ...benchmark.course import Task
from ...config import create_client, model_name, reasoning_options
from ...memory import EvidenceStore
from ...models import Models
from ..contracts import Prediction, extract_answer
from .graph import build_basic_agent_graph, build_page_graph
from .assistant import assistant
from .page_reader import find_fact, read_pages
from .prompts import INSTRUCTIONS
from ...prompts.page_reader import READER_INSTRUCTIONS
from ...tools.search import search_tool
from ...tools.webpage import retrieve_webpage
from ...tracing.graph import run_graph


def prediction_from(messages: list) -> Prediction:
    """Keep distinct source links from searches, page checks and the final reply."""
    reply = messages[-1]
    urls = []
    for message in messages:
        if isinstance(message, ToolMessage) and message.artifact:
            links = message.artifact
            urls.extend([links] if isinstance(links, str) else links)
    urls.extend(
        note["url"]
        for block in reply.content if isinstance(block, dict)
        for note in block.get("annotations", []) if note.get("type") == "url_citation"
    )
    return Prediction(extract_answer(reply.text), tuple(dict.fromkeys(urls)))


class BasicAgent:
    """Share one model client across the assistant, isolated search and page reader."""

    def __init__(
        self,
        client: OpenAI | None = None,
        *,
        instructions: str = INSTRUCTIONS,
        native_reasoning: bool = False,
        reasoning_effort: str = "low",
        trace: bool = False,
        search_provider: str | None = None,
    ):
        """Native reasoning changes the model request. Tracing only changes the display."""
        self.client = client or create_client()
        self.model_name = model_name()
        self.native_reasoning = native_reasoning
        self.reasoning = reasoning_options(native_reasoning, reasoning_effort, model=self.model_name)
        self.trace = trace
        chat = ChatOpenAI(
            model=self.model_name,
            api_key=self.client.api_key,
            client=self.client.chat.completions,
            root_client=self.client,
            use_responses_api=True,
            output_version="responses/v1",
            reasoning=self.reasoning,
            store=False,
        )
        # The reader gets a fresh conversation, no search or tools, and no answer key.
        self.reader = chat.bind(instructions=READER_INSTRUCTIONS)
        # Only the search specialist can run hosted search. Its raw response stays
        # outside this conversation even when the entire search must be discarded.
        self.search_provider = config.search_provider(search_provider)
        self.search_events = []
        self._research = ContextVar("basic_research", default=None)
        self.web_search = search_tool(self.client, self.model_name, native_reasoning,
                                      search_provider=self.search_provider,
                                      context=self._research.get, trace=trace)
        self.model = chat.bind_tools([retrieve_webpage, self.web_search], instructions=instructions)

        # Bind dependencies once. Every graph node then takes just the current state.
        self.find_fact = partial(find_fact, reader=self.reader, trace=trace)
        self.page_graph = build_page_graph(self.find_fact)
        self.assistant = partial(assistant, model=self.model)
        self.read_pages = partial(read_pages, ask_page=self.ask_page, web_search=self.web_search)
        self.graph = build_basic_agent_graph(self.assistant, self.read_pages)

    def ask_page(self, url: str, query: str) -> str:
        """Read a specific page directly, without a planning or web search call."""
        result = self.page_graph.invoke({"url": url, "query": query})
        return result["fact"]

    def __call__(self, task: Task) -> Prediction:
        """Solve one course question. Limit graph steps if the model repeats a tool."""
        events = self.search_events = []
        content = [{"type": "input_text", "text": task.question}]
        if task.file_name:
            content.append(attachment_input(task, self.client))

        initial = {"messages": [HumanMessage(content=content)]}

        @cache
        def session():
            """Share one budget and one store within this task, only if it needs search."""
            from ..research import WebResearch

            models = Models(self.client, self.model_name, {}, self.native_reasoning,
                            max_calls=config.DEFAULT_MAX_CALLS, timeout=300)
            models.reasoning = self.reasoning.copy()
            models.search_question = task.question
            models.search_provider = self.search_provider
            models.search_events = events
            return WebResearch(models, EvidenceStore(), task.question)

        # The context follows graph nodes, even when two tasks reuse the same agent.
        token = self._research.set(session)
        try:
            messages = run_graph(
                self.graph, initial, trace=self.trace, expect_summary=self.native_reasoning
            )
        except GraphRecursionError as exc:
            raise ValueError("The agent reached the step limit without an answer.") from exc
        finally:
            self._research.reset(token)
        return prediction_from(messages)
