"""Local project paths and model defaults shared by the notebook, CLI and app."""

import os
from contextvars import ContextVar
from pathlib import Path
from typing import Literal

import httpx
from dotenv import dotenv_values
from openai import DefaultHttpxClient, OpenAI
from pydantic import SecretStr

from .tracing.expenses import on_response

# The editable package lives directly below the project root. Anchor these paths to
# the source file so starting Jupyter from notebooks/ cannot change their meaning.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
RESULTS_DIR = PROJECT_ROOT / "results"
OPENAI_URL = "https://api.openai.com/v1"
DEFAULT_MAX_CALLS = 50  # Per question, shared across the controller and its specialists.
# The comparison CLI can restrict all lookups to one source for the current batch.
search_key_source = ContextVar("search_key_source", default="auto")
SEARCH_PROVIDERS = ("auto", "openai", "brave", "tavily", "public")


def search_provider(value: str | None = None) -> str:
    """Prefer a Python or CLI choice, then an optional environment default."""
    name = value if value is not None else os.getenv("GAIA_SEARCH_PROVIDER") or "auto"
    name = name.strip().lower()
    if name not in SEARCH_PROVIDERS:
        raise ValueError(f"Choose a search provider from {', '.join(SEARCH_PROVIDERS)}.")
    return name


def load_config(*, prefer_project_key: bool = True) -> SecretStr | None:
    """Load settings and prefer the current project credential for local runs.

    Pass the return value to create_client. Keep the key out of the process
    environment so later cells can pick up rotations without a restart. Only
    the explicit notebook opt-out gives a pre-existing shell key priority.
    """
    key = project_key(load_settings=True)
    if not prefer_project_key and os.getenv("OPENAI_API_KEY", "").strip():
        return None
    return key


def _project_settings():
    """Keep local settings disabled on hosted deployments and in isolated workers."""
    if os.getenv("SPACE_ID") or os.getenv("PYTHON_DOTENV_DISABLED", "").lower() in {
        "1", "true", "t", "yes", "y",
    }:
        return {}
    return dotenv_values(ENV_FILE, interpolate=False)


def brave_key(source: str | None = None, *, required: bool = True) -> SecretStr | None:
    """An absent backup is fine in auto mode. Explicit Brave runs require a key."""
    return _search_key("BRAVE_SEARCH_API_KEY", source, required)


def tavily_key(source=None, *, required=True):
    """Read the search credential only when Tavily is selected."""
    return _search_key("TAVILY_SEARCH_API_KEY", source, required)


def _search_key(setting, source, required):
    if source is None:
        source = search_key_source.get()
    if source not in ("auto", "project", "process"):
        raise ValueError("Choose auto, project or process for the key source.")
    value = "" if source == "process" else (_project_settings().get(setting) or "").strip()
    if not value and source != "project":
        value = os.getenv(setting, "").strip()
    if not value and required:
        raise ValueError(f"Set {setting} for the selected credential source.")
    return SecretStr(value) if value else None


def search_credentials(provider, source=None):
    """Only materialize the explicitly selected index credential."""
    if provider == "tavily":
        return {"tavily_key": tavily_key(source)}
    return {"brave_key": brave_key(source) if provider == "brave" else None}


def project_key(*, load_settings: bool = False) -> SecretStr | None:
    """Select a fresh local credential for one client without changing the shell key.

    The notebook also needs the usual non-key settings. The comparison CLI
    requests just the key. A custom endpoint must use its own process credential.
    """
    settings = _project_settings()
    settings.pop("BRAVE_SEARCH_API_KEY", None)
    settings.pop("TAVILY_SEARCH_API_KEY", None)
    key = (settings.pop("OPENAI_API_KEY", None) or "").strip()
    destination = settings.pop("OPENAI_BASE_URL", None)
    if load_settings:
        for name, value in settings.items():
            if value is not None:
                os.environ.setdefault(name, value)
    # Check the credential's declared destination even in key-only mode.
    # A key for a custom service must never be repurposed for OpenAI.
    if any(url and url.rstrip("/") != OPENAI_URL for url in (destination, os.getenv("OPENAI_BASE_URL"))):
        return None
    return SecretStr(key) if key else None


def batch_key(source: str = "auto", *, official_only: bool = False,
              load_settings: bool = False) -> SecretStr | None:
    """Resolve once per live batch, before any worker starts.

    An explicit choice never falls back to another billing account. A custom
    process endpoint keeps its own SDK settings (None signals an implicit
    client). Isolated matched workers support only the official endpoint.
    """
    if source not in ("auto", "project", "process"):
        raise ValueError("Choose auto, project or process for the key source.")
    official = os.getenv("OPENAI_BASE_URL", OPENAI_URL).rstrip("/") == OPENAI_URL
    if official_only and not official:
        raise ValueError("The matched GPT trial requires the standard OpenAI endpoint.")
    if source != "process":
        key = project_key(load_settings=load_settings) if official or load_settings else None
        if key:
            return key
        if source == "project":
            raise ValueError("No project key is available for the standard OpenAI endpoint.")
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise ValueError("Set OPENAI_API_KEY for the selected credential source.")
    return SecretStr(key) if official else None


def model_name() -> str:
    """Read the selected model when constructing an agent, after configuration."""
    return os.getenv("OPENAI_MODEL", "gpt-5.4-mini")


def create_client(*, http_client: httpx.Client | None = None,
                  key: SecretStr | None | Literal["auto"] = "auto") -> OpenAI:
    """Use the same project-first selection for direct agents and batch runs.

    An omitted key resolves once per new client. A supplied key pins a worker
    to its batch. Explicit None preserves an intentional SDK environment or
    custom endpoint choice without consulting the project a second time.
    """
    if key == "auto":
        key = batch_key()
    http_client = http_client or DefaultHttpxClient()
    hooks = http_client.event_hooks["response"]
    if on_response not in hooks:
        hooks.append(on_response)
    options = {}
    if key is not None:
        options = dict(api_key=key.get_secret_value(), base_url=OPENAI_URL)
    return OpenAI(http_client=http_client, timeout=120, max_retries=1, **options)


MODEL_ROLES = frozenset({
    "planner", "director", "delegated_researcher", "researcher", "code_writer", "program_reviewer",
    "answer_evaluator", "final_decision", "summarizer", "research_intent", "research_rank",
    "research_reader", "research_coverage", "web_search", "read_wikipedia", "retrieve_webpage",
    "read_document", "analyze_image", "analyze_audio", "analyze_video", "read_captions",
    "read_storyboard", "frame_guide", "frame_alignment", "transcription", "state_reader",
    "classification_check", "solver_tools", "capability_planner",
})


def resolve_model_name(role: str, overrides: dict[str, str], default: str) -> str:
    """Final selection inherits the director's model unless explicitly configured."""
    if role == "final_decision":
        default = overrides.get("director", default)
    return overrides.get(role, default)


def reasoning_options(enabled: bool, effort: str = "low", *, model: str = "") -> dict[str, str]:
    """Check the selected model before dispatch. Custom endpoints keep the common options."""
    effort = effort if enabled else "none"
    supported = {"none", "low", "medium", "high"}
    if model.startswith(("gpt-5.6", "gpt-6.2-sol")):
        supported.update(("xhigh", "max"))
        if model.startswith("gpt-6.2-sol"):
            supported.remove("none")
    elif model.startswith(("gpt-5.2", "gpt-5.3", "gpt-5.4", "gpt-5.5")):
        supported.add("xhigh")
    elif model.startswith(("gpt-5-mini", "gpt-5-nano", "gpt-5-20")) or model == "gpt-5":
        supported.remove("none")
        supported.add("minimal")
    elif model.startswith(("gpt-4", "gpt-3")):
        if effort == "none":
            return {}
        supported.clear()
    if effort not in supported:
        raise ValueError(f"Unsupported reasoning effort for {model}. Available levels: {sorted(supported)}.")
    if effort == "none":
        return {"effort": "none"}
    return {"effort": effort, "summary": "auto"}


def response_limits(settings: dict, *, final: bool, images: bool = False) -> tuple[int, int]:
    """Share the initial and maximum response sizes between budgeting and dispatch."""
    if "max_output_tokens" in settings:
        limit = settings["max_output_tokens"]
        return limit, limit
    return (8192 if final else 4096), (16_384 if final or images else 8192)
