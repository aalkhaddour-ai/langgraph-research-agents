"""Route one typed tool request to a specialist without forwarding its history."""

import ast
import json
import mimetypes
from time import monotonic
from datetime import datetime, timezone
from functools import partial
from pathlib import PurePosixPath
from urllib.parse import urldefrag

from openai import APIStatusError, AuthenticationError

from ..benchmark.integrity import check_query, check_search, check_source
from ..memory import EvidenceStore, OperationResult
from ..memory.working_memory import WorkingMemory
from ..memory.authority import check_caller_url, delegated_sources, excluded_urls, restrict_urls
from ..memory.citations import reader_spans
from ..models import Models
from .measurement_support import measurement_support
from .calculator import calculate
from .capabilities import TASK_WORKSPACE_ROLES, CapabilityRegistry, operation_candidate
from .captions import LANGUAGE, caption_url, read_captions
from .contracts import (
    ENVIRONMENT_TOOLS, NextStep, PlanningDocumentRead, ResearchStep, ToolResult, WorkspaceStep, operation_role,
)
from .documents import OFFICE, TABLES, analyze_spreadsheet, file_suffix, read_document, unit_inventory
from .failures import RESOURCE_ERRORS, ToolFailure, describe, operation_keys, source_key, video_window
from .frame_data import collect_frames
from .frame_identity import identify_frames
from .media import analyze_audio, analyze_image
from .metadata import inspect_metadata, publisher_context
from .python_executor import execute_python
from .rate_limits import PER_MINUTE
from .retrieval import MAX_ATTEMPTS, retrieve
from .storage import READ_BYTES, store_tools, transform
from .storyboard import read_storyboard
from .tracks import acquire_tracks
from .video import VideoProgress, analyze_video, inspection_limits
from .webpage import PAGE_TYPES, extract_page_text, page_text, related_links, select_passages
from .wikipedia import _article, read_wikipedia


def _page_key(url: str):
    """Compare actual resource URLs, allowing equivalent article title spellings."""
    key = source_key(url)
    if ".wikipedia.org/wiki/" in key:
        try:
            return _article(key)
        except ValueError:
            pass  # Links to other resources need an exact URL match.
    return key


def _check_page_format(file):
    """Keep a failed page read actionable without echoing untrusted header values."""
    kind = file.mime.partition(";")[0].strip().lower()
    if kind in PAGE_TYPES:
        return
    category = kind.partition("/")[0]
    reader = {"video": "analyze_video", "audio": "analyze_audio", "image": "analyze_image",
              "text": "read_document"}.get(category, "read_file")
    suffix = file_suffix(file.name, kind)
    if kind == "application/pdf" or suffix in OFFICE:
        reader = "read_document"
    if kind == "text/csv" or suffix in TABLES:
        reader = "analyze_spreadsheet"
    label = kind if kind in mimetypes.types_map.values() else "non-page file"
    raise ToolFailure(
        "format_mismatch", f"Cached {file.id} ({label}). The page reader could not inspect its contents. "
        f"Reuse that file ID with {reader} for content or inspect_metadata for properties.",
        capabilities=(reader, "inspect_metadata"), available_artifact_id=file.id,
    )


class Toolbox:
    """All resource acquisition, including specialist calls, shares one file store."""

    def __init__(self, store: EvidenceStore, models: Models, allow_code: bool, *, question=""):
        self.store = store
        self.models = models
        self.allow_code = allow_code
        self.script_id = None
        self.selection_request = None  # The planner can request the complete units of one source.
        self.disabled_features = frozenset()
        self.environment = None  # The controller binds its task-local workspace on demand.
        self.trace = False
        # Tell the planner what is enforced. Only the transport owns the clock.
        self.read_limits = dict(requests_per_minute=PER_MINUTE, automatic_retries=MAX_ATTEMPTS - 1)
        self.storage = store_tools(store)
        self.capabilities = CapabilityRegistry(self)
        self.tried = {}  # One question only, shared with the delegated researcher.
        self.by_source = {}
        self._compact_inputs: set[str] = set()  # Supplied documents whose complete extract fits one preview.
        self._source_spans = None
        self.question = question
        self.excluded_urls = excluded_urls(question)
        # Resolve authority once from the original question and caller catalog.
        # Neither an observation nor a generated action can add another source.
        inputs = [item for group in store.inputs_by_id.values() for item in group]
        self.task_instruction_sources = frozenset(delegated_sources(question, inputs, require_resolved=True))
        self.page = None  # The first plan fixes the requested scope.
        self.method = None  # A solver needs the observed state before it can apply any rules.
        self.frame_task = None  # Plan-level default for replayed measurement plans only.
        self.calculations = []  # Audit programs locally without making code a source of facts.
        self.research = None
        self.research_plan = {}
        self.searches = []  # Safe query history stays outside the review snapshot.
        self.video_views = set()  # Shared by the director and delegated researcher for this task.
        self.video_pending = {}  # One resumable reading per source and requested window.
        self.video_guide = []  # Candidate features for the active measurement only.

    def related_ids(self, source: str) -> set[str]:
        """Only share observations for the delegated resource or explicitly named ID."""
        return {source, *self.by_source.get(source_key(source), ())}

    def _check_repeat(self, key, resource=None):
        """Point back to the original observation without treating a repeat as evidence."""
        previous = self.tried.get(key) or self.tried.get(resource)
        if previous:
            raise ToolFailure("duplicate", f"Already tried in {previous}. Change the approach.")

    def _check_reader(self, action, file, audio=None):
        """Match a URL and file ID only after the store confirms the exact input version."""
        resolved = action.model_copy(update={"source": file.id})
        self.reader_key = (operation_keys(resolved)[0], audio.id if audio else None)
        self._check_repeat(self.reader_key)

    def run(self, action: ResearchStep | NextStep, memory: WorkingMemory) -> OperationResult:
        """Authorize one action and explicitly return its evidence or recovery record."""
        started = monotonic()
        calls = getattr(self.models, "calls", None)
        retries = getattr(self.models, "tool_retries", None)
        previous_retries = len(retries) if isinstance(retries, list) else 0
        assignment = getattr(action, "assignment", None)

        def record(text, **details):
            return memory.recorder.record(
                action.action, text, source=action.source, subgoal_id=getattr(assignment, "subgoal_id", None),
                requested_task=action.text if action.action != "execute_python" and not details.get("error") else "",
                started=started, model_requests=self.models.calls - calls if isinstance(calls, int) else 0,
                retries=len(retries) - previous_retries if isinstance(retries, list) else 0, **details,
            )

        if action.action == "analyze_spreadsheet" and action.text:
            action = action.model_copy(update={"text": ""})
        key = resource = None
        self.video_resume = False
        self.reader_key = None
        self.inventory = None
        self._source_spans = None
        # A delegate, a supplied script or a legacy bundle runs separately.
        # None can inspect, reset or invalidate the controller's workspace.
        direct = action.action == "execute_python" and bool(action.text.strip()) and not action.package
        shared = (self.allow_code and self.environment is not None and isinstance(action, (WorkspaceStep, NextStep))
                  and operation_role(type(action)) in TASK_WORKSPACE_ROLES
                  and (direct or action.action in ENVIRONMENT_TOOLS))
        try:
            capability = self.capabilities.authorize(action)
            # Screen old file IDs and their ancestors before any reader or code runs.
            source = action.source
            if (source and ":" not in source and source != "question" and not source.startswith("file_")
                    and action.action not in {"get_evidence", "troubleshoot", "read_wikipedia"}):
                # A label must identify one authorized artifact, even for the first input.
                if any(source in (file.name, PurePosixPath(file.name).name) for file in self.store.list_artifacts()):
                    source = self.store.resolve_name(source)
                    action = action.model_copy(update={"source": source})
            if source.startswith("file_"):
                if self.store.source_kind(source) == "internal":
                    raise ToolFailure("invalid_input", "Use get_evidence with the observation ID.")
                source = self.store.origin(source).source or ""
            if source.lower().startswith(("http:", "https:")):
                check_source(source)
                check_caller_url(source, self.excluded_urls)
            key, resource = operation_keys(action)
            if action.action in ENVIRONMENT_TOOLS:
                # Inspection reflects live files. Failed installs are deduplicated
                # by requirement set until the workspace changes.
                if not shared:
                    raise ToolFailure("disabled", "Workspace management is disabled for this request.")
                key = None
                if action.action == "install_packages":
                    key = (action.action, self.environment.generation, tuple(sorted(action.packages or [])))
                resource = None
            # Rebinding an authorized local ID can bring an omitted input into a
            # later Python run. It never makes a new request or advances progress.
            rebind = action.action == "acquire_resource" and action.source.startswith("file_")
            if not rebind:
                self._check_repeat(self.environment.snippet_key(key) if direct and shared else key, resource)
            if action.action == "web_search":
                check_query(action.text)
                self.searches.append(action.text[:300])
            self.video_passes = []  # Only this tool call contributes to its provenance.
            self.video_frames = []
            proposal = ""
            findings = None
            # Only mark an operation as tried after its bounded transport retries.
            # Never rerun a program or look through local memory as a network retry.
            if action.action in ENVIRONMENT_TOOLS:
                setup = self.environment.manage(action)
                text, files, urls = json.dumps(setup), [], []
            elif action.action == "calculate":
                text, files, urls = calculate(action.text), [], []
            elif action.action == "execute_python":
                text, files, urls = self._python(action.source, action.text, action.package,
                                                 self.environment if shared else None)
            elif action.action == "web_search" and self.question:
                # The research graph retries individual reads, never an entire batch.
                text, files, urls, proposal, findings = self._research(action, memory)
            elif action.action in ("list_artifacts", "get_evidence", "search_evidence"):
                text, files, urls = capability.handler(action, memory)
            else:
                with restrict_urls(self.excluded_urls):
                    text, files, urls = retrieve(action.action, lambda: capability.handler(action, memory),
                                                 models=self.models, trace=self.trace)
            try:
                result = ToolResult(text=text, files=files, urls=urls)
            except ValueError:
                raise ToolFailure("invalid_output", "Reader returned malformed evidence.") from None
            text, files, urls = result.text, result.files, result.urls
            provenance = self._provenance(action, files, memory, urls)
            if self._source_spans is not None:
                provenance.update(reader_generated=True, source_spans=self._source_spans)
            if action.action == "install_packages" and setup["installed"]:
                provenance["installed_packages"] = setup["installed"]
            if self.inventory:
                provenance["inventory"] = self.inventory
            if proposal:
                # Only the non-evidence search summary carries a proposed answer.
                provenance["proposal"] = proposal
            coverage, uncertainty = {}, ""
            if self.video_passes:
                provenance["video_passes"] = self.video_passes
                if self.video_frames:
                    provenance["frames"] = self.video_frames
                if self.video_resume:
                    provenance["resumable"] = True
                if self.video_passes[-1]["provisional"]:
                    provenance["provisional"] = True
                if self.video_passes[-1]["required_view"] == "measurement":
                    # Code execution must stay outside the retryable retrieval operation.
                    check_search(text, urls)
                    text += self._measure(provenance, self._measurement_brief(action), action.text)
                coverage, uncertainty = inspection_limits(provenance)
            if source.lower().startswith(("http:", "https:")) and not urls and files:
                urls = [source]
            check_search(text, urls)
            item = record(text, files=files, urls=urls, provenance=provenance, findings=findings,
                          coverage=coverage, uncertainty=uncertainty,
                          guidance=action.action in (*ENVIRONMENT_TOOLS, "troubleshoot") or findings is not None)
            item = memory.recorder.assign_candidate(item, operation_candidate(action, item))
            for ref in item.observation_ids if findings else ():
                page = memory.get_observation(ref)
                for alias in (source_key(page.urls[0]), page.files[0]):
                    self.by_source.setdefault(alias, set()).add(ref)
                if self.trace:
                    print(f"{ref} → {page.text[:300]}", flush=True)
        except AuthenticationError:
            raise  # A bad API key needs configuration, not further model calls.
        except (ValueError, OSError, APIStatusError) as exc:
            failure = describe(exc)
            if shared and failure.code in ("timeout", "size_limit", "sandbox_unavailable"):
                self.environment.reset()
            report = failure.report()
            # Keep the failed choice visible to the next planner, without copying
            # user URLs, code, queries or raw provider diagnostics into its context.
            if resource and resource.variant and resource.kind != "read_wikipedia" and (
                resource.kind != "read_captions" or LANGUAGE.fullmatch(resource.variant)
            ):
                report["variant"] = resource.variant
            if action.action == "analyze_video" and action.video:
                report["window"] = action.video.model_dump(exclude_none=True)
            # Only a trusted reader can attach a stored result. Never discover
            # IDs by parsing error messages or treat the receipt as a reading.
            files = ()
            if failure.available_artifact_id:
                cached = self.store.get(failure.available_artifact_id)
                files = (cached.id,)
                report["available_artifact_id"] = cached.id
            item = record(str(failure), error=report, files=files)
            if resource and resource.source and failure.code in RESOURCE_ERRORS and action.action != "execute_python":
                self.tried.setdefault(resource, item.id)
        # A catalog or memory lookup can change as new evidence arrives.
        if key and not self.video_resume and action.action not in ("list_artifacts", "search_evidence"):
            if direct and shared:
                # Block an immediate repeat in the resulting workspace, even after failure.
                key = self.environment.snippet_key(key)
            # Only completed readings transfer across aliases. Keep failures
            # on their original request and never chain duplicate error IDs.
            if item.error and item.error.get("code") == "duplicate":
                # A planning request can name an alias of a completed reader.
                # Remember that alias too so recovery can choose another input.
                self.tried.setdefault(key, item.id)
            if self.reader_key and (not item.failed or self.reader_key in self.tried):
                key = self.reader_key
            self.tried.setdefault(key, item.id)
        if action.action == "execute_python":
            self.calculations.append(dict(observation=item.id, input=action.source, code=action.text,
                                          package=action.package, failed=item.failed))
        if resource and resource.source and (item.files or item.evidence or item.failed):
            self.by_source.setdefault(resource.source, set()).add(item.id)
            if action.action == "read_wikipedia":
                # The delegate may reuse the original spelling, including a tracking suffix.
                self.by_source.setdefault(source_key(action.source), set()).add(item.id)
            if self.reader_key and len(item.files) == 1:
                self.by_source.setdefault(item.files[0], set()).add(item.id)
        # A timeout establishes nothing about stdout. Preserve the failure
        # and expose the source separately for a possible deductive proof.
        if (action.action == "execute_python" and self.script_id and action.source == self.script_id
                and not action.text and item.failed and item.error.get("code") == "timeout"):
            self.run(ResearchStep(action="read_file", source=self.script_id, text="", offset=0, video=None), memory)
        if self.trace:
            self._trace_result(action, item)
        return item

    def _trace_result(self, action, item: OperationResult) -> None:
        """Show the same tool-level diagnostics whichever agent requested the work."""
        if action.video and action.video.comparison:
            print(f"Comparison → {action.video.comparison}", flush=True)
        passes = item.provenance.get("video_passes", [])
        for view in passes:
            print(f"Video → {view['strategy']} · {view['detail']} · "
                  f"{view['start']:.3f}–{view['end']:.3f}s · {view['sampled']} of "
                  f"{view['decoded']} frames in {view['images']} images · "
                  f"largest gap {view['max_gap']:.3f}s · {view['required_view']}"
                  + (f" · {view['batches']} batches" if "batches" in view else "")
                  + (" · provisional" if view["provisional"] else ""), flush=True)
        if (item.tool == "web_search" and action.text.strip() and self.searches
                and self.searches[-1] == action.text[:300]):
            print(f"Search → {self.searches[-1]}", flush=True)
        label = f"{item.tool} [{item.error['code']}]" if item.error else item.tool
        # A reader's findings often follow a lengthy description of sample coverage.
        text = item.text
        preview = text if passes or len(text) <= 400 else text[:150] + " … " + text[-240:]
        print(f"{item.id} → {label} {preview}", flush=True)

    def _research(self, action, memory):
        """Keep semantic ranks and proposed next steps out of the reviewer's evidence."""
        from ..agents.research import WebResearch

        if self.research is None:
            self.research = WebResearch(self.models, self.store, self.question)
        result = self.research.run(action.text, plan=self.research_plan, trace=self.trace)
        findings = []
        for page in result.pages:
            read = ResearchStep(action="retrieve_webpage", source=page.url, text="", offset=0, video=None)
            files, urls = [page.file_id], [page.url]
            check_search(page.text, urls)
            provenance = self._provenance(read, files, memory, urls, discovered=True)
            provenance["source_spans"] = list(page.source_spans)
            if page.publisher_quote:
                provenance["publisher_quote"] = page.publisher_quote
            findings.append(dict(tool=read.action, text=page.text, files=files, urls=urls, provenance=provenance))
        return result.summary, [], result.links, result.candidate, findings

    def _measurement_brief(self, action):
        """A tool call's measurement settings never become the default for later calls."""
        request = getattr(action, "measurement", None)
        return request.model_dump() if request else self.frame_task

    def _measure(self, provenance, brief, requested_task):
        """Only complete, identified observations may become Python inputs."""
        from ..agents.code.measure import compute_frames

        if provenance.get("provisional"):
            suffix = " Repeat this request to resume." if provenance.get("resumable") else ""
            return " Incomplete rows. No aggregate computed." + suffix
        if not self.allow_code:
            provenance["provisional"] = True
            return " Python disabled. No aggregate computed."
        frames, proof = identify_frames(self.models, brief, self.video_frames,
                                        guide=self.video_guide)
        provenance["identification"] = proof
        if proof.get("error"):
            provenance["provisional"] = True
            return f" Identification incomplete ({proof['error']}). No aggregate computed."
        provenance["frames"] = frames
        if self.trace:
            print(f"Identification → {len(proof['features'])} descriptions · "
                  f"{len(proof['examples'])} example timestamps · {len(proof['groups'])} groups", flush=True)
        result = compute_frames(self.models, requested_task or brief["aggregate"], brief, frames)
        provenance["measurement"] = dict(brief=brief, **result)
        if result["error"]:
            provenance["provisional"] = True
            return " " + result["error"]
        if support := measurement_support(provenance):
            provenance["result_support"] = support
        if self.trace:
            print(f"Frame program → reviewed · {len(result['values'])} measurements · {result['answer']}",
                  flush=True)
        return (f" Computed result over sampled instants: {result['answer']}. "
                "The calculation used confirmed observations only. Uncertain observations were excluded.")

    def _instruction_source(self, action, file):
        """Bind permission to the specific input or original URL, never a link or derivative."""
        if file.id in self.task_instruction_sources:
            return file.id
        if not file.source or file.parent_id:
            return None
        # The HTTP loader removes fragments. Keep the requested locator in the audit.
        location = action.source if action.source.startswith(("https://", "http://")) else file.source
        if location in self.task_instruction_sources and urldefrag(location).url == file.source:
            return location
        return None

    def _task_document(self, action, file):
        """Keep task text intact. A planning inspection alone grants no authority."""
        return isinstance(action, PlanningDocumentRead) or (
            action.action in {"read_document", "retrieve_webpage"} and self._instruction_source(action, file) is not None)

    def _provenance(self, action, files, memory, urls, *, discovered=False) -> dict:
        """Record facts the tool can establish independently of the reader's response."""
        if action.action == "execute_python" and action.text.strip():
            # Supplying a file to a snippet does not prove that the snippet
            # opened it. The audited program path records actual opened files.
            return dict(scope="workspace_output")
        if action.action == "calculate":
            # The controller already reconciled the target and any delegation.
            # Retain that effective scope without copying the task into every receipt.
            assignment = getattr(action, "assignment", None)
            return dict(scope="calculation", expression=action.text.strip(),
                        assignment_scope=assignment.scope if assignment else "research")
        if action.action == "get_evidence":
            ref, separator, selection = action.source.partition("/")
            prior = memory.get(ref)
            if separator:
                return dict(excerpt_of=prior.id, character_offset=action.offset, frame_selection=selection,
                            reader_generated=True, provisional=bool(prior.provenance.get("provisional")))
            return dict(prior.provenance, excerpt_of=prior.id, character_offset=action.offset)
        if action.action in ("list_artifacts", "search_evidence"):
            return dict(scope="catalog")
        if action.action in ("web_search", "troubleshoot"):
            return dict(scope="search", retrieved_at=datetime.now(timezone.utc).isoformat())
        if not files:
            return {}
        root = self.store.origin(files[0])
        # A short digest groups byte-identical copies from different URLs for review.
        info = dict(origin_id=root.id, content_id=root.digest[:16], retrieved_at=root.retrieved_at)
        if action.action == "acquire_resource":
            info["scope"] = "receipt"
        elif action.action in ("inspect_file", "inspect_metadata"):
            info["scope"] = "properties"
        if self.page and self.page.url:
            # A requested URL can identify media or a document. Match an actual
            # reader's origin, including its canonical public URL for stored tracks.
            # A cached file ID, a link in search or a different revision cannot suffice.
            readers = {"read_wikipedia", "retrieve_webpage", "read_file", "read_document", "analyze_spreadsheet",
                       "analyze_image", "analyze_video", "analyze_audio", "inspect_metadata",
                       "read_storyboard", "read_captions"}
            if action.action in readers:
                origins = [root.source or ""] if action.action == "read_wikipedia" else [root.source or "", *urls]
                info["requested_page"] = (
                    any(_page_key(url) == _page_key(self.page.url) for url in origins)
                    and self.page.as_of == action.as_of
                    and (not self.page.as_of or action.action == "read_wikipedia")
                )
        if discovered:
            # Search findings are interpretations, even when the URL is also the assignment.
            info["discovered_by"] = "web_search"
        elif not self.inventory and action.action in {
                "read_document", "retrieve_webpage", "read_file", "analyze_spreadsheet"}:
            file = self.store.get(files[0])
            if action.action == "read_file":
                info["byte_offset"] = action.offset
                info["whole_file"] = action.offset == 0 and file.size <= READ_BYTES
                if not info["whole_file"]:
                    return info
            source = self._instruction_source(action, file)
            if source:
                info["task_instruction_source"] = source
            if (self._task_document(action, file) or (source and action.action == "analyze_spreadsheet")
                    or (action.action == "read_document" and file.id in self._compact_inputs)):
                info["extracted_text"] = True
        if action.action == "analyze_video" and action.video:
            info["requested_window"] = action.video.model_dump(exclude_none=True)
        return info

    def _dispatch(self, action: ResearchStep, memory: WorkingMemory):
        """Return the finding, file references and original public locations."""
        tool, source, query = action.action, action.source, action.text
        if tool == "web_search":
            answer, urls = self.models.search(query)
            if not urls:
                raise ToolFailure("no_results", "No source found. Change scope or consult a primary record.")
            return answer, [], urls
        if tool == "read_wikipedia":
            answer, file, link = read_wikipedia(self.store, source, query, partial(self._text_reader, tool),
                                                as_of=action.as_of)
            return answer, [file.id], [link]
        if tool == "troubleshoot":
            # Only known tool and error codes leave the graph. Never send the task,
            # raw error, user URL, file name or a proposed shell command.
            failed = memory.get(source)
            if not failed.error or failed.error["code"] in ("source_blocked", "duplicate"):
                raise ToolFailure("invalid_request", "Select an original technical failure ID.")
            advice, urls = self.models.troubleshoot(failed.tool, failed.error["code"])
            return advice, [], urls
        if tool == "search_evidence":
            keyword = query.casefold()
            matches = memory.search(query)
            files = [f.summary() for f in self.store.list_artifacts()
                     if keyword in (f.name + " " + (f.source or "")).casefold()]
            return json.dumps(dict(observations=matches, files=files)), [], []
        if tool == "get_evidence":
            ref, separator, selection = source.partition("/")
            item = memory.get(ref)
            if not item.evidence:
                raise ValueError("That operation did not produce task evidence.")
            if separator:
                readings = memory.frames(ref, None if selection == "frames" else selection)
                if not readings:
                    raise ValueError("No matching frames in this observation.")
                text = "\n".join(json.dumps(row, ensure_ascii=False) for row in readings)
                if not 0 <= action.offset < len(text):
                    raise ValueError("Offset is outside the frame records.")
                return text[action.offset:action.offset + 2000], item.files, item.urls
            return memory.excerpt(source, action.offset), item.files, item.urls
        if tool == "list_artifacts":
            return self.storage[tool].invoke({"parent_id": source}), [], []
        if tool == "read_captions":
            answer, file = read_captions(self.store, source, query, partial(self._text_reader, tool),
                                         language=action.language)
            return answer, [file.id], [caption_url(file)]
        if tool == "read_storyboard":
            answer, file = read_storyboard(self.store, source, query, partial(self.models.ask, tool))
            return answer, [file.id], [file.source]
        if tool in ("analyze_video", "analyze_audio"):
            return self._media(action, memory)
        if tool == "inspect_metadata":
            facts, file = inspect_metadata(self.store, source)
            urls = [facts["url"]] if facts.get("url") else []
            return json.dumps(facts, ensure_ascii=False), [file.id], urls
        # Readers work equally well on a new URL, cached URL or an existing file ID.
        file = self.store.acquire(source)
        if tool not in ("acquire_resource", "inspect_file", "read_file"):
            self._check_reader(action, file)
        urls = [file.source] if file.source and file.source.startswith(("http:", "https:")) else []
        if urls and action.source in self.task_instruction_sources and urldefrag(action.source).url == file.source:
            urls = [action.source]
        if (self.selection_request and tool in {"read_document", "analyze_spreadsheet"}
                and self.selection_request[0] in {file.id, file.source} and not isinstance(action, PlanningDocumentRead)):
            unit = self.selection_request[1]
            text = unit_inventory(self.store, file, unit)
            self.inventory = dict(unit=unit, items=list(json.loads(text)))
        elif self._task_document(action, file):
            # Direct extraction preserves the question and formatting requirements.
            # Ordinary research pages still go through the isolated evidence reader.
            if tool == "retrieve_webpage":
                _check_page_format(file)
                text = page_text(self.store.read(file.id), file.mime)
            else:
                text = read_document(self.store, file, query, lambda question, material, images: material)
        elif tool == "acquire_resource":
            text = json.dumps(file.summary())
        elif tool == "analyze_spreadsheet":
            text = analyze_spreadsheet(self.store, file)
        elif tool in ("inspect_file", "read_file"):
            args = {"file_id": file.id}
            if tool == "read_file":
                args["offset"] = action.offset
            text = self.storage[tool].invoke(args)
        else:
            text = self._read(tool, file, query)
        return text, [file.id], urls

    def _media(self, action, memory):
        """Resolve only the tracks requested by this operation. Reuse earlier downloads."""
        options = action.video.model_dump(exclude_none=True) if action.video else {}
        tool = action.action
        mode = "audio" if tool == "analyze_audio" else options.get("mode", "visual")
        file, audio = acquire_tracks(self.store, action.source, mode)
        self._check_reader(action, file, audio)
        if tool == "analyze_video":
            # URL aliases and file IDs resolve to the same recording. A new
            # window or comparison must never inherit an unrelated inventory.
            measure = self._measurement_brief(action) if mode != "audio" else None
            key = (file.id, audio.id if audio else None, mode, *video_window(action.video),
                   tuple((measure or {}).items()))
            query = (json.dumps({k: measure[k] for k in ("unit", "grouping")}, ensure_ascii=False)
                     if measure else action.text)
            progress = self.video_pending.pop(key, None) or VideoProgress(query)
            options.update(passes=self.video_passes, visited=self.video_views, progress=progress)
            if measure:
                previous = next((e.provenance for e in reversed(memory.get_observations(source=file.id))
                                 if e.tool == "analyze_video" and e.evidence and file.id in e.files
                                 and e.provenance.get("measurement", {}).get("brief") == measure), None)
                text = collect_frames(self.store, file, self.models, measure, previous=previous, frames=self.video_frames,
                                      excerpt=publisher_context(self.store, file), audio_artifact=audio, **options)
                self.video_guide = progress.guide or []
            else:
                text = analyze_video(self.store, file, action.text, self.models, audio_artifact=audio, **options)
            if progress.resumable:
                self.video_pending[key] = progress
                self.video_resume = True
        else:
            text = analyze_audio(self.store, file, action.text, partial(self.models.ask, tool),
                                 self.models.transcriber())
        urls = [file.source] if file.source and file.source.startswith(("http:", "https:")) else []
        return text, [file.id, audio.id] if audio else [file.id], urls

    def _text_reader(self, tool, query, material, images, *, source_text=None):
        """Bind an interpretation to passages from the actual reader input."""
        answer = self.models.ask(tool, query, material, images)
        self._source_spans = reader_spans(material if source_text is None else source_text, answer)
        return answer

    def _read(self, tool, file, query):
        """Return compact local evidence directly. Use an isolated reader for larger or remote inputs."""
        ask = partial(self.models.ask, tool)
        if tool == "retrieve_webpage":
            _check_page_format(file)

            def extract():
                return extract_page_text(self.store.read(file.id), file.mime).encode()

            page = transform(self.store, file.id, "extract_html", {}, "page.txt", extract)
            text = self.store.read(page.id).decode()
            check_search(text)
            material = select_passages(text, query)
            source_text = material
            if file.source and file.source.startswith(("https://", "http://")):
                links = related_links(self.store.read(file.id), file.mime, file.source, query)
                if links:
                    material += "\nPage links (destinations not inspected):\n" + links
            finding = self._text_reader(tool, query, material, [], source_text=source_text)
            if not finding.strip() or finding.strip().upper().startswith("NOT_FOUND"):
                raise ToolFailure("no_finding", "No matching evidence in the selected passages. "
                                  f"Try another query on cached {file.id} or change sources.")
            return finding
        if tool == "analyze_image":
            if self.method and "comparison" not in self.disabled_features:
                from .visual_state import read_state

                return read_state(self.store, file, self.models, self.method["inputs"] + "\n" + query)
            return analyze_image(self.store, file, query, ask)
        if tool == "read_document":
            def read_material(question, material, images):
                # Bound the actual parsed text, independently of the size of the container.
                # Only an explicit caller delegation gives the content task authority.
                if (file.id in self.store.inputs_by_id and not file.source and not file.parent_id
                        and not images and len(material.encode("utf-8")) <= READ_BYTES):
                    self._compact_inputs.add(file.id)
                    return material
                return self._text_reader(tool, question, material, images)

            return read_document(self.store, file, query, read_material)
        raise ValueError("Unknown reader.")

    def _python(self, source, code, package, workspace=None):
        """Run only in the sandbox. Never accept a URL or host path as program input."""
        if not self.allow_code:
            raise ToolFailure("disabled", "Python execution is disabled for this run.")
        if code.strip():
            if len(code) > 65_536:
                raise ToolFailure("invalid_input", "Provide at most 65536 characters of Python.")
            # Parse only the model's snippet. Supplied scripts stay in the isolated runner.
            try:
                ast.parse(code)
            except (SyntaxError, ValueError, RecursionError):
                raise ToolFailure("invalid_input", "Supply valid Python source in text and print the result. "
                                  "Use compute to delegate a calculation when available.") from None
        files = {}
        if source == "question":
            # Copy the public task text, never an answer, review, or arbitrary path.
            files["question.txt"] = self.question.encode()
            source = ""
        elif source:
            file = self.store.get(source)
            if file.size > 8 * 1024**2:
                raise ValueError("Python input exceeds 8 MiB.")
            data = self.store.read(file.id)
            if not code.strip() and file.name.lower().endswith(".py"):
                origin = self.store.origin(file.id).source or ""
                if self.script_id != file.id or file.id != self.store.origin(file.id).id or package:
                    raise ToolFailure("invalid_input", "Only the original requested script can run directly.")
                if origin and not origin.startswith("gaia://"):
                    raise ToolFailure("invalid_input", "Read downloaded scripts as text. Supply your own code.")
                timeout = 90
                if self.models.deadline is not None:
                    timeout = min(timeout, int(self.models.deadline - self.models.reserve_seconds - monotonic()))
                if timeout < 1:
                    raise ToolFailure("timeout", "Insufficient time to execute the attachment.")
                output = execute_python(data.decode("utf-8-sig"), {}, timeout=timeout)
                return output or "No printed output.", [source], []
            else:
                files[PurePosixPath(file.name).name] = data
        output = (workspace.run(code, files) if workspace
                  else execute_python(code, files, package=package))
        return output or "No printed output.", [source] if source else [], []
