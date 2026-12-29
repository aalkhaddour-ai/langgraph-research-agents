# How agents search the web

Basic, LLM and Code share one [research graph](../gaia_agent/agents/research/graph.py).
The caller describes a missing fact and any constraints. The model decides which
records might establish it, which websites to try and how to search them. A caller
that already has the source URL can still ask a reader directly.

## Follow one search

| Stage | What to look for in the trace |
|---|---|
| `research_intent` | Target relationship, conditions to verify, likely sources and two or three queries with distinct purposes |
| `research.search_batch` | Screened queries and the provider, original position, title, URL and snippet of each returned hit |
| `research.rank_fusion` | Unique documents ordered by reciprocal rank fusion |
| `research_rank` | The model's relevance assessment for each candidate and the question to ask its reader |
| `research.read_sources` | Selected pages, file IDs, checked excerpts and failed reads |
| `research_reader` | One isolated request per readable source, including the selected passages |
| `research_coverage` | Source numbers or a quoted question premise per condition, gaps and any follow-up queries |

In the notebook enable `SHOW_TRACE` for the short version or `SHOW_LLM_IO` for
model exchanges. In a [recorded trial](traced-experiments.md) select **Web research**
in the timeline. Trace files can contain source text and belong in private storage.

## Count model calls and searches separately

Notebook displays and Langfuse summaries use the workflow role for each call.
Local trial records keep `calls_by_model_role` alongside the original
`calls_by_role`, `calls` and `max_calls` for replay. Each model request counts
once, including retries. Public search requests and page downloads use separate counters.

One web investigation can use a model call for intent, one to rank each
nonempty batch, one per page read and one to check coverage per round.
Coverage can write follow-up queries even after an empty batch. Tally
`searches` separately for the number of keyword queries in a matched run.
Each query can reach multiple providers. Inspect `search_events` for their
outcomes. Matched trials use external indexes. In the regular notebook,
hosted OpenAI web search can itself consume model calls under `web_search`.

## Search allowance and outages

Count each actual provider dispatch, including retries, against the shared external search allowance. Deduplicated queries consume no dispatch. Reaching a caller’s allowance closes that capability for this run. Other authorized operations may still proceed. A provider quota response (including Tavily 432 or 433 and Brave 402) indicates unavailable service. Preserve that distinction when scoring a matched experiment, even if an earlier batch returned some hits. A pinned comparison never switches providers.

A technical retry repeats an operation after a transient problem. It observes backoff, remaining time and provider guidance. A new query, different reader or alternative source requires a director or researcher decision. A mandatory inaccessible URL cannot be replaced silently by an optional source.

A domain filter needs a search term. For example, `site:example.org ferry schedules` can go to the provider. A query containing only `site:example.org` is discarded locally. Valid queries from the same batch can still run.

## Ranking and evidence

A provider's original position contributes `1 / (60 + position)` once per
query and provider for each document. OpenAI reports citation or consultation
order. Those positions are an approximation. Duplicate fragments merge, while
distinct paths and revision parameters remain separate. Domain and path filters
apply even if a provider ignores them. For MediaWiki, an explicit article path
also becomes a [title prefix](https://www.mediawiki.org/wiki/Help:CirrusSearch#prefix:).

The model scores up to 12 pooled results against the missing facts. A 3 means a
likely direct record, 2 a useful partial record or index, 1 background, and 0
irrelevant or unreliable. Read 3s and 2s first, breaking ties by fusion score.
Skip lower scores. A popular but irrelevant result can have the highest fusion
score and still be skipped.

Each reader sees its own material. For example, one document may identify
the active permit and a second may list several permits and their dates.
The second reader can return the relevant pairs with quotes. Coverage then
checks which identifier joins the two readings. Python checks that every retained quote
occurs in the selected text, allowing whitespace differences. This checks
attribution. Whether the quote supports the claim is a separate judgment.

The host keeps literal source passages at verified locations, including when
every quote matches. Interpretations stay in the trace. Each span records
the passage number and start and end offsets after whitespace normalization.
A quote cannot join two passages across omitted text or end inside a quantity.
For a mix of matching and mismatched quotes, each unique verified quote
can include up to 160 characters of surrounding text on each
side within the same passage. This preserves nearby qualifiers and record
identifiers. Repeated anchors receive no expansion. If no quotation matches,
the page supplies no evidence. The reader can also quote the source heading
in `identity_quote`. Python checks that passage independently. A heading alone
cannot establish the requested fact.

The general text reader can also present a label next to a quoted value.
The host retains that pair only when it finds the complete label and value
together in one original passage. Otherwise only the verified excerpt is
available for citation. A label in a navigation list cannot supply the identity
of a row elsewhere on the page.

The caller can refer to several records through one description. The planner
keeps that clause once and lists the records separately. Each record has a
distinguishing key and literal qualifiers grounded in that same caller input. If a quoted passage exists but the description does not identify
the record, the director can request a revised plan and reuse the readings.
Repeating a citation for one record cannot cover a missing second record.

For a required title in Direct or Final mode, the director sees
`matching_titles` on readings that contain the title and any requested edition.
The list for each title holds the matching edition or version labels. It is
empty when the caller supplied only a title. These hints come from the same
literal passages used for citation checks. They disappear when the context
builder shortens the reading. The model still chooses a passage supporting
its proposed answer. On a stalled turn with one literal title, the host
can restrict the submission's citation IDs to those matches. This requires
coverage of every requested edition, visible readings, room for the schema
without dropping evidence, and another action the director could take.
The model can seek new material if the matching documents lack the answer.

For each described record quote one heading, row or sentence that identifies
it. Copy separate passages as separate findings. Inserting an ellipsis can
remove an exception or a negation and breaks the match to the original.
For a numbered record the matcher can recognize a word followed by a space
or hyphen and the same integer. Literal titles and editions remain strict.

An isolated web reader can preserve a separate `publisher_quote` from the
same document. A verified masthead or byline can supply only the explicitly
named `publisher`. The identifying passage must contain the record's `key`
and all its `qualifiers` and distinguish the record without the credit. A URL, search snippet
or a credit from a different page cannot supply it. The model still has to
judge whether the work actually comes from the requested publisher. A
failed binding identifies the affected readings and missing groups so the
director can repair its attribution or look for a better source.

LLM and Code give their independent reviewer page observations with separate
evidence IDs. Search summaries, rankings and coverage judgments stay outside
the review. Basic receives the findings and source links in its tool response.

For a direct lookup, the coverage call can propose an answer to the original
question once every check is linked and at least one cites a retained page.
LLM and Code can then review that value immediately. The proposal travels as
guidance. Only the underlying observations can support approval. A subgoal,
open gap, requested calculation or prior rejection leaves the next step with
the controller.

## Bounds

- An explicit exclusion also applies to equivalent URLs and redirect targets.
  Removing discovery tools at the search limit still permits authorized reads.
- Both directors offer search only while the decision, interpretation and
  research reserve fit the current budget. The research graph checks again
  on entry. Direct reading and calculation remain available independently.
- One search can make two rounds. A follow-up needs a gap, fresh keywords and
  enough remaining calls. Repeated queries are skipped within the task.
  When a further round is unavailable, the coverage model can only assess
  existing readings. With no readings and no remaining round, the host
  records the gaps without another model call. Conflicting judgments for
  one required check keep that check open.
- Each round allows three page readers and up to two replacement downloads for
  unusable pages. HTML and plain text downloads are capped at 50,000,000 bytes
  per page. The separate Wikipedia revision API keeps its 2 MB JSON limit.
- The reader removes hidden and scripted content locally and screens the full
  visible text. It selects up to 12,000 characters for each research source or
  60,000 for a direct page lookup. Direct investigation lookups can also show
  up to ten links. Partial excerpts carry a warning. A focused follow-up can
  reuse the same local document within an investigation.
- Public lookups and page downloads run concurrently under shared rate limits.
  Brave requests are serialized to honor quota updates. Hosted model calls are
  sequential. Transient errors retry independently.
- LLM and Code charge every model request to their existing task budget.
  Research checks for three spare parent calls before spending another
  reader call. Basic shares a 50-call, 300-second research budget per task.
  Repeating a task starts a new query history and file store.
