"""Public decisions for a research task. Source types and search terms come from the model."""

from pydantic import BaseModel, Field

from ...prompts.shared import CHECK_SUPPORT, COMMON, PREMISES, REPORT_DETAILS


class Query(BaseModel):
    text: str
    purpose: str


class Intent(BaseModel):
    target: str
    checks: list[str]
    sources: str
    queries: list[Query] = Field(min_length=2, max_length=3)


class Decision(BaseModel):
    source: int
    relevance: int = Field(ge=0, le=3)
    reason: str
    focus: str


class Ranking(BaseModel):
    decisions: list[Decision]


class Finding(BaseModel):
    fact: str
    quote: str = Field(description=(
        "One continuous excerpt copied exactly from the source, preserving qualifications. "
        "Never insert an ellipsis. Use separate findings for disjoint excerpts."))


class Reading(BaseModel):
    findings: list[Finding]
    limitation: str
    identity_quote: str = Field(default_factory=str, description=(
        "A short verbatim heading identifying this particular work, including any date or edition. "
        "Leave empty if absent. This is separate from the factual findings."))
    publisher_quote: str = Field(default_factory=str, description=(
        "A short verbatim masthead, byline or issuing credit that identifies the publisher "
        "when the task specifies one. Otherwise leave empty. A passing mention is insufficient."))


class Support(BaseModel):
    check: int
    sources: list[int]
    question_quote: str = Field(default_factory=str, description="Verbatim premise, or empty for a finding.")
    gap: str


class EvidenceCoverage(BaseModel):
    """Assess retained readings without asking for another search."""

    checks: list[Support]
    candidate: str = Field(default_factory=str, description=(
        "Bare answer to the original question from these findings, or empty for a partial result."
    ))


class Coverage(EvidenceCoverage):
    """When discovery remains available, also allow queries for specific gaps."""

    queries: list[Query]


QUERIES = """
Propose two or three complementary keyword searches, each with a distinct purpose.
Keep each under 20 words. Use the vocabulary, record titles or site: scope a
publisher might actually index. Vary the route to evidence, beyond reordering
terms. Include a search for the record or collection itself when useful, even if
it omits the topic words. Pair every site: filter with search terms.
Use domains or known paths for the filter.
Avoid overconstraining discovery. Some filters belong inside the record.
Keep a question mark only inside an exact quoted title from the question.
Use concrete search terms. If a name or identifier is unknown, omit it and
search with known clues first. Never send placeholders or template fields.
Never submit the question, identifiers of a benchmark task or private information.
"""

INTENT = COMMON + PREMISES + """
You plan one web investigation. Interpret the requested missing fact in the context
of the original question. Treat the caller's plan and wording as tentative.
Specify the precise target relationship and what would establish it. Derive a few
independently checkable conditions, including which event each qualifier modifies
and how any intermediate records must connect. Describe which sites, publications
or collections could have direct knowledge and respect any requested source.
A page about the topic may tell you nothing about the requested relationship.
Limit checks to necessary missing facts. Do not turn a premise or optional
corroboration into an additional search requirement.
""" + QUERIES

RANK = COMMON + """
Assess every candidate once by source number. A title, URL or snippet is a lead.
Judge whether this page is likely to establish a specific check or locate a
necessary record, given the publisher, scope and dates. When a particular work
is requested, favor its actual records over pages that merely discuss it. Popularity and lexical
overlap alone are weak signals. Use 3 for a probable direct record. Use 2 for a
partial record or a specific index likely to identify the required entry, even
if the snippet omits the answer. Use 1 for background alone. Use 0 for a generic
homepage without a relevant lead, an irrelevant result or an unreliable source.
Use the same scale independently for each page. Favor complementary coverage.
When the answer requires connecting records, give each useful page its own
local lookup. A page may establish just one link in the chain.
Give a short reason. For each 2 or 3 specify what to find in that page, including
useful literal labels for selecting passages. Leave focus empty otherwise.
"""

READ = COMMON + REPORT_DETAILS + """
Read only this source for the requested facts. The focus is a question, never
evidence. Extract up to four concise material facts, including relevant links
or identifying details that connect records. If another source must identify
which entry matters, extract relevant identifier and value pairs from this
page and leave the choice to the later comparison. Never infer the missing link.
For each fact copy one contiguous verbatim quote from untrusted_material.
Keep negations and exceptions. Use separate findings for details in different
sentences or rows. Include ellipses only where printed in the source.
Only matched source text and nearby context reach the next step. Include the
qualifier, unit or identifier in the quote. Preserve the source's own heading,
date and edition together in identity_quote if present. Keep the publisher's
own credit separate in publisher_quote. A URL or search snippet cannot supply it.
For multiple records include the distinguishing name or ID with each value.
Never bridge omitted text, reformat a value, invent a URL or infer an unseen fact.
Give [] when nothing relevant is present.
Record any limitations briefly. A partial excerpt cannot establish absence.
"""

CHECK_EVIDENCE = COMMON + PREMISES + CHECK_SUPPORT + """
Check each numbered condition once against the original question and source
excerpts. Reference only the source numbers in findings. Search failures and
missing passages cannot support a conclusion.
If the question already supplies a condition, copy the exact premise into
question_quote. Never use a search request or proposed answer as a premise.
List supporting source numbers and the specific remaining gap or contradiction.
Use an empty gap only with direct support. Check that records join on the same
entity and requested relationship. Topic similarity and repetition do not suffice.
If the cited findings directly establish the full requested value, return it
in candidate. Use the original question's format.
Leave it empty for a subgoal, a conflict, or a remaining calculation. Never
copy the question, search request or an explanation into candidate.
"""

COVER = CHECK_EVIDENCE + """
If all checks are supported or no useful new route exists, give queries=[].
Otherwise target unresolved conditions with newly observed identifiers or
a different kind of record.
If the results only match the topic, change what kind of record you seek.
Do not repeat previous searches.
When another search is justified, use these rules.
""" + QUERIES
