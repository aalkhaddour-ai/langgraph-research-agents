"""One ledger for both revisions of the 18-attempt workflow comparison.

Amounts are integer nanodollars. A dispatch is reserved in a committed
transaction *before* network I/O. Abandoned OpenAI reservations stop the
batch until the operator can reconcile them. Do not retry a crashed worker.
"""

import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

MODEL = "gpt-5.4-mini"
DAILY_SEARCH_LIMIT = 200
INPUT_LIMIT = 24_000
OUTPUT_LIMIT = 8_192
CENT = 10_000_000
TARGET = 1000 * CENT
CEILING = 1500 * CENT
# Standard text rates in nanodollars per token. Recheck before each live batch.
INPUT, CACHED, OUTPUT = 750, 75, 4_500
MAX_CHARGE = INPUT_LIMIT * INPUT + OUTPUT_LIMIT * OUTPUT
MADRID = ZoneInfo("Europe/Madrid")


@dataclass(frozen=True)
class Case:
    name: str
    model_limit: int
    target_cents: int
    maximum_cents: int
    searches: int = 0


CASES = (
    Case("precision", 12, 30, 50),
    Case("credits", 24, 50, 75),
    Case("document", 24, 50, 80),
    Case("attachments", 30, 70, 100),
    Case("web", 50, 85, 120, 50),
)


@dataclass(frozen=True)
class Attempt:
    revision: str
    agent: str
    case: Case

    @property
    def name(self):
        return f"{self.revision}-{self.agent}-{self.case.name}"


MATRIX = tuple(Attempt(revision, agent, case) for case in CASES
               for agent in ("llm", "code") for revision in ("baseline", "refactor")
               if revision != "baseline" or case.name != "attachments")


class StopComparison(RuntimeError):
    """Stop when dispatch or billing cannot be verified."""


class AllowanceReached(RuntimeError):
    """Distinct from provider exhaustion. No outgoing request was made."""


def today():
    return datetime.now(MADRID).date().isoformat()


class Ledger:
    """Persist reservations and numeric receipts only. All workers use one path."""

    def __init__(self, path: Path):
        self.path = path
        with self.transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS charges (
                id INTEGER PRIMARY KEY, attempt TEXT, revision TEXT,
                day TEXT, service TEXT, reserved INTEGER, cost INTEGER,
                inputs INTEGER, cached INTEGER, outputs INTEGER, status INTEGER)""")
            db.execute("CREATE TABLE IF NOT EXISTS prior_usage (day TEXT PRIMARY KEY, used INTEGER)")
            db.execute("CREATE TABLE IF NOT EXISTS runs (name TEXT PRIMARY KEY, result TEXT)")

    @contextmanager
    def transaction(self):
        with closing(sqlite3.connect(self.path, timeout=15)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    @staticmethod
    def _ensure_available(db):
        if db.execute("SELECT 1 FROM charges WHERE cost IS NULL LIMIT 1").fetchone():
            raise StopComparison("Outstanding reservation or missing usage receipt")
        if db.execute("""SELECT 1 FROM charges WHERE service='tavily'
                          AND status IN (401,403,432,433) LIMIT 1""").fetchone():
            raise StopComparison("Search provider unavailable, matched trial pending")

    def check_receipts(self):
        with self.transaction() as db:
            self._ensure_available(db)

    def start(self, attempt):
        if attempt not in MATRIX:
            raise StopComparison("Attempt is outside the approved matrix")
        with self.transaction() as db:
            self._ensure_available(db)
            row = db.execute("SELECT result FROM runs WHERE name=?", (attempt.name,)).fetchone()
            if row is not None:
                if row[0] is None:
                    raise StopComparison("Interrupted or concurrent attempt, check receipts")
                return False
            db.execute("INSERT INTO runs VALUES (?, NULL)", (attempt.name,))
            return True

    def freeze(self, attempt, result):
        with self.transaction() as db:
            changed = db.execute("UPDATE runs SET result=? WHERE name=? AND result IS NULL",
                                 (json.dumps(result, allow_nan=False), attempt.name)).rowcount
            if changed != 1:
                raise StopComparison("Missing or previously frozen attempt")

    def prior_searches(self, day, used):
        if type(used) is not int or used < 0:
            raise ValueError("Invalid daily search usage")
        with self.transaction() as db:
            db.execute("""INSERT INTO prior_usage VALUES (?,?) ON CONFLICT(day)
                          DO UPDATE SET used=max(used,excluded.used)""", (day, used))

    def reserve(self, attempt, service):
        if attempt not in MATRIX or service not in ("openai", "tavily"):
            raise StopComparison("Invalid attempt or provider")
        day = today()
        with self.transaction() as db:
            self._ensure_available(db)
            if not db.execute("SELECT 1 FROM runs WHERE name=? AND result IS NULL",
                              (attempt.name,)).fetchone():
                raise StopComparison("No active attempt")
            count, by_revision, total, spent, subtotal, combined = db.execute("""
                SELECT coalesce(sum(attempt=?),0),coalesce(sum(revision=?),0),count(*),
                       coalesce(sum(cost) FILTER(WHERE attempt=?),0),
                       coalesce(sum(cost) FILTER(WHERE revision=?),0),coalesce(sum(cost),0)
                FROM charges WHERE service=?""",
                (attempt.name, attempt.revision, attempt.name, attempt.revision, service)).fetchone()
            if service == "tavily":
                if not attempt.case.searches:
                    raise AllowanceReached("External search disabled for this attempt")
                previous = db.execute("SELECT used FROM prior_usage WHERE day=?", (day,)).fetchone()
                if previous is None:
                    raise StopComparison("Check prior search usage for this Madrid day")
                day_count = db.execute("SELECT count(*) FROM charges WHERE day=? AND service='tavily'",
                                       (day,)).fetchone()[0]
                if (count >= attempt.case.searches or by_revision >= 100 or total >= 200
                        or day_count + previous[0] >= DAILY_SEARCH_LIMIT):
                    raise AllowanceReached("External search allowance reached")
                reserve, cost = 0, 0
            else:
                revision_calls, revision_cents = ((220, 650) if attempt.revision == "baseline"
                                                  else (280, 850))
                if (count >= attempt.case.model_limit or by_revision >= revision_calls or total >= 500
                        or spent + MAX_CHARGE > attempt.case.maximum_cents * CENT
                        or subtotal + MAX_CHARGE > revision_cents * CENT
                        or combined + MAX_CHARGE > CEILING):
                    raise AllowanceReached("Model request or spending allowance reached")
                reserve, cost = MAX_CHARGE, None
            return db.execute("""INSERT INTO charges
                (attempt, revision, day, service, reserved, cost)
                VALUES (?,?,?,?,?,?)""",
                (attempt.name, attempt.revision, day, service, reserve, cost)).lastrowid

    def search_status(self, request_id, status):
        with self.transaction() as db:
            db.execute("UPDATE charges SET status=? WHERE id=? AND service='tavily'",
                       (status, request_id))

    def model_failure(self, request_id, status):
        """Keep the original reservation. Zero means no HTTP response arrived."""
        with self.transaction() as db:
            db.execute("UPDATE charges SET status=? WHERE id=? AND service='openai' AND cost IS NULL",
                       (status, request_id))

    def settle(self, request_id, body, status):
        """Keep the original reservation for missing, unknown or invalid usage."""
        usage = body.get("usage") or {}
        if (body.get("model") not in (MODEL, MODEL + "-2026-03-17")
                or body.get("service_tier") not in ("default", "auto", None)
                or status != 200 or not isinstance(usage, dict)):
            raise StopComparison("Unpriced response")
        inputs, outputs = usage.get("input_tokens"), usage.get("output_tokens")
        details = usage.get("input_tokens_details") or {}
        cached = details.get("cached_tokens", 0) if isinstance(details, dict) else None
        if (any(type(n) is not int for n in (inputs, outputs, cached))
                or not 0 <= cached <= inputs <= INPUT_LIMIT or not 0 <= outputs <= OUTPUT_LIMIT
                or inputs == 0 or details.get("audio_tokens") or any(entry.get("type") == "web_search_call"
                                                      for entry in body.get("output", []))):
            raise StopComparison("Missing or out-of-range usage")
        cost = INPUT * (inputs - cached) + CACHED * cached + OUTPUT * outputs
        with self.transaction() as db:
            changed = db.execute("""UPDATE charges SET cost=?,inputs=?,cached=?,outputs=?,status=?
                WHERE id=? AND service='openai' AND cost IS NULL AND reserved>=?""",
                                 (cost, inputs, cached, outputs, status, request_id, cost)).rowcount
            if changed != 1:
                raise StopComparison("Unmatched usage receipt")

    def totals(self, attempt=None):
        with self.transaction() as db:
            db.row_factory = sqlite3.Row
            row = db.execute("""SELECT count(*) FILTER(WHERE service='openai') AS model_requests,
                count(*) FILTER(WHERE service='tavily') AS tavily_requests,
                coalesce(sum(inputs),0) AS input_tokens,coalesce(sum(cached),0) AS cached_tokens,
                coalesce(sum(outputs),0) AS output_tokens,coalesce(sum(cost),0) AS spent,
                count(*) FILTER(WHERE service='openai' AND status != 200) AS model_failures,
                count(*) FILTER(WHERE service='tavily' AND (status IS NULL OR status != 200)) AS search_failures,
                count(*) FILTER(WHERE cost IS NULL) AS missing,
                coalesce(sum(reserved) FILTER(WHERE cost IS NULL),0) AS outstanding
                FROM charges WHERE (? IS NULL OR attempt=?)""", (attempt, attempt)).fetchone()
            return dict(row)


class MeteredTransport(httpx.BaseTransport):
    """Meter physical requests, including SDK retries, in the isolated trial process."""

    def __init__(self, ledger, attempt, count_tokens, transport=None):
        self.ledger, self.attempt = ledger, attempt
        self.count_tokens = count_tokens
        self.transport = transport or httpx.HTTPTransport(retries=0, trust_env=False)
        self.blocked = None
        self.stopped = None

    def handle_request(self, request):
        try:
            return self._dispatch(request)
        except AllowanceReached:
            raise
        except Exception:
            self.stopped = "Provider interruption or invalid request/receipt"
            raise

    def _dispatch(self, request):
        if self.stopped:
            raise StopComparison(self.stopped)
        body = json.loads(request.read())
        limit = body.get("max_output_tokens")
        if (request.method != "POST" or str(request.url) != "https://api.openai.com/v1/responses"
                or body.get("model") != MODEL or type(limit) is not int or not 0 < limit <= OUTPUT_LIMIT
                or body.get("tools") or body.get("stream") or body.get("previous_response_id")
                or body.get("service_tier") not in (None, "default", "auto")
                or body.get("reasoning", {}).get("effort") != "low"):
            raise StopComparison("Unapproved endpoint, model, tools or output settings")
        # Count the full schema and serialized arguments. Leave room for server framing.
        # This comparison is text-only. PDF and CSV fixtures are parsed locally.
        payload = body.get("input")
        if not isinstance(payload, str):
            if not isinstance(payload, list) or any(
                block.get("type") != "input_text" for msg in payload for block in msg["content"]
            ):
                raise StopComparison("Only text model requests are permitted")
        if self.count_tokens(request.content.decode()) + 1024 > INPUT_LIMIT:
            self.blocked = "Input exceeds trial limit"
            raise AllowanceReached(self.blocked)
        try:
            request_id = self.ledger.reserve(self.attempt, "openai")
        except AllowanceReached as error:
            self.blocked = str(error)
            raise
        try:
            response = self.transport.handle_request(request)
        except Exception:
            self.ledger.model_failure(request_id, 0)
            raise
        try:
            response.read()
            self.ledger.settle(request_id, response.json(), response.status_code)
        except Exception:
            self.ledger.model_failure(request_id, response.status_code)
            response.close()
            raise
        return response

    def close(self):
        self.transport.close()
