"""Score frozen predictions without calling a model or modifying the input files.

Run `python scripts/score_trials.py results/matched-vision` after inference.
The default fetches the pinned course answers. Pass --references for a private
offline comparison and --backend to report just one model's four settings.
Attempts from other experiments or retests are never merged.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from decimal import Decimal
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gaia_agent.benchmark import course
from gaia_agent.benchmark.trial_models import GPT, GPT_MODELS, QWEN, QWEN_VISION
from gaia_agent.tools.search_providers import QUOTA_STATUSES
from gaia_agent.tracing.expenses import PER_REQUEST_RATE_MODELS, receipt
from scripts.run_trials import read_inputs, recorded_answer_mode

CONFIGS = tuple(product(("qwen", "gpt"), ("llm", "code"), ("off", "on")))
COUNTS = ("calls", "input_tokens", "output_tokens", "cached_tokens", "cache_write_tokens",
          "vision_input_tokens", "vision_output_tokens", "vision_cached_tokens", "vision_cache_write_tokens",
          "vision_reasoning_tokens", "searches", "transcriptions")


def model_names(attempts):
    """Use the frozen model selection for every row, including empty configurations."""
    gpt = next((r["model"] for r in attempts.values() if r["backend"] == "gpt"), GPT)
    name = "GPT-5.6 Luna" if gpt == "gpt-5.6-luna" else gpt.replace("gpt-", "GPT-", 1)
    return {"qwen": "Qwen3-4B Q4_K_M", "gpt": name}


def token_cost(row, *, use_cache):
    """Reconstruct costs for legacy models with uniform prices across request lengths.

    Historical GPT trials used local vision. New ones also bill visual
    requests, including their cached inputs, at the selected model's rate.
    """
    if row["backend"] == "qwen":
        return Decimal(0)

    model = row.get("model", GPT)

    def billed(key):
        return row[key] + (row["vision_" + key] if row.get("vision_model") == model else 0)

    usage = dict(input_tokens=billed("input_tokens"), output_tokens=billed("output_tokens"),
                 input_tokens_details={"cached_tokens": billed("cached_tokens") if use_cache else 0})
    return Decimal(str(receipt(model, usage)["estimated_usd"]))


def costs(row, missing):
    """Retain known charges even when a failed call makes the full estimate unknown."""
    def usd(key):
        # Remove sub-nanodollar float noise left by adding individual receipts.
        value = row.get(key)
        if type(value) not in (int, float) or not Decimal(str(value)).is_finite() or value < 0:
            raise ValueError(f"Invalid trial amount for {key}.")
        return Decimal(str(round(value, 9)))

    estimate = usd("estimated_usd") if row["estimated_usd"] is not None else None
    partial = missing and row["backend"] == "gpt"
    if partial:
        estimate = None
    has_subtotals = "reported_usd" in row or "full_input_usd" in row
    if row["model"] in PER_REQUEST_RATE_MODELS or (row["backend"] == "gpt" and has_subtotals):
        # Per-request prices account for role overrides, tool fees and long
        # inputs. Only older, uniform-rate trials can reconstruct from tokens.
        priced, uncached = usd("reported_usd"), usd("full_input_usd")
        if estimate is not None and estimate != priced:
            raise ValueError("Inconsistent trial cost and receipt subtotal.")
    else:
        priced = token_cost(row, use_cache=True) if partial else estimate
        uncached = token_cost(row, use_cache=False) if priced is not None else None
    return dict(estimated_usd=estimate, priced_usd=priced, uncached_usd=uncached)


def references(tasks, path=None):
    """Join by ID and wording. A private file must match exactly the selected manifest."""
    if path is None:
        response = httpx.get(course.REFERENCE_URL, timeout=30, follow_redirects=True, trust_env=False)
        response.raise_for_status()
        data = response.content.decode("utf-8")
        question, answer = "Question", "Final answer"
    else:
        data = path.read_text(encoding="utf-8")
        question, answer = "question", "answer"
    labels = {}
    for line in data.split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        if path is not None and (not isinstance(row, dict) or set(row) != {"task_id", question, answer}
                                 or not all(isinstance(v, str) and v.strip() for v in row.values())):
            raise ValueError("Expected private JSONL rows with nonempty task_id, question and answer strings.")
        key = row["task_id"]
        if key not in tasks:
            if path is not None:
                raise ValueError("Private references contain a task outside this manifest.")
            continue  # The course endpoint can also include unattempted questions.
        value = row[answer]
        if (key in labels or row[question].strip() != tasks[key].strip()
                or value is None or not str(value).strip()):
            raise ValueError(f"Ambiguous or mismatched reference for {key}")
        labels[key] = str(value).strip()
    if labels.keys() != tasks.keys():
        raise ValueError("Missing references. Check the selected question set.")
    return labels


def search_limited(events) -> bool:
    """A paid search plan ran out during the attempt. Older rows kept only the HTTP status."""
    return any(e.get("outcome") == "search_quota"
               or e.get("provider") in ("brave", "tavily") and (e.get("status") in QUOTA_STATUSES[e["provider"]]
                   or e["provider"] == "brave" and e.get("status") == 429 and e.get("code") == "QUOTA_LIMITED")
               for e in events or ())


def unavailable(row) -> bool:
    """Tool outages, including a search plan limit reached partway, are excluded from accuracy."""
    return row["error"] == "ToolUnavailable" or row.get("tool_error_code") == "search_quota"


def read_attempts(root, configs=CONFIGS):
    """Read only the canonical path for each configuration and question."""
    lock = root / "input-checksums.json"
    if lock.exists() or lock.is_symlink():
        questions, _ = read_inputs(root)  # Reject changed questions or attachments before joining labels.
    else:
        # Legacy checkpoints may no longer have local copies of their attachments.
        questions = json.loads((root / "inputs/questions.json").read_text(encoding="utf-8"))
        if not questions or len({q["task_id"] for q in questions}) != len(questions):
            raise ValueError("Expected distinct questions.")
    attempts = {}
    providers = set()
    answer_modes = set()
    readers = {}
    gpt_models = set()
    for config in configs:
        folder = root / "attempts" / "-".join(config)
        for i, task in enumerate(questions):
            path = folder / f"{i:02}.json"
            if path.is_symlink() or folder.is_symlink():
                raise ValueError("Refusing a linked trial.")
            if not path.exists():
                continue
            row = json.loads(path.read_text(encoding="utf-8"))
            provider = row.get("search_provider", "public")  # Historical runs used only the public provider.
            providers.add(provider)
            if provider not in ("public", "brave", "tavily", "auto") or len(providers) > 1:
                raise ValueError("Score a single search provider per comparison.")
            setting = recorded_answer_mode(row)
            answer_modes.add(setting)
            if len(answer_modes) > 1:
                raise ValueError("Score a single answer verification and finalization mode per comparison.")
            if (row["index"], row["task_id"], row["backend"], row["agent"], row["mode"]) != (
                    i, task["task_id"], *config):
                raise ValueError(f"Trial identity mismatch in {path.name}")
            # Before model selection, GPT always meant mini. Only these older
            # GPT runs can legitimately pair a paid controller with local vision.
            backend = row["backend"]
            model = row.setdefault("model", GPT if backend == "gpt" else QWEN)
            if backend == "gpt":
                if model not in GPT_MODELS:
                    raise ValueError("Unexpected GPT model.")
                gpt_models.add(model)
                if len(gpt_models) > 1:
                    raise ValueError("Score a single GPT model per comparison.")
            reader = row.setdefault("vision_model", QWEN_VISION)
            expected = model if backend == "gpt" else QWEN_VISION
            if reader != expected and not (model == GPT and reader == QWEN_VISION):
                raise ValueError("Unexpected vision reader for this backend.")
            if readers.setdefault(backend, reader) != reader:
                raise ValueError("Score a single vision reader per backend.")
            if reader == QWEN_VISION:
                row.setdefault("vision_cached_tokens", 0)
                row.setdefault("vision_reasoning_tokens", 0)
            row.setdefault("cache_write_tokens", 0)
            row.setdefault("vision_cache_write_tokens", 0)
            if any(type(row.get(k)) is not int or row[k] < 0 for k in COUNTS):
                raise ValueError("Invalid trial usage counters.")
            thinking = row["reasoning_tokens"]
            if thinking is not None and (type(thinking) is not int or not 0 <= thinking <= row["output_tokens"]):
                raise ValueError("Token subsets exceed totals.")
            if (row["cached_tokens"] + row["cache_write_tokens"] > row["input_tokens"] or
                    row["vision_cached_tokens"] + row["vision_cache_write_tokens"] > row["vision_input_tokens"] or
                    row["vision_reasoning_tokens"] > row["vision_output_tokens"]):
                raise ValueError("Token subsets exceed totals.")
            # Keep only report fields. Raw response histories stay out of exports.
            keys = ("index", "task_id", "backend", "agent", "mode", "model", "vision_model",
                    "answer", "error", "verified", *COUNTS, "reasoning_tokens", "estimated_usd",
                    "seconds", "cache_cleared", "tools", "tool_errors")
            attempts[config, i] = {k: row[k] for k in keys}
            attempts[config, i].update(answer_mode=setting, verify_answer=setting == "review")
            if row["error"] == "ToolUnavailable" and (row["answer"] or row["verified"]):
                raise ValueError("An unavailable tool cannot provide a prediction.")
            for key in ("failed_tool", "tool_error_code", "tool_attempts"):
                attempts[config, i][key] = row.get(key, "")
            attempts[config, i]["search_provider"] = provider
            events = row.get("search_events")
            if search_limited(events) and row["error"] != "ToolUnavailable":
                # The agent went on without web search. Keep its answer and spend, but do not score it.
                attempts[config, i].update(failed_tool="web_search", tool_error_code="search_quota")
            attempts[config, i]["provider_requests"] = len(events) if events is not None else None
            attempts[config, i]["brave_requests"] = (
                sum(e["provider"] == "brave" for e in events) if events is not None else None)
            # Timeouts can interrupt a generation before a usage receipt arrives.
            # Count those gaps separately from the returned token totals.
            counted = row.get("text_calls", row["calls"]) + row.get("vision_calls", 0) + row["transcriptions"]
            missing = max(0, row["calls"] - counted) + row.get("missing_usage", 0)
            attempts[config, i]["missing_usage"] = missing
            attempts[config, i].update(costs(row, missing))
            attempts[config, i]["combined_tokens"] = combined_tokens(row)
            attempts[config, i]["question"] = task["question"]
    return questions, attempts


def combined_tokens(counts):
    """Include image-bearing requests exactly once. Cache and reasoning are subsets."""
    return sum(counts[k] for k in ("input_tokens", "output_tokens", "vision_input_tokens", "vision_output_tokens"))


def summarize(rows):
    """Sum controller tokens once. Keep vision totals and unpriced rows separate."""
    def tool_totals(field):
        totals = Counter()
        for row in rows:
            totals.update(row[field])
        return dict(totals)

    def amount(field):
        return sum((Decimal(str(r[field])) for r in rows if r[field] is not None), Decimal(0))

    unknown = sum(r["estimated_usd"] is None for r in rows)
    thinking = [r["reasoning_tokens"] for r in rows]
    # Keep spent tokens and money even when a service outage prevents scoring.
    scored = [r for r in rows if r["exact_match"] is not None]
    hits = sum(r["exact_match"] for r in scored)
    counters = {k: sum(row[k] for row in rows) for k in COUNTS}
    for key in ("provider_requests", "brave_requests"):
        # Older public trials only recorded the number of agent queries.
        counts = [row[key] for row in rows]
        counters[key] = sum(counts) if counts and None not in counts else None
    return dict(attempts=len(rows), scored=len(scored), unavailable=len(rows) - len(scored),
                vision_model=", ".join(sorted({r["vision_model"] for r in rows})),
                wrong_approved=sum(r["verified"] and not r["exact_match"] for r in scored),
                right_unapproved=sum(not r["verified"] and r["exact_match"] for r in scored),
                calls_per_question=round(counters["calls"] / len(rows), 2) if rows else None,
                exact=hits, accuracy_pct=round(100 * hits / len(scored), 3) if scored else None,
                errors=sum(bool(r["error"]) for r in scored), verified=sum(bool(r["verified"]) for r in scored),
                total_tokens=counters["input_tokens"] + counters["output_tokens"], **counters,
                combined_tokens=combined_tokens(counters),
                reasoning_tokens=sum(thinking) if thinking and None not in thinking else None,
                estimated_usd=amount("estimated_usd") if rows and not unknown else None,
                priced_usd=amount("priced_usd"), uncached_usd=amount("uncached_usd"), unpriced=unknown,
                cache_cleared=sum(r["cache_cleared"] for r in rows),
                missing_usage=sum(r["missing_usage"] for r in rows),
                seconds=round(sum(r["seconds"] for r in rows), 3),
                tools=tool_totals("tools"), tool_errors=tool_totals("tool_errors"))


def cell(value):
    """Protect spreadsheet readers from formula-like answers, prompts and labels."""
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@", "＝", "＋", "－", "＠")):
        return "'" + value
    return value


def write_csv(path, rows):
    """Replace only the report. Never write into the attempt or question directory."""
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="", delete=False) as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows({k: cell(v) for k, v in row.items()} for row in rows)
    Path(out.name).replace(path)


def paired_results(attempts, n, configs=CONFIGS, *, index_name="notebook"):
    """Compare all variants on exactly the same questions after technical failures.

    Eligibility depends only on whether every configuration returned an answer,
    never its correctness. Keep the primary results and all charges unchanged.
    """
    def answered(row):
        return row and not unavailable(row) and not row["error"] and row["answer"].strip()

    indices = [i for i in range(n) if all(answered(attempts.get((cfg, i))) for cfg in configs)]
    if not indices or len(indices) == n:
        return []
    models = model_names(attempts)
    lines = ["", "## Questions answered by all configurations", "",
             f"All {len(configs)} returned an answer on {len(indices)} of {n} questions. "
             "This smaller comparison excludes the same indices for every configuration, "
             "regardless of correctness. Its question mix can differ from the full set.",
             "", f"Included {index_name} indices " + ", ".join(map(str, indices)) + ".", "",
             "| Model | Agent | Reasoning | Exact | Combined tokens | Priced USD |",
             "|---|---|---|---:|---:|---:|"]
    for cfg in configs:
        backend, agent, mode = cfg
        stats = summarize([attempts[cfg, i] for i in indices])
        price = f'{stats["priced_usd"]:.6f}' if not stats["unpriced"] else "—"
        lines.append(f'| {models[backend]} | {agent} | {mode} | {stats["exact"]}/{len(indices)} | '
                     f'{stats["combined_tokens"]:,} | {price} |')
    return lines


def markdown(groups, attempts, n, configs=CONFIGS, *, local=False):
    """Show coverage explicitly so an interrupted experiment cannot look complete."""
    index_name = "manifest" if local else "notebook"
    provider = next(iter(attempts.values()), {}).get("search_provider", "public")
    setting = next(iter(attempts.values()), {}).get("answer_mode", "review")
    review = {"review": "on", "direct": "off. The first proposal goes directly to formatting",
              "final": "off. One tool-free decision finalizes the first proposal"}[setting]
    search_note = {"public": "Public search endpoints.", "brave": "Brave Web Search.", "tavily": "Tavily Search.",
                   "auto": "Public endpoints first with Brave Web Search as fallback."}[provider]
    if provider == "tavily":
        search_note += " Costs exclude Tavily credits."
    elif provider != "public":
        count = groups[-1]["brave_requests"]
        if count is not None:
            search_note += f" Recorded {count} Brave request{'s' if count != 1 else ''}."
        search_note += " Costs exclude Brave subscription and query charges."
    lines = ["# GAIA model comparison", "", f"Answer verification is {review}.", f"Shared search setting — {search_note}",
             "Searches count agent queries. One query can trigger zero or several provider requests.",
             "", f"{len(attempts)} of {n * len(configs)} attempts recorded.",
             "Exact matches ignore case and outer whitespace. Agent errors count as misses. "
             "Tool outages and missing attempts are excluded from accuracy. Usage includes outages.",
             "", "| Model | Agent | Reasoning | Runs | Exact | Accuracy | Outages | Errors | Input | Output | Cached | Thinking | Combined tokens | Priced USD |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in groups:
        done, scored, hits = row["attempts"], row["scored"], row["exact"]
        fraction = f"{hits}/{scored}" if scored else "—"
        rate = f"{hits / scored:.1%}" if scored else "—"
        cost = f'{row["priced_usd"]:.6f}' if done else "—"
        if row["unpriced"]:
            cost = cost + "†" if row["priced_usd"] else "—"
        counts = " | ".join(f"{row[k]:,}" if done and row[k] is not None else "—"
                            for k in ("unavailable", "errors", "input_tokens", "output_tokens", "cached_tokens",
                                      "reasoning_tokens", "combined_tokens"))
        lines.append(f'| {row["model"]} | {row["agent"]} | {row["mode"]} | {done}/{row["expected"]} | '
                     f'{fraction} | {rate} | {counts} | {cost} |')
    lines.extend(["", "## Review outcomes", "",
                  "| Model | Agent | Reasoning | Wrong approved | Correct unapproved | Calls per attempt |",
                  "|---|---|---|---:|---:|---:|"])
    for row in groups:
        average = row["calls_per_question"] if row["attempts"] else "—"
        lines.append(f'| {row["model"]} | {row["agent"]} | {row["mode"]} | {row["wrong_approved"]} | '
                     f'{row["right_unapproved"]} | {average} |')
    lines.extend(["", "Cached tokens are included in input. Thinking tokens are included in output. "
                  "A dash means missing or unavailable. Counts use each model’s own tokenizer. "
                  "Costs cover model API usage only. Local computing costs are excluded.",
                  "", "## Tools and cache checks", "",
                  "| Model | Agent | Reasoning | Calls | Missing usage | Searches | Transcriptions | Vision input | Vision output | Tool errors | Cache cleared |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for row in groups:
        if row["attempts"]:
            lines.append(f'| {row["model"]} | {row["agent"]} | {row["mode"]} | {row["calls"]} | {row["missing_usage"]} | {row["searches"]} | '
                         f'{row["transcriptions"]} | {row["vision_input_tokens"]:,} | {row["vision_output_tokens"]:,} | '
                         f'{sum(row["tool_errors"].values())} | {row["cache_cleared"]}/{row["attempts"]} |')
    total = groups[-1]
    writes = total["cache_write_tokens"] + total["vision_cache_write_tokens"]
    if writes:
        lines.extend(["", f"Input includes {writes:,} cache write tokens across text and vision. "
                      "The CSV files list writes separately from cache reads."])
    if total["missing_usage"]:
        lines.extend(["", f'**{total["missing_usage"]} calls did not return token usage.** '
                      'Affected token totals include only reported usage and are lower bounds. '
                      'Local inference has no API charge, including interrupted requests.'])
    readers = sorted({f'{r["backend"].upper()} → {r["vision_model"]}' for r in attempts.values()})
    lines.extend(["", "Vision readers — " + ", ".join(readers) + ".",
                  "Input, output, cached and thinking columns show main requests. Combined tokens add "
                  "the vision input and output once. "
                  "Prices include paid vision calls. Cache checks refer to local trial state.",
                  f'Priced calls total ${total["priced_usd"]:.6f}. '
                  f'{total["unpriced"]} attempts have incomplete costs. '
                  'A † marks a subtotal that includes only known usage.',
                  f'At full input rates the same reported tokens would cost ${total["uncached_usd"]:.6f}. '
                  'The difference reflects provider prompt caching.',
                  "", ("Private labels" if local else f"[Community labels]({course.REFERENCE_URL})")
                  + " were joined only at scoring time. See [details.csv](details.csv) for answers and labels "
                  "and [summary.csv](summary.csv) for the selected configurations.",
                  *paired_results(attempts, n, configs, index_name=index_name),
                  "", f"## Results by {index_name} index", "",
                  "✓ exact match · × mismatch · E error · U tool unavailable · — missing", "",
                  "| Index | " + " | ".join(f"{'GPT' if b == 'gpt' else 'Qwen'} "
                                           f"{'LLM' if a == 'llm' else 'Code'} {m}" for b, a, m in configs) + " |",
                  "|---:|" + ":---:|" * len(configs)])
    for index in range(n):
        cells = []
        for config in configs:
            row = attempts.get((config, index))
            if row is None or row["exact_match"] is None:
                mark = "—" if row is None else "U"
            else:
                mark = "E" if row["error"] else "✓" if row["exact_match"] else "×"
            cells.append(mark)
        lines.append(f"| {index} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def score(root, *, backend=None, reference_path=None):
    """Freeze the set of observed predictions before retrieving any labels."""
    configs = tuple(cfg for cfg in CONFIGS if backend is None or cfg[0] == backend)
    if (root / "split.json").exists():
        mode = json.loads((root / "split.json").read_text()).get("repeat_mode")
        if mode:
            configs = tuple(cfg for cfg in configs if cfg[2] == mode)
    questions, attempts = read_attempts(root, configs)
    if not attempts:
        raise ValueError("No frozen attempts to score.")
    if (root / "split.json").exists():
        # A prepared GAIA split requires a complete, sealed first-attempt batch.
        # Never fall back to the course labels or silently score a partial rerun.
        from scripts.prepare_gaia import digest, prediction_hashes

        seal = root / "predictions.sha256"
        if not backend or reference_path is None or not seal.is_file():
            raise ValueError("Seal the GAIA batch first, then supply --backend and --references.")
        if seal.read_text() != prediction_hashes(root, backend, [q["task_id"] for q in questions]):
            raise ValueError("Predictions changed after sealing.")
        expected = root / "references.jsonl"
        if (reference_path.resolve() != expected.resolve() or expected.is_symlink()
                or (root / "references.sha256").read_text() != f"{digest(expected.read_bytes())}  references.jsonl\n"):
            raise ValueError("Use the unchanged references exported when sealing this batch.")
    if reference_path is None:
        tasks = {r["task_id"]: r["question"] for r in attempts.values() if not unavailable(r)}
        labels = references(tasks) if tasks else {}
    else:
        # Keep labels away from files that might be presented to a worker.
        if any(reference_path.resolve().is_relative_to((root / d).resolve()) for d in ("inputs", "attempts")):
            raise ValueError("Keep the private references outside inputs and attempts.")
        labels = references({q["task_id"]: q["question"] for q in questions}, reference_path)
    for row in attempts.values():
        if unavailable(row):
            row.update(reference=None, exact_match=None)
            continue
        row["reference"] = labels[row["task_id"]]
        row["exact_match"] = not row["error"] and row["answer"].strip().lower() == row["reference"].lower()
    models = model_names(attempts)
    groups = []
    for model, agent, mode in configs:
        rows = [r for (cfg, _), r in attempts.items() if cfg == (model, agent, mode)]
        groups.append(dict(model=models[model], agent=agent, mode=mode, expected=len(questions), **summarize(rows)))
    write_csv(root / "details.csv", list(attempts.values()))
    write_csv(root / "summary.csv", groups)
    totals = [(backend, models[backend])] if backend else [*models.items(), (None, "All models")]
    for model, name in totals:
        rows = [r for r in attempts.values() if not model or r["backend"] == model]
        expected = len(questions) * sum(not model or cfg[0] == model for cfg in configs)
        groups.append(dict(model=name, agent="all", mode="all", expected=expected, **summarize(rows)))
    with NamedTemporaryFile("w", dir=root, encoding="utf-8", delete=False) as out:
        out.write(markdown(groups, attempts, len(questions), configs, local=reference_path is not None))
    Path(out.name).replace(root / "report.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--backend", choices=("gpt", "qwen"), help="Score only this backend.")
    parser.add_argument("--references", type=Path, help=(
        "Offline JSONL containing task_id, question and answer strings for exactly the selected manifest. "
        "Keep this private file outside inputs and attempts."))
    args = parser.parse_args()
    score(args.directory, backend=args.backend, reference_path=args.references)
