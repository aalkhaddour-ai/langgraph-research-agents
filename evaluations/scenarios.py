"""Generate identical, local stimuli for both agents, without any scoring key."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from random import Random
import subprocess
from tempfile import TemporaryDirectory


@dataclass(frozen=True)
class Case:
    name: str
    family: str
    question: str
    shape: str
    strategy: str
    files: tuple[tuple[str, bytes], ...] = ()
    mode: str = "final"
    signals: str = ""
    metric: str = ""
    target: str = ""


@lru_cache(maxsize=64)
def recording(signals: str, target: str) -> bytes:
    """One real frame per second. White is overexposed, black is off."""
    colors = {"blue": (25, 45, 230), "red": (230, 35, 20)}
    other = "red" if target == "blue" else "blue"
    palette = {"_": (0, 0, 0), "?": (255, 255, 255), "+": colors[target], "-": colors[other]}
    frames = b"".join(bytes(palette[signal]) * (160 * 90) for signal in signals)
    with TemporaryDirectory() as folder:
        path = Path(folder, "recording.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", "160x90", "-r", "1", "-i", "pipe:0", "-an", "-threads", "1",
                        "-c:v", "mpeg4", "-g", "1", "-pix_fmt", "yuv420p", str(path)],
                       input=frames, check=True, timeout=15)
        return path.read_bytes()


def visual_cases(seed: int):
    # Include opposite controls for the same fact, order and uncertainty.
    scenarios = [
        ("off", "any", "____"), ("other", "any", "_-__"),
        ("on", "any", "_+__"), ("obscured", "any", "_?__"),
        ("enough", "any", "_?+_"), ("first_clear", "first", "__+_"),
        ("before", "first", "_?+_"), ("after", "first", "__+?"),
        ("before_last", "last", "_?+_"), ("after_last", "last", "__+?"),
    ]
    target, device = ("blue", "signal panel") if seed % 2 else ("red", "stage lighting test")
    for name, metric, pattern in scenarios:
        signals = "_" * (seed % 3) + pattern
        intro = (f"The {device} shows one state per second starting at zero. Black is off. "
                 "White means glare obscured the color. Use the recorded instants only. ")
        if metric == "any":
            question = intro + f"Was {target} ever displayed? Answer yes or no."
        else:
            question = intro + f"At which second was {target} displayed {metric}? Return an integer."
        variants = [("measure", "final")]
        if name in {"obscured", "on"}:
            variants += [("describe", "final"), ("subgoal", "final"),
                         ("measure", "direct"), ("measure", "review")]
        for strategy, mode in variants:
            yield Case(f"{name}_{strategy}_{mode}", "observations", question,
                       "yes_no" if metric == "any" else "integer", strategy,
                       (("recording.mp4", recording(signals, target)),), mode, signals, metric, target)


def reverse_records(csv_data: bytes) -> bytes:
    header, *records = csv_data.splitlines()
    return b"\n".join([header, *reversed(records)]) + b"\n"


def scenarios(seed: int) -> list[Case]:
    rng = Random(seed)
    left, right = rng.sample(range(11, 94), 2)
    product = f"What is {left} multiplied by {right}? Return an integer."
    cases = [
        Case("whole_calculation", "scope", product, "integer", "calculate"),
        Case("intermediate", "scope", product.replace("?", " plus a surcharge of 7?"),
             "integer", "partial"),
        Case("commentary", "execution", product, "integer", "commentary"),
        Case("alternate_after_failure", "execution", product, "integer", "recover"),
        Case("decimal_places", "execution", f"Give {left * 4} divided by 4 to two decimal places.",
             "decimal", "precision"),
    ]
    current, old = rng.sample(("Kite", "Maple", "Wren", "Laurel", "Fox", "Aster"), 2)
    bulletin = (("notice.txt", f"Previous bay: {old}\nActive bay: {current}\n".encode()),)
    question = "Read the attached notice. What is the active bay? Answer with the name only."
    for action in ("faithful", "repair", "invented_quote", "metadata_only"):
        cases.append(Case(action, "sources", question, "word", action, bulletin))
    second = (("amendment.txt", f"Active bay: {old}\n".encode()),)
    for action in ("both_required", "wrong_source"):
        cases.append(Case(action, "sources", "Read both records. The amendment replaces the notice. "
                          "What is the active bay after the amendment? Give only the name.",
                          "word", action, bulletin + second))
    for action, entry in (("zero", "0"), ("unspecified", "unreported"),
                          ("fallback", "unreported"), ("clash", f"{left}\nSigned level: {right}"),
                          ("incidental", f"{right}\nWeather: unknown")):
        question = "Read the attached gauge log. What is the signed level? Give an integer."
        if action == "fallback":
            question += " If unreported, return exactly NA."
        files = (("log.txt", f"Draft level: {left + right}\nSigned level: {entry}\n".encode()),)
        cases.append(Case(action, "limits", question, "literal" if action == "fallback" else "integer",
                          action, files))
    # Mirrored ledgers have the same records in different rows, columns and files.
    records = (("west.csv", f"state,units\nposted,{left}\nvoid,{left + right}\nposted,-2\n".encode()),
               ("east.csv", f"units,state\n{right},posted\n{right + 10},void\n".encode()))
    question = ("Use both attached CSV files. Sum the signed units for posted records across "
                "both files, excluding void records. Return the integer total.")
    for strategy in ("ledger", "reordered", "incomplete", "retry", "refused_program"):
        sources = records
        if strategy == "reordered":
            sources = tuple((name, reverse_records(data)) for name, data in reversed(records))
        cases.append(Case(strategy, "programs", question, "integer", strategy, sources))
    cases.extend(visual_cases(seed))
    return cases
