"""Generate a private synthetic transfer set. There is deliberately no model client here."""

import argparse
from datetime import date, timedelta
from io import BytesIO
import json
from itertools import permutations
from pathlib import Path
from random import SystemRandom
import secrets

from openpyxl import Workbook
from PIL import Image, ImageDraw

from .archive import AGENTS, digest, read, write
from .scenarios import recording


def tasks(rng):
    """Emit task, files and independently computable key. Never reuse the workflow probes."""
    colors = ("blue", "purple", "orange", "green", "red", "yellow")
    halls = ("Alder", "Dune", "Marble", "Cedar", "Oak", "Dahlia", "Rose", "Birch")
    names = {"+": "red", "-": "blue", "?": "white", "_": "black"}
    sequences = rng.sample(list(permutations(names)), 4)
    palettes = rng.sample(list(permutations(colors)), 4)
    tickets = rng.sample(range(2000, 8000), 4)
    for variant, offset in enumerate(rng.sample(range(330), 4)):
        day = date(2031, 1, 1) + timedelta(days=offset)
        closed = day + timedelta(days=1)
        while closed.weekday() > 4:
            closed += timedelta(days=1)
        distance = rng.randint(4, 12)
        days = [day + timedelta(days=k) for k in range(1, 35)]
        eligible = [d for d in days if d.weekday() < 5 and d != closed]
        yield ("calendar", f"A request arrives on {day}. Delivery is {distance} working days later. "
               f"Exclude the arrival day, all Saturdays and Sundays, and the office closure on {closed}. "
               "What is the delivery date? Use YYYY-MM-DD.", {}, str(eligible[distance - 1]))

        venues = rng.sample(halls, 3)
        date2 = day + timedelta(days=6)
        as_of = date2 + timedelta(days=(-1, 0, 3, 10)[variant])
        original = f"Effective {day}\nMorning venue: {venues[0]}\nEvening venue: {venues[2]}\n"
        update = f"Effective {date2}\nMorning venue: {venues[1]}\nEvening venue: unchanged\n"
        files = {"first.txt": original.encode(), "revision.txt": update.encode()}
        yield ("revision", f"Use both notices. On {as_of}, where is the morning session? "
               "A change applies from its effective date onward. Give the venue name only.",
               files, venues[0] if as_of < date2 else venues[1])

        # Ranking by a ratio should disagree with ranking by raw volume.
        wb = Workbook()
        ws = wb.active
        ws.title = "Inspections"
        ws.append(["Station", "Inspected", "Accepted"])
        winner, runner, small, low = rng.sample(halls, 4)
        references = [(winner, 40, rng.randint(36, 39)), (runner, 90, rng.randint(59, 75)),
                      (small, 9, 9), (low, 41, rng.randint(16, 29))]
        rng.shuffle(references)
        for row in references:
            ws.append(row)
        buffer = BytesIO()
        wb.save(buffer)
        yield ("ratio", "Among stations with at least 20 inspections, which has the highest acceptance "
               "rate? Use the workbook. Return only the station name.", {"stations.xlsx": buffer.getvalue()},
               winner)

        # An absent approved value and an approved zero are different states.
        ticket = tickets[variant]
        final = (None, 0, rng.randrange(12, 39), None)[variant]
        records = [f"{ticket},proposed,{rng.randrange(40, 100)}", f"{ticket + 1},approved,47"]
        if final is not None:
            records.append(f"{ticket},approved,{final}")
        rng.shuffle(records)
        data = "order,stage,minutes\n" + "\n".join(records) + "\n"
        yield ("eligibility", f"How many minutes were approved for order {ticket}? Use only the register. "
               "Give the integer or return NONE if no approval is recorded.",
               {"register.csv": data.encode()}, "NONE" if final is None else str(final))

        palette = palettes[variant]
        image = Image.new("RGB", (720, 480), "white")
        draw = ImageDraw.Draw(image)
        marker = rng.randrange(3)
        for i, color in enumerate(palette):
            x, y = 240 * (i % 3), 240 * (i // 3)
            shape = draw.ellipse if i == marker else draw.rectangle
            shape((x + 25, y + 25, x + 215, y + 215), fill=color)
        png = BytesIO()
        image.save(png, "PNG")
        yield ("layout", "What color is the square directly below the circle in this diagram? "
               "Use a single color name.", {"tiles.png": png.getvalue()}, palette[marker + 3])

        sequence = sequences[variant]
        index = rng.randrange(1, len(sequence))
        clip = recording("".join(c * 2 for c in sequence), "red")
        yield ("sequence", "The clip shows four solid colors in succession, each for two seconds. "
               f"Which color appears immediately before {names[sequence[index]]}? Give one color name.",
               {"sequence.mp4": clip}, names[sequence[index - 1]])


def build(root: Path):
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    public = root / "inputs"
    private = root / "private"
    public.mkdir(mode=0o700)
    private.mkdir(mode=0o700)
    rng = SystemRandom()
    entries = list(tasks(rng))
    if len({(q, tuple(files.items())) for _, q, files, _ in entries}) != len(entries):
        raise ValueError("Duplicate transfer task.")
    rng.shuffle(entries)
    catalog, key = {}, {}
    for family, question, files, answer in entries:
        uid = secrets.token_hex(8)
        folder = public / uid
        folder.mkdir()
        for name, contents in files.items():
            (folder / name).write_bytes(contents)
        catalog[uid] = dict(question=question, files={k: digest(v) for k, v in files.items()})
        key[uid] = dict(family=family, answer=answer)
    inventory = write(public / "tasks.json", catalog)
    checksum = write(private / "references.json", key)
    write(root / "manifest.json", dict(inputs=inventory, references=checksum))
    print(f"Prepared {len(catalog)} tasks. Input fingerprint {inventory}.")


def inventory(root: Path):
    manifest = json.loads((root / "manifest.json").read_bytes())
    catalog = read(root / "inputs/tasks.json", manifest["inputs"])
    for uid, item in catalog.items():
        for name, checksum in item["files"].items():
            if digest((root / "inputs" / uid / name).read_bytes()) != checksum:
                raise ValueError(f"Changed input {uid}/{name}.")
    return manifest, catalog


def freeze(root: Path, predictions: Path):
    """Require one pair per task. Never load the reference key during collection."""
    manifest, catalog = inventory(root)
    report = json.loads(predictions.read_bytes())
    if report["inputs"] != manifest["inputs"]:
        raise ValueError("Wrong task set.")
    expected = {(uid, agent) for uid in catalog for agent in AGENTS}
    actual = {(row["id"], row["agent"]) for row in report["predictions"]}
    if expected != actual or len(report["predictions"]) != len(expected):
        raise ValueError("Missing or repeated agent predictions.")
    for row in report["predictions"]:
        if not isinstance(row["answer"], str) or type(row["verified"]) is not bool:
            raise ValueError("Predictions require a string answer and boolean verified field.")
    checksum = write(root / "predictions.json", report)
    write(root / "seal.json", dict(predictions=checksum, **manifest))
    print(f"Sealed {len(expected)} predictions ({checksum}).")


def grade(root: Path):
    manifest, catalog = inventory(root)
    seal = json.loads((root / "seal.json").read_bytes())
    if any(seal[k] != value for k, value in manifest.items()):
        raise ValueError("The task set changed after predictions were frozen.")
    predictions = read(root / "predictions.json", seal["predictions"])
    key = read(root / "private/references.json", manifest["references"])
    results = []
    for row in predictions["predictions"]:
        expected = key[row["id"]]
        match = row["answer"].strip().casefold() == expected["answer"].casefold()
        results.append(dict(id=row["id"], agent=row["agent"], family=expected["family"], matched=match,
                            wrong_approval=row["verified"] and not match,
                            correct_unapproved=not row["verified"] and match))
    write(root / "scores.json", results)
    for agent in AGENTS:
        hits = sum(r["matched"] for r in results if r["agent"] == agent)
        print(f"{agent} matched {hits}/{len(catalog)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "freeze", "grade"):
        command = commands.add_parser(name)
        command.add_argument("folder", type=Path)
        if name == "freeze":
            command.add_argument("predictions", type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.folder, args.predictions)
    elif args.command == "build":
        build(args.folder)
    else:
        grade(args.folder)


if __name__ == "__main__":
    main()
