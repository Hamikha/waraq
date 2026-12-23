import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from .cli import options, start
from .reader import read_file


LETTERS = str.maketrans({
    "\u064a": "\u06cc", "\u0649": "\u06cc", "\u0643": "\u06a9", "\u0647": "\u06c1",
    "\u06c0": "\u06c1", "\u06c2": "\u06c1", "\u0629": "\u06c1", "\u0640": "",
})
MARKS = re.compile(r"[\u200d\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
JOINERS = re.compile(r"\u200c+")
LOOSE_JOINER = re.compile(r"(?<=\s)\u200c|\u200c(?=\s)")


def normalize(text):
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\u06cc\u0654", "\u0626").replace("\u06d3", "\u0626\u06d2").replace("\u06e1", "\u0652")
    text = MARKS.sub("", text.translate(LETTERS))
    text = LOOSE_JOINER.sub("", JOINERS.sub("\u200c", text))
    return re.sub(r"\s+", " ", text).strip()


def rates(pairs):
    totals = [0, 0, 0, 0]
    for reference, reading in pairs:
        a, b = normalize(reference), normalize(reading)
        totals[0] += Levenshtein.distance(a, b)
        totals[1] += len(a)
        totals[2] += Levenshtein.distance(a.split(), b.split())
        totals[3] += len(a.split())
    if not totals[1]:
        raise ValueError("The references are empty")
    return 100 * totals[0] / totals[1], 100 * totals[2] / totals[3]


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="waraq-score", description="Measure CER and WER on labeled images.")
    parser.add_argument("labels", type=Path, help='JSONL file, one {"image": "path", "text": "reference"} per line')
    parser.add_argument("--save", type=Path, help="write the readings to this JSONL file")
    options(parser)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.labels.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not rows:
        raise SystemExit("No labels found")
    readings = []
    with start(args) as reader:
        for number, row in enumerate(rows, 1):
            readings.append(read_file(reader, args.labels.parent / row["image"])["text"])
            print(f"\r{number}/{len(rows)}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    if args.save:
        lines = (json.dumps(dict(row, reading=text), ensure_ascii=False) for row, text in zip(rows, readings))
        args.save.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cer, wer = rates((row["text"], text) for row, text in zip(rows, readings))
    print(f"{len(rows)} images, CER {cer:.2f}%, WER {wer:.2f}%")


if __name__ == "__main__":
    main()
