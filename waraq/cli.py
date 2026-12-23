import argparse
import json
import sys
from pathlib import Path

from .files import load
from .reader import read_file


IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def collect(inputs):
    pages = []
    for item in map(Path, inputs):
        if item.is_dir():
            pages += [(path, path.relative_to(item)) for path in sorted(item.rglob("*"))
                      if path.is_file() and path.suffix.lower() in IMAGES]
        elif item.is_file():
            pages.append((item, Path(item.name)))
        else:
            raise SystemExit(f"Not found: {item}")
    if not pages:
        raise SystemExit("No images found")
    return pages


def targets(pages, folder):
    names = [folder / name.with_name(name.name + ".txt") for _, name in pages]
    if len(set(names)) != len(names):
        raise SystemExit("Two images share a name. Read them in separate runs or put them in one folder.")
    return names


def options(parser):
    parser.add_argument("--model", help="path to a GGUF model, instead of the published one")
    parser.add_argument("--projector", help="path to its mmproj GGUF")
    parser.add_argument("--server", help="path to llama-server")
    parser.add_argument("--log", help="write the llama-server log to this file")


def start(args):
    if bool(args.model) != bool(args.projector):
        raise SystemExit("--model and --projector go together")
    try:
        return load(args.model, args.projector, args.server, args.log)
    except FileNotFoundError as error:
        raise SystemExit(str(error))


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="waraq", description="Read printed Urdu from images.")
    parser.add_argument("images", nargs="+", help="image files or folders")
    parser.add_argument("--out", type=Path, help="save one .txt per image in this folder")
    parser.add_argument("--json", action="store_true", help="print one JSON record per image")
    options(parser)
    args = parser.parse_args()
    pages = collect(args.images)
    files = targets(pages, args.out) if args.out else [None] * len(pages)
    failed = 0
    with start(args) as reader:
        for number, ((path, _), target) in enumerate(zip(pages, files), 1):
            try:
                result = read_file(reader, path)
            except (OSError, ValueError) as error:
                if reader.process.poll() is not None:
                    raise
                failed += 1
                print(f"Skipped {path}: {error}", file=sys.stderr, flush=True)
                continue
            if target:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(result["text"] + "\n", encoding="utf-8")
                print(f"{number}/{len(pages)} {target}", file=sys.stderr, flush=True)
            if args.json:
                print(json.dumps(dict(image=str(path), **result), ensure_ascii=False), flush=True)
            elif not target:
                if len(pages) > 1:
                    print(f"\n{path}", file=sys.stderr, flush=True)
                print(result["text"], flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
