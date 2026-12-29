"""Ask questions about a PDF: uv run python -m scripts.ask"""

import argparse
import sys
from pathlib import Path

from openai import OpenAIError

from app.core.config import settings
from app.services import rag


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=settings.data_dir / "resume.pdf")
    parser.add_argument("--sources", action="store_true", help="show excerpts used")
    args = parser.parse_args()
    if not args.file.is_file():
        print(f"No file at {args.file}", file=sys.stderr)
        return 1

    try:
        index = rag.Index(rag.load_chunks(args.file.read_bytes()))
    except OpenAIError as error:
        print(f"Sarvam request failed: {error}", file=sys.stderr)
        return 1
    print(f"Loaded {args.file.name}: {len(index.chunks)} chunks. Type exit to quit.")

    while True:
        try:
            question = input("\n> ").strip()
            if question in {"exit", "quit"}:
                return 0
            if not question:
                continue
            excerpts = index.search(question)
            print(rag.answer(question, excerpts))
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        except OpenAIError as error:
            print(f"Sarvam request failed: {error}", file=sys.stderr)
            continue
        if args.sources:
            for number, text in enumerate(excerpts, start=1):
                print(f"\n[{number}] {text}")


if __name__ == "__main__":
    sys.exit(main())
