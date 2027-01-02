"""Pack a JSON inventory of retrieved context into a token budget."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from ctxpack.budget import Chunk, pack_report, value_of
from ctxpack.dedup import deduplicate_with_matches

_MAX_BUDGET = 262_144


def _load_chunks(path: Path) -> list[Chunk]:
    try:
        return _load_chunks_from(path)
    except ValueError as error:
        # A decode error and a record error both named no file, so a caller with more than one input could not tell
        # which one to open.
        raise ValueError(f"{path}: {error}") from error


def _load_chunks_from(path: Path) -> list[Chunk]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("the input must be a JSON array of context records")
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for index, row in enumerate(raw, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"record {index}: expected an object")
        identifier, tokens, relevance, text = (
            row.get("id"),
            row.get("tokens"),
            row.get("relevance"),
            row.get("text", ""),
        )
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError(f"record {index}: id must be a non-empty string")
        if identifier in seen:
            raise ValueError(f"record {index}: duplicate id {identifier!r}")
        if type(tokens) is not int or tokens < 1:
            raise ValueError(f"record {index}: tokens must be a positive integer")
        if isinstance(relevance, bool) or not isinstance(relevance, (float, int)):
            raise ValueError(f"record {index}: expected a non-negative finite relevance score")
        if not math.isfinite(relevance) or relevance < 0:
            raise ValueError(f"record {index}: expected a non-negative finite relevance score")
        if not isinstance(text, str):
            raise ValueError(f"record {index}: text must be a string")
        seen.add(identifier)
        chunks.append(Chunk(identifier, tokens, float(relevance), text))
    return chunks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ctxpack", description=__doc__)
    parser.add_argument("source", type=Path, help="JSON array with id, tokens, relevance, and optional text")
    parser.add_argument("--budget", required=True, type=int, help=f"maximum total tokens (0 to {_MAX_BUDGET})")
    parser.add_argument("--dedup-threshold", type=float, help="opt in to text deduplication at this overlap threshold")
    parser.add_argument(
        "--reserve",
        type=int,
        default=0,
        help="tokens to leave free for the answer, taken out of the budget",
    )
    parser.add_argument(
        "--min-relevance",
        type=float,
        default=None,
        help="ignore chunks scoring below this relevance, however little they cost",
    )
    parser.add_argument("--explain", action="store_true", help="include why each unselected chunk was left out")
    parser.add_argument(
        "--format",
        choices=("json", "text"),
        default="json",
        help="write the report as JSON, or write the selected chunks' text as the prompt it describes",
    )
    args = parser.parse_args(argv)
    try:
        if not 0 <= args.budget <= _MAX_BUDGET:
            raise ValueError(f"budget must be between 0 and {_MAX_BUDGET}")
        if args.reserve < 0:
            raise ValueError("reserve cannot be negative")
        if args.reserve > args.budget or (args.reserve == args.budget and args.budget > 0):
            raise ValueError(f"reserve ({args.reserve}) must be smaller than the budget ({args.budget})")
        spendable = args.budget - args.reserve
        if args.explain and args.format != "json":
            raise ValueError("--explain writes the report as JSON, so it cannot be combined with --format text")
        if args.min_relevance is not None and not 0 <= args.min_relevance < math.inf:
            raise ValueError("min-relevance must be a non-negative finite score")
        chunks = _load_chunks(args.source)
        position = {chunk.id: index for index, chunk in enumerate(chunks)}
        floored: list[Chunk] = []
        if args.min_relevance is not None:
            # A chunk below the floor is noise however cheap it is: the packer fills the budget, and filling it with
            # something barely related is worse than leaving the room empty.
            floored = [chunk for chunk in chunks if chunk.relevance < args.min_relevance]
            chunks = [chunk for chunk in chunks if chunk.relevance >= args.min_relevance]
        removals: list[dict[str, str | float]] = []
        duplicates: list[tuple[Chunk, str]] = []
        if args.dedup_threshold is not None:
            dedup = deduplicate_with_matches(chunks, threshold=args.dedup_threshold)
            chunks = list(dedup.kept)
            removals = [
                {"removed": match.removed.id, "kept": match.kept.id, "similarity": match.similarity}
                for match in dedup.matches
            ]
            duplicates = [
                (match.removed, f"duplicate of {match.kept.id} (similarity {match.similarity:.2f})")
                for match in dedup.matches
            ]
        chosen, rejected = pack_report(chunks, min(spendable, sum(chunk.tokens for chunk in chunks)))
        document: dict[str, object] = {
            "selected_ids": [chunk.id for chunk in chosen],
            "budget": args.budget,
            "used_tokens": sum(chunk.tokens for chunk in chosen),
            "reserved": args.reserve,
            "relevance": value_of(chosen),
            "removed_duplicates": removals,
        }
        if args.explain:
            rejected_rows: list[dict[str, object]] = (
                [
                    {
                        "id": rejection.chunk.id,
                        "tokens": rejection.chunk.tokens,
                        "relevance": rejection.chunk.relevance,
                        "reason": rejection.reason,
                    }
                    for rejection in rejected
                ]
                + [
                    {
                        "id": chunk.id,
                        "tokens": chunk.tokens,
                        "relevance": chunk.relevance,
                        "reason": f"below the relevance floor {args.min_relevance}",
                    }
                    for chunk in floored
                ]
                + [
                    {
                        "id": chunk.id,
                        "tokens": chunk.tokens,
                        "relevance": chunk.relevance,
                        "reason": reason,
                    }
                    for chunk, reason in duplicates
                ]
            )
            # the input's own order: the report is read next to the file it describes
            document["rejected"] = sorted(rejected_rows, key=lambda row: position[str(row["id"])])
        if args.format == "text":
            order = position
            empty = [chunk.id for chunk in chosen if not chunk.text.strip()]
            if empty:
                raise ValueError(
                    "these selected chunks carry no text, so the prompt would silently lose them: "
                    + ", ".join(sorted(empty))
                )
            # The caller's own order, not the packer's: a prompt reads as a sequence, and the sequence is theirs.
            report = "\n\n".join(chunk.text for chunk in sorted(chosen, key=lambda chunk: order[chunk.id]))
            # The prompt is the whole of stdout, so what was dropped from it is said on stderr: a chunk removed as a
            # duplicate or by the floor is otherwise simply absent, with nothing to say it was ever there.
            if removals:
                print(f"ctxpack: {len(removals)} duplicate chunk(s) removed", file=sys.stderr)
            if floored:
                print(
                    f"ctxpack: {len(floored)} below the relevance floor {args.min_relevance}",
                    file=sys.stderr,
                )
        else:
            report = json.dumps(document, allow_nan=False)
    except (OSError, ValueError, OverflowError) as error:
        print(f"ctxpack: {error}", file=sys.stderr)
        return 2
    if report:
        print(report)  # a prompt with nothing in it is no output, so a redirect to a file gives an empty file
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
