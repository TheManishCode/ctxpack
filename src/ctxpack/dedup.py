"""Collapsing near-duplicate context before it is paid for twice.

Retrieval returns the same passage from several places: a changelog quoted in a blog post, a paragraph repeated in a
README and a wiki page, the same function shown in two files. Each copy costs its tokens and adds nothing, so the budget
is spent twice for one fact - and the second copy is often scored as if it were new evidence.

The comparison is Jaccard similarity over token shingles, which is cheap, exact for a given shingle width, and needs no
model. Two passages that share most of their five-token runs are the same passage for the purpose of a context window.

The rule for which copy survives matters: the highest-relevance one, because the copy that scored best is the one the
retrieval step thought answered the question. On equal relevance, prefer the lower token cost.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from ctxpack.budget import Chunk

__all__ = ["Deduplication", "Match", "deduplicate", "deduplicate_with_matches", "jaccard", "shingles"]

_SHINGLE = 5


def shingles(text: str, width: int = _SHINGLE) -> set[str]:
    """The set of ``width``-token runs in the text. Short texts fall back to their whole token set."""
    tokens = text.lower().split()
    if not tokens:
        return set()
    if len(tokens) < width:
        return {" ".join(tokens)}
    return {" ".join(tokens[start : start + width]) for start in range(len(tokens) - width + 1)}


def jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    """Overlap of two sets, from 0 to 1."""
    first, second = set(left), set(right)
    if not first and not second:
        return 1.0
    union = first | second
    return len(first & second) / len(union)


@dataclass(frozen=True)
class Match:
    """A removed chunk, the retained chunk it matched directly, and their shingle overlap."""

    removed: Chunk
    kept: Chunk
    similarity: float


@dataclass(frozen=True)
class Deduplication:
    """Survivors and the reasons for removals, both listed in input order."""

    kept: tuple[Chunk, ...]
    matches: tuple[Match, ...]


def deduplicate(chunks: list[Chunk], *, threshold: float = 0.8) -> list[Chunk]:
    """Return the surviving chunks in input order."""
    return list(deduplicate_with_matches(chunks, threshold=threshold).kept)


def deduplicate_with_matches(chunks: list[Chunk], *, threshold: float = 0.8) -> Deduplication:
    """Use the first retained copy at or above the threshold to explain each removal.

    Matches record direct shingle overlap, not a claim that the passages mean the same thing.
    Chunks without text are kept because they give no evidence of a match.
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    ordered = sorted(range(len(chunks)), key=lambda index: (-chunks[index].relevance, chunks[index].tokens))
    kept: list[int] = []
    kept_shingles: list[tuple[int, set[str]]] = []
    matches: dict[int, Match] = {}
    for index in ordered:
        current = shingles(chunks[index].text)
        if current:
            for previous, existing in kept_shingles:
                similarity = jaccard(current, existing)
                if similarity >= threshold:
                    matches[index] = Match(chunks[index], chunks[previous], similarity)
                    break
            if index in matches:
                continue
            kept_shingles.append((index, current))
        kept.append(index)
    return Deduplication(
        tuple(chunks[index] for index in sorted(kept)), tuple(matches[index] for index in sorted(matches))
    )
