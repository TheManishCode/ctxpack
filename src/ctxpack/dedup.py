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

from ctxpack.budget import Chunk

__all__ = ["deduplicate", "jaccard", "shingles"]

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


def deduplicate(chunks: list[Chunk], *, threshold: float = 0.8) -> list[Chunk]:
    """Keep the best copy of each near-duplicate group, preserving the order of the survivors.

    ``threshold`` is the Jaccard overlap above which two chunks count as the same passage. It is a parameter because the
    right value depends on how the text is chunked. Chunks without text are kept: they give no evidence of a match.
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    ordered = sorted(range(len(chunks)), key=lambda index: (-chunks[index].relevance, chunks[index].tokens))
    kept: list[int] = []
    kept_shingles: list[set[str]] = []
    for index in ordered:
        current = shingles(chunks[index].text)
        if current and any(jaccard(current, existing) >= threshold for existing in kept_shingles):
            continue
        kept.append(index)
        if current:
            kept_shingles.append(current)
    return [chunks[index] for index in sorted(kept)]
