"""Filling a token budget with the context that earns it.

A context window is a knapsack: every chunk costs tokens and is worth something, and the budget is smaller than the
total. Two shortcuts are common and both are wrong in a way that is easy to measure.

Taking chunks in the order they were retrieved ignores cost: one long, marginally relevant document can consume the
budget that four short, highly relevant ones needed.

Taking the highest relevance regardless of size does the same thing more politely.

So the packer solves the problem it actually has - maximise total relevance under a token budget - exactly when the
number of chunks is small enough to afford it, and greedily by value per token when it is not. The gap between the
two is measured, not asserted: see the tests, which compare the greedy result against the exact optimum on random inputs
and report how far off it is.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass

__all__ = ["Chunk", "greedy_pack", "optimal_value", "pack", "value_of"]


@dataclass(frozen=True)
class Chunk:
    """A piece of context: what it costs, what it is worth, and what it says."""

    id: str
    tokens: int
    relevance: float
    text: str = ""

    def __post_init__(self) -> None:
        if self.tokens < 1:
            raise ValueError(f"{self.id}: a chunk must cost at least one token")
        if self.relevance < 0:
            raise ValueError(f"{self.id}: relevance cannot be negative")


def value_of(chunks: list[Chunk]) -> float:
    """Total relevance of a selection. This is the objective, and every comparison uses it."""
    return sum(chunk.relevance for chunk in chunks)


def greedy_pack(chunks: list[Chunk], budget: int, *, by_density: bool = True) -> list[Chunk]:
    """Fill the budget in order of value per token, skipping anything that no longer fits.

    Value per token rather than value, because the budget is the constraint: a chunk worth 1.0 that costs 900 tokens is
    a worse purchase than one worth 0.9 that costs 90, whenever there is anything else to spend on.
    """
    if budget < 0:
        raise ValueError("budget cannot be negative")
    ordered = sorted(
        chunks,
        key=(lambda chunk: (chunk.relevance / chunk.tokens, chunk.relevance))
        if by_density
        else (lambda c: c.relevance),
        reverse=True,
    )
    chosen: list[Chunk] = []
    remaining = budget
    for chunk in ordered:
        if chunk.tokens <= remaining:
            chosen.append(chunk)
            remaining -= chunk.tokens
    return chosen


def optimal_value(chunks: list[Chunk], budget: int) -> float:
    """The best total relevance any selection can reach. Exact, and exponential in the number of chunks.

    Used as the yardstick for the greedy packer on small inputs, and as the packer itself when the input is small enough
    that the exact answer is cheaper than being wrong.
    """
    if budget < 0:
        raise ValueError("budget cannot be negative")
    best = [0.0] * (budget + 1)
    for chunk in chunks:
        for capacity in range(budget, chunk.tokens - 1, -1):
            candidate = best[capacity - chunk.tokens] + chunk.relevance
            if candidate > best[capacity]:
                best[capacity] = candidate
    return best[budget]


_MAX_EXACT_CHUNKS = 32  # the selection is carried as a bit per chunk, in one 32-bit word per capacity


def pack(chunks: list[Chunk], budget: int, *, exact_above: int = 24) -> list[Chunk]:
    """Pack the budget, exactly when that is affordable and greedily when it is not.

    The threshold is where the dynamic program (budget x chunks operations) stops being cheaper than the greedy pass.
    It is a judgement, so it is a parameter, and it is capped at the width of the bitmask the exact pass uses.
    The tests pin the properties that matter: never over budget, and never worse than greedy.
    """
    if budget < 0:
        raise ValueError("budget cannot be negative")
    if len(chunks) <= min(exact_above, _MAX_EXACT_CHUNKS):
        return _exact_pack(chunks, budget)
    return greedy_pack(chunks, budget)


def _exact_pack(chunks: list[Chunk], budget: int) -> list[Chunk]:
    """The dynamic program, carrying the selection as a bitmask per capacity.

    A table of one selection list per capacity would cost a Python list for every token in the budget, which is tens of
    megabytes for a large window. One word per capacity says the same thing: 32 chunks at most, four bytes per capacity,
    and no reconstruction step to get wrong.
    """
    if len(chunks) > _MAX_EXACT_CHUNKS:
        raise ValueError(f"exact packing takes at most {_MAX_EXACT_CHUNKS} chunks")
    best = array("d", [0.0]) * (budget + 1)
    taken = array("I", [0]) * (budget + 1)
    for index, chunk in enumerate(chunks):
        bit = 1 << index
        for capacity in range(budget, chunk.tokens - 1, -1):
            candidate = best[capacity - chunk.tokens] + chunk.relevance
            if candidate > best[capacity]:
                best[capacity] = candidate
                taken[capacity] = taken[capacity - chunk.tokens] | bit
    mask = taken[budget]
    return [chunk for index, chunk in enumerate(chunks) if mask >> index & 1]
