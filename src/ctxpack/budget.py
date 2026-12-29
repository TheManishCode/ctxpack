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

__all__ = ["Chunk", "Rejection", "greedy_pack", "improve_pack", "optimal_value", "pack", "pack_report", "value_of"]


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


def improve_pack(chunks: list[Chunk], budget: int) -> list[Chunk]:
    """Greedy first, then repairs: take anything that still fits, swap one chunk for a better pair, or buy one valuable
    chunk by giving up two cheaper ones.

    Greedy commits to its first choices and never revisits them, so one chunk that fills most of the budget can leave a
    remainder too small for anything else while two smaller chunks would have fitted. The repair looks one step ahead:
    a swap is taken when the chunk coming in, plus the best chunk that then fits, is worth more than the one going out.
    Taking a chunk that already fits always is. So the result is never worse than the greedy pass, and the tests check
    that on random inputs. The swap search looks at the largest selections and the most valuable spare chunks rather
    than every pair, which keeps it linear-ish in practice; this is a repair, not a second solver.
    """
    if budget < 0:
        raise ValueError("budget cannot be negative")
    kept = {id(chunk) for chunk in greedy_pack(chunks, budget)}
    chosen = {index: chunk for index, chunk in enumerate(chunks) if id(chunk) in kept}
    spare = [index for index, chunk in enumerate(chunks) if id(chunk) not in kept]
    used = sum(chunk.tokens for chunk in chosen.values())
    for _ in range(len(chunks) + 1):
        fits = [index for index in spare if chunks[index].tokens <= budget - used]
        if fits:
            best = max(
                fits, key=lambda index: (chunks[index].relevance / chunks[index].tokens, chunks[index].relevance)
            )
            chosen[best] = chunks[best]
            spare.remove(best)
            used += chunks[best].tokens
            continue
        leaving_pool = sorted(chosen, key=lambda index: chunks[index].tokens, reverse=True)[:32]
        entering_pool = sorted(spare, key=lambda index: chunks[index].relevance, reverse=True)[:32]
        swap = None
        for leaving in leaving_pool:
            room = budget - used + chunks[leaving].tokens
            for entering in entering_pool:
                if chunks[entering].tokens > room:
                    continue
                room_after = room - chunks[entering].tokens
                follow = max(
                    (
                        chunks[index].relevance
                        for index in spare
                        if index != entering and chunks[index].tokens <= room_after
                    ),
                    default=0.0,
                )
                gain = chunks[entering].relevance - chunks[leaving].relevance + follow
                if gain > 1e-12 and (swap is None or gain > swap[0]):
                    swap = (gain, leaving, entering)
        if swap is None:
            # Nothing improves one-for-one, so try buying one valuable chunk by giving up two cheaper ones. The fill
            # step at the top of the next pass then spends whatever room is left.
            pair = None
            for entering in entering_pool:
                need = used + chunks[entering].tokens - budget
                if need <= 0:
                    continue
                cheapest = sorted(chosen, key=lambda index: chunks[index].relevance)[:16]
                for first in range(len(cheapest)):
                    for second in range(first + 1, len(cheapest)):
                        a, b = cheapest[first], cheapest[second]
                        if chunks[a].tokens + chunks[b].tokens < need:
                            continue
                        gain = chunks[entering].relevance - chunks[a].relevance - chunks[b].relevance
                        if gain > 1e-12 and (pair is None or gain > pair[0]):
                            pair = (gain, a, b, entering)
            if pair is None:
                break
            _, a, b, entering = pair
            used += chunks[entering].tokens - chunks[a].tokens - chunks[b].tokens
            del chosen[a]
            del chosen[b]
            chosen[entering] = chunks[entering]
            spare.remove(entering)
            spare.append(a)
            spare.append(b)
            continue
        _, leaving, entering = swap
        used += chunks[entering].tokens - chunks[leaving].tokens
        del chosen[leaving]
        chosen[entering] = chunks[entering]
        spare.remove(entering)
        spare.append(leaving)
    return [chosen[index] for index in sorted(chosen)]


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

    The threshold is where the dynamic program (budget x chunks operations) stops being cheaper than the greedy pass,
    which is then repaired by a few swaps.
    It is a judgement, so it is a parameter, and it is capped at the width of the bitmask the exact pass uses.
    The tests pin the properties that matter: never over budget, and never worse than greedy.
    """
    if budget < 0:
        raise ValueError("budget cannot be negative")
    if len(chunks) <= min(exact_above, _MAX_EXACT_CHUNKS):
        return _exact_pack(chunks, budget)
    return improve_pack(chunks, budget)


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


@dataclass(frozen=True)
class Rejection:
    """A chunk that did not make the selection, and the reason a person would give for it."""

    chunk: Chunk
    reason: str


def pack_report(chunks: list[Chunk], budget: int, *, exact_above: int = 24) -> tuple[list[Chunk], list[Rejection]]:
    """The selection and, for every chunk left out, why: it cannot fit at all, or the budget was spent elsewhere.

    "Why was my best passage dropped" is the question a packing step gets asked, and the selection alone cannot answer
    it. The reasons are the two the packer actually applies: a chunk that costs more than the whole budget can never be
    taken, and everything else was left out because the budget was spent on other chunks.
    """
    chosen = pack(chunks, budget, exact_above=exact_above)
    kept = {id(chunk) for chunk in chosen}
    rejected = [
        Rejection(chunk, "costs more than the whole budget" if chunk.tokens > budget else "no room left")
        for chunk in chunks
        if id(chunk) not in kept
    ]
    return chosen, rejected
