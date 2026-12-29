"""The packer's claim is a value under a budget, so every test checks both numbers."""

import random

import pytest

from ctxpack.budget import Chunk, _exact_pack, greedy_pack, improve_pack, optimal_value, pack, pack_report, value_of


def _chunks(count: int, seed: int) -> list[Chunk]:
    rng = random.Random(seed)
    return [
        Chunk(id=f"c{i}", tokens=rng.randint(1, 200), relevance=round(rng.uniform(0, 1), 3), text=f"chunk {i}")
        for i in range(count)
    ]


def test_the_packer_never_exceeds_the_budget():
    chunks = _chunks(40, seed=1)
    for budget in (0, 1, 50, 500, 5000):
        assert sum(chunk.tokens for chunk in pack(chunks, budget)) <= budget


def test_an_empty_budget_selects_nothing():
    assert pack(_chunks(5, seed=2), 0) == []


def test_value_per_token_beats_value_alone():
    # The expensive chunk is worth more but costs nine times as much; the budget fits the cheap ones instead.
    chunks = [
        Chunk(id="big", tokens=900, relevance=1.0),
        Chunk(id="a", tokens=100, relevance=0.4),
        Chunk(id="b", tokens=100, relevance=0.4),
        Chunk(id="c", tokens=100, relevance=0.4),
    ]
    assert value_of(pack(chunks, 300)) == pytest.approx(1.2)


def test_the_exact_pack_matches_brute_force_on_small_inputs():
    chunks = _chunks(8, seed=3)
    budget = 400
    best = 0.0
    for mask in range(1 << len(chunks)):
        selection = [chunks[i] for i in range(len(chunks)) if mask >> i & 1]
        if sum(chunk.tokens for chunk in selection) <= budget:
            best = max(best, value_of(selection))
    assert value_of(pack(chunks, budget)) == pytest.approx(best)


def test_the_exact_pack_reaches_the_optimum_value():
    chunks = _chunks(12, seed=4)
    budget = 700
    assert value_of(pack(chunks, budget)) == pytest.approx(optimal_value(chunks, budget))


def test_greedy_is_never_better_than_exact_and_is_usually_close():
    ratios = []
    for seed in range(20):
        chunks = _chunks(14, seed=seed)
        budget = 900
        exact = optimal_value(chunks, budget)
        if exact == 0:
            continue
        ratios.append(value_of(greedy_pack(chunks, budget)) / exact)
    assert min(ratios) > 0.8, "greedy should not be wildly off the optimum"
    assert sum(ratios) / len(ratios) > 0.95, "and should be close on average"


def test_a_chunk_costing_more_than_the_budget_is_skipped_not_forced():
    chunks = [Chunk(id="huge", tokens=1000, relevance=5.0), Chunk(id="small", tokens=10, relevance=0.1)]
    assert [chunk.id for chunk in pack(chunks, 100)] == ["small"]


def test_impossible_chunks_are_refused():
    with pytest.raises(ValueError):
        Chunk(id="x", tokens=0, relevance=1.0)
    with pytest.raises(ValueError):
        Chunk(id="y", tokens=1, relevance=-0.5)
    with pytest.raises(ValueError):
        pack([Chunk(id="z", tokens=1, relevance=1.0)], -1)


def test_a_large_budget_costs_words_not_a_selection_list_per_token():
    import tracemalloc

    chunks = _chunks(20, seed=11)
    budget = 60_000
    tracemalloc.start()
    chosen = pack(chunks, budget)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert value_of(chosen) == pytest.approx(optimal_value(chunks, budget))
    assert sum(chunk.tokens for chunk in chosen) <= budget
    assert peak < 8 * 1024 * 1024  # a list of selections would be one list per token in the budget


def test_the_exact_pass_is_capped_at_the_width_of_its_bitmask():
    chunks = _chunks(33, seed=12)
    with pytest.raises(ValueError, match="at most 32 chunks"):
        _exact_pack(chunks, 100)
    chosen = pack(chunks, 4000, exact_above=40)
    assert value_of(chosen) == pytest.approx(value_of(greedy_pack(chunks, 4000)))


def test_a_swap_recovers_what_greedy_committed_to():
    # Greedy takes the densest chunk first, and that leaves a remainder too small for the two that would have fitted.
    chunks = [
        Chunk(id="big", tokens=6, relevance=1.0),
        Chunk(id="b", tokens=5, relevance=0.8),
        Chunk(id="c", tokens=5, relevance=0.8),
    ]
    assert value_of(greedy_pack(chunks, 10)) == pytest.approx(1.0)
    repaired = improve_pack(chunks, 10)
    assert value_of(repaired) == pytest.approx(1.6)
    assert sum(chunk.tokens for chunk in repaired) <= 10


def test_the_repaired_pack_is_never_worse_than_greedy_and_never_over_budget():
    for seed in range(20):
        chunks = _chunks(30, seed=seed)
        for budget in (50, 500, 2000):
            repaired = improve_pack(chunks, budget)
            assert sum(chunk.tokens for chunk in repaired) <= budget
            assert value_of(repaired) >= value_of(greedy_pack(chunks, budget)) - 1e-12


def test_above_the_exact_cap_the_packer_returns_the_repaired_selection():
    chunks = _chunks(30, seed=21)
    assert value_of(pack(chunks, 900)) >= value_of(greedy_pack(chunks, 900)) - 1e-12
    assert sum(chunk.tokens for chunk in pack(chunks, 900)) <= 900


def test_buying_one_chunk_with_two_keeps_the_repair_near_the_optimum():
    # The two-for-one step is what closes most of the remaining gap: on these twenty seeds the repaired pack reaches
    # the exact optimum on nineteen of them, and is never below 99% of it.
    matches = 0
    worst = 1.0
    for seed in range(20):
        chunks = _chunks(20, seed=seed)
        budget = 1000
        best = optimal_value(chunks, budget)
        repaired = value_of(improve_pack(chunks, budget))
        assert repaired <= best + 1e-9
        assert sum(chunk.tokens for chunk in improve_pack(chunks, budget)) <= budget
        worst = min(worst, repaired / best)
        if abs(repaired - best) < 1e-9:
            matches += 1
    assert matches >= 18
    assert worst > 0.99


def test_the_report_says_why_each_chunk_was_left_out():
    chunks = [
        Chunk(id="huge", tokens=500, relevance=5.0),
        Chunk(id="fits", tokens=100, relevance=0.5),
        Chunk(id="left", tokens=100, relevance=0.4),
    ]
    chosen, rejected = pack_report(chunks, 150)
    assert [chunk.id for chunk in chosen] == ["fits"]
    reasons = {rejection.chunk.id: rejection.reason for rejection in rejected}
    assert reasons == {"huge": "costs more than the whole budget", "left": "no room left"}


def test_the_report_selects_exactly_what_the_packer_selects():
    chunks = _chunks(30, seed=5)
    chosen, rejected = pack_report(chunks, 900)
    assert [chunk.id for chunk in chosen] == [chunk.id for chunk in pack(chunks, 900)]
    assert {chunk.id for chunk in chosen} | {rejection.chunk.id for rejection in rejected} == {
        chunk.id for chunk in chunks
    }
    assert not ({chunk.id for chunk in chosen} & {rejection.chunk.id for rejection in rejected})
