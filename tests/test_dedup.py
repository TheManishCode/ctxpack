"""Duplicates are the cheapest value in the budget, so the collapse has to be exact at the edges."""

import pytest

from ctxpack.budget import Chunk
from ctxpack.dedup import deduplicate, jaccard, shingles

PASSAGE = (
    "the scheduler admits a pod only when every node in the cluster has reported its capacity for the current window"
)


def _chunk(identifier: str, text: str, relevance: float = 0.5, tokens: int = 100) -> Chunk:
    return Chunk(id=identifier, tokens=tokens, relevance=relevance, text=text)


def test_an_identical_passage_is_kept_once():
    chunks = [_chunk("a", PASSAGE, 0.9), _chunk("b", PASSAGE, 0.4)]
    assert [chunk.id for chunk in deduplicate(chunks)] == ["a"]


def test_the_higher_relevance_copy_is_the_one_that_survives():
    chunks = [_chunk("weak", PASSAGE, 0.2), _chunk("strong", PASSAGE, 0.8)]
    assert [chunk.id for chunk in deduplicate(chunks)] == ["strong"]


def test_a_near_duplicate_is_collapsed_at_the_threshold():
    near = PASSAGE + " and then it waits"
    chunks = [_chunk("a", PASSAGE, 0.9), _chunk("b", near, 0.5)]
    assert len(deduplicate(chunks, threshold=0.8)) == 1
    assert len(deduplicate(chunks, threshold=0.99)) == 2


def test_different_passages_are_all_kept():
    other = "the cache evicts entries by least recent use and reports the miss rate to the metrics endpoint"
    chunks = [_chunk("a", PASSAGE, 0.9), _chunk("b", other, 0.8)]
    assert len(deduplicate(chunks)) == 2


def test_survivors_keep_their_input_order_even_though_the_best_copy_is_chosen_by_relevance():
    # "c" survives over "a" because it is the more relevant copy of the same passage, and the result stays in input
    # order - the packer downstream expects the caller's order, not the relevance order.
    other = "the cache evicts entries by least recent use and reports the miss rate to the metrics endpoint"
    chunks = [_chunk("a", PASSAGE, 0.2), _chunk("b", other, 0.9), _chunk("c", PASSAGE, 0.5)]
    assert [chunk.id for chunk in deduplicate(chunks)] == ["b", "c"]


def test_jaccard_of_a_set_with_itself_is_one_and_of_disjoint_sets_is_zero():
    assert jaccard(shingles(PASSAGE), shingles(PASSAGE)) == 1.0
    assert jaccard({"a b"}, {"c d"}) == 0.0


def test_a_short_passage_still_produces_a_shingle():
    assert shingles("two words") == {"two words"}


def test_an_impossible_threshold_is_refused():
    for value in (0.0, -0.5, 1.5):
        with pytest.raises(ValueError):
            deduplicate([_chunk("a", PASSAGE)], threshold=value)


def _retrieved(seed: int, duplicate_rate: float = 0.4) -> list[Chunk]:
    """A retrieval result with copies in it: a duplicate is the same evidence, so it carries its source's relevance."""
    import random

    rng = random.Random(seed)
    chunks: list[Chunk] = []
    for index in range(20):
        text = f"passage {index} " + " ".join(f"w{rng.randint(0, 50)}" for _ in range(30))
        relevance = round(rng.uniform(0, 1), 3)
        chunks.append(Chunk(id=f"c{index}", tokens=rng.randint(20, 200), relevance=relevance, text=text))
        if rng.random() < duplicate_rate:
            chunks.append(
                Chunk(
                    id=f"dup{index}",
                    tokens=rng.randint(20, 200),
                    relevance=relevance,
                    text=text + " and more",
                )
            )
    return chunks


def test_deduplication_only_ever_removes_copies():
    """What is true: the distinct passages available are unchanged, and the tokens they cost go down or stay level.

    What is *not* asserted is that a packed prompt then holds more distinct passages. Measured over twenty seeds it does
    on average and loses on some, because removing a copy changes which set the packer finds optimal. Claiming the gain
    would be claiming something this model does not reliably show, so the tests pin the part that is guaranteed.
    """
    for seed in range(20):
        chunks = _retrieved(seed)
        kept = deduplicate(chunks)
        before = {chunk.text.split(" and more")[0] for chunk in chunks}
        after = {chunk.text.split(" and more")[0] for chunk in kept}
        assert before == after, f"seed {seed}: dedup changed which passages exist"
        assert sum(chunk.tokens for chunk in kept) <= sum(chunk.tokens for chunk in chunks)


def test_deduplication_is_idempotent():
    chunks = _retrieved(3)
    once = deduplicate(chunks)
    assert [chunk.id for chunk in deduplicate(once)] == [chunk.id for chunk in once]


def test_equal_relevance_prefers_the_copy_that_uses_fewer_tokens():
    other = _chunk("middle", "an example of a completely unrelated paragraph", 0.5, 8)
    costly = _chunk("costly", PASSAGE, 0.7, 260)
    cheap = _chunk("cheap", PASSAGE, 0.7, 23)
    assert deduplicate([costly, other, cheap]) == [other, cheap]
    assert deduplicate([cheap, other, costly]) == [cheap, other]


def test_copies_of_equal_relevance_and_cost_keep_the_original_tie_break():
    first = _chunk("first", PASSAGE, 0.7, 23)
    later = _chunk("later", PASSAGE, 0.7, 23)
    assert deduplicate([first, later]) == [first]


def test_missing_or_whitespace_only_text_is_not_evidence_of_a_duplicate():
    chunks = [Chunk(id="a", tokens=12, relevance=0.8), _chunk("b", " \n\t", 0.9), _chunk("c", PASSAGE)]
    assert deduplicate(chunks) == chunks


def test_deduplication_can_explain_which_copy_replaced_each_removal():
    from ctxpack.dedup import deduplicate_with_matches

    expensive = _chunk("earlier", PASSAGE, 0.9, 90)
    better = _chunk("later", PASSAGE, 0.9, 20)
    near = _chunk("lower", PASSAGE + " and then it waits", 0.4, 10)
    unknown = _chunk("unknown", "", 0.7, 30)
    chunks = [expensive, unknown, near, better]
    result = deduplicate_with_matches(chunks, threshold=0.8)
    assert result.kept == (unknown, better)
    assert [(match.removed, match.kept) for match in result.matches] == [(expensive, better), (near, better)]
    assert [match.similarity for match in result.matches] == pytest.approx(
        [1.0, jaccard(shingles(near.text), shingles(better.text))]
    )
    assert deduplicate(chunks) == list(result.kept)
