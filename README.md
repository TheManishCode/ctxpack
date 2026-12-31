# ctxpack

Fill a token budget with the context that earns it, and measure how much of the optimum you kept.

Every retrieval-augmented system has the same last step: more passages were retrieved than fit, and something has to
decide what goes in the prompt. In most code that decision is "take them in the order they came back", which is not a
decision - it is a default that costs a third of the available value.

A context window is a knapsack. Each chunk costs tokens and is worth something; the budget is smaller than the total. This
repository solves that problem and reports the gap to the exact optimum.

## Use it from a pipeline

```sh
pip install .
ctxpack candidates.json --budget 1000 --dedup-threshold 0.8
```

The input is a JSON array of objects with a unique `id`, positive integer `tokens`, non-negative finite `relevance`,
and optional `text`. Token counts come from the caller; this command does not tokenize or contact a model. The
command supports budgets from zero through 262,144 tokens. Omit `--dedup-threshold` to pack the supplied records
without removing text matches. JSON output lists selected IDs, the budget it packed against, used tokens, the reserved share, total relevance and any duplicate matches.
Invalid input returns exit status 2, with a diagnostic on stderr and no partial JSON on stdout. With `--format text` the prompt is the whole of stdout, so what was left out of it - duplicates removed and chunks under the floor - is counted on stderr.

`--reserve N` takes N tokens out of the budget and leaves them free: the budget is the model's window, and the answer
comes out of the same window, so filling all of it with context leaves the reply nowhere to go. A reserve that is not
smaller than the budget is refused, and the report carries it as `reserved` (zero when none was asked for), so a reader
can reconstruct the split between what went in and what was held back.

`--min-relevance F` drops every chunk scoring below F before packing, however little it costs; with `--explain` each
dropped chunk appears in `rejected` with the reason `below the relevance floor F`, so "why is this passage missing" has
an answer. Filling the budget is
not the goal: a chunk that is barely related is noise at any price, and an empty prompt is a better answer than one
assembled from it. A floor nothing reaches selects nothing rather than failing, because relevance is the caller's own
scale; a negative floor is refused.

`--format text` writes the prompt instead of the report: the text of every selected chunk, in the order the input
supplied them, separated by a blank line, ready to be piped into a prompt. The packer's own order is a ranking, and a
prompt is a sequence, so the sequence stays the caller's. A selected chunk with no text is an error rather than a silent
gap, because a prompt assembled from missing passages reads as complete and is not. `--explain` describes the report, so
it cannot be combined with this format.

`--explain` adds a `rejected` array to the JSON: every chunk that was not selected, with its token count, relevance and
the reason. The packer's own two are `costs more than the whole budget` and `no room left`; a chunk removed as a
duplicate is listed as `duplicate of <id> (similarity 0.93)`, and one dropped by `--min-relevance` as `below the
relevance floor F`. Every chunk that did not make it into the prompt appears exactly once, in the order the input gave them, so the report
reads next to the file it describes. Without the flag the
document is exactly what it was before.

## The measurement

Twenty chunks with random sizes and relevance, a budget of 1000 tokens, over thirty seeds, compared against the exact
optimum computed by dynamic programming:

| strategy | mean share of optimal value | worst case |
| --- | --- | --- |
| value per token, then fill | 0.9912 | 0.9649 |
| value only, ignore size | 0.9582 | 0.7728 |
| retrieval order, take what fits | 0.6306 | 0.3242 |

Taking chunks in retrieval order keeps 63% of the achievable value on average and 32% at worst. Packing by value per
token keeps 99%, and the worst seed is still 96%.

Above 24 chunks the greedy pass is repaired before it is returned: anything that still fits is taken, a chunk is
swapped for one that, together with the best chunk that then fits, is worth more inside the same budget, and when
nothing improves one-for-one, one valuable chunk is bought by giving up two cheaper ones. The repair never lowers the
total, because a change is only taken when it raises relevance. On the same shape as the table above (20 chunks, budget
1000, 30 seeds, measured together so the two columns are comparable):

| strategy | mean share of optimal value | worst case |
| --- | --- | --- |
| value per token, then fill | 0.9928 | 0.9582 |
| value per token, then fill, then one-for-one swaps | 0.9950 | 0.9681 |
| then two-for-one swaps as well | 0.9992 | 0.9829 |

The one-for-one repair buys about a tenth of a percentage point on average and one point at worst; adding the
two-for-one step takes it to seven tenths of a point on average and two and a half at worst, and on those thirty seeds
it reaches the exact optimum in nineteen of the twenty seeds tested for the tests. It is still a local search, not a
solver: a combination that needs three changes at once is missed, and the exact pass below 24 chunks is what closes the
gap completely.

Up to 24 chunks the packer solves the knapsack exactly instead of approximating it. That pass carries its selection as
one 32-bit word per capacity rather than one list per capacity, which is the difference between a few megabytes and
tens on a large budget. Measured with `tracemalloc` on 24 chunks and a 200,000-token budget:

| selection carried as | peak traced memory | wall clock |
| --- | --- | --- |
| a list per capacity | 39.3 MiB | 2.33 s |
| one bitmask word per capacity | 2.3 MiB | 2.28 s |

Both choose the same 22 chunks for the same 11.406 total relevance. The clock is unchanged because the work is the
same; the peak is what the change is for.

## What is here

| Module | What it does |
| --- | --- |
| `ctxpack.budget` | exact packing when the input is small, greedy by value per token when it is not |
| `ctxpack.dedup` | collapse near-duplicate passages (Jaccard over five-token shingles) before they are paid for twice |

## Deduplication, and a gain that is not claimed

Retrieval returns the same passage from several places. `ctxpack.dedup` collapses those with Jaccard similarity over
five-token shingles, keeping the most relevant copy. If copies tie on relevance, the cheaper one wins; exact ties
keep the earlier copy. Chunks with missing or whitespace-only text are not compared or dropped. Use
`deduplicate_with_matches(chunks)` when you need to see why a chunk was removed. Each removal records the retained
chunk it matched and their shingle overlap; the score does not establish that both passages mean the same thing.

Before the cheaper-copy tie break, a measurement over twenty seeds with 40% of passages duplicated, a budget of 1000 tokens, and copies carrying their source's
relevance: the packed prompt holds 10.85 distinct passages without dedup and 11.35 with it. That is a mean of half a
passage, and on some seeds dedup *costs* a passage, because removing a copy changes which set the packer finds optimal.

On that synthetic fixture, the tests check that every generated source passage still has a representative. Near-match
relevance is not a guarantee of semantic equivalence, so this measurement does not predict a coverage gain on other data. A first version of this measurement
gave duplicates their own relevance and showed no change at all; that is also written down in the tests, because it is the
mistake the next person will make.

## Design notes

**Value per token, not value.** A chunk worth 1.0 that costs 900 tokens is a worse purchase than one worth 0.9 that costs
90 whenever there is something else to spend on. The table above is that sentence with numbers.

**Exact when affordable.** Below two dozen chunks the dynamic program is cheap and there is no reason to be approximate;
above it, greedy runs in a single pass and stays within a few percent. The threshold is a judgement, so it is a
parameter, and the tests pin the property that matters instead: never over budget, never worse than greedy.

**The optimum is the yardstick, not the goal.** `optimal_value` is exponential in the number of chunks on purpose - it
exists so that every claim about the greedy packer is checked against the real answer on inputs where the real answer is
knowable.

## Development

```
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy && python -m pytest -q
```
