# Evaluation

At an average budget of 250 labels, sampling in proportion to influence
reduces root mean squared error by a factor of about nine relative to uniform
sampling. The size of the gain varies with the budget.

The full results, with the tables and the figure, are in the manuscript under
`ms/`. This page describes what the benchmark measures and how to re-run it,
and does not restate the numbers, because a second copy of a computed value is
a copy that goes stale.

## What is measured

The population is the YouGov Pulse browsing panel: US adults metered for June
2022, and the domains whose Blacklight tracking scan succeeded. Every domain in
that frame has a known label, which is the point. The complete-label coefficient
matrix

```
B = (X'X)⁻¹X'VA
```

is therefore computable exactly, and each design is scored against that same
fixed target rather than against an estimate of one.

For each panelist, the denominator is the number of visits to domains whose
scans succeeded. We average the two tracking counts over those visits and
regress each average on gender, race, education and age group. Visits to
domains whose scans failed are absent from the extract, so it cannot check
agreement with the full-panel coefficients.

Each row of the results is many independent Poisson draws from the same finite
population, so the spread is design variance and nothing else.

## Reproducing it

```bash
uv run --group docs benchmarks/make_exhibits.py --data benchmarks/data --out ms/generated
```

That writes the tables, the figure, and every number the manuscript quotes, as
`ms/generated/tab_evidence.tex`, `tab_frontier.tex`, `fig_efficiency.pdf`, and
`macros.tex`. The raw results land beside them as `benchmark.csv` and
`frontier.csv`. Nothing computed is typed into the prose anywhere.

The extract itself is regenerated from the private source repository by
`benchmarks/build_yg_extract.py`; see `benchmarks/data/README.md` for its
provenance and for what the hashing does and does not protect.
