# Phase 13 — The accept-reject ceiling

The generator accepts each candidate with probability w/M, where w = \|A_f\|²/r and M is
the ceiling `sampler_maximum`. M was 5 (C21), set with a wide margin over the largest
weight seen in a scan. This phase finds the supremum of w over phase space and lowers M
to 3.5. Decision [C24](../decisions.md#confirmed-decisions).

## Summary

- **The supremum of \|A_f\|²/r is 3.2585** for `kstar_fraction: 0.2` and the default
  couplings, found by local maximisation from the largest weights of 4·10⁸ candidates.
- **The ceiling is 3.5** (C24), 7% above it, for future studies. Existing configs keep
  5.0, so their results stay reproducible.
- **Generation is 1.42× faster** (measured), as expected from 5/3.5: the candidates, the
  acceptance and the amplitudes all scale with M. The fits do not change.

## Why a scan is not enough

An event with w > M never biases a toy silently: the generator raises
`MaximumExceededError` and the toy fails. A study evaluates about 3·10⁹ weights (toys
and normalisation), so a safe M must be above the weights with a probability below
10⁻¹⁰ per candidate, beyond the reach of a scan.

## Method

`scripts/ceiling_search.py` (module `ceiling.py`):

1. **Scan** 4·10⁸ candidates of the proposal, keeping the weight histogram and the 500
   largest weights per worker.
2. **Maximise** w locally (Nelder-Mead) from the 200 largest, in a five-variable
   parametrisation of four-body phase space: two pair masses, two helicity angles and the
   angle between the decay planes. This is done with each of the three pairings of the
   daughters, (K⁺K⁻)(π⁺π⁻), (K⁺π⁻)(K⁻π⁺) and (K⁺π⁺)(K⁻π⁻): each covers the whole of phase
   space in different coordinates. The parametrisation reproduces the weights of the
   scanned events to 10⁻¹².

It takes about 40 minutes for the scan and 10 for the maximisation on 40 cores.

## Results

The weight tail of the scan (mean of w: 0.1431):

| c | 2.5 | 2.75 | 3.0 | 3.25 |
|---|---|---|---|---|
| P(w > c) per candidate | 5.2·10⁻⁵ | 6.0·10⁻⁶ | 3.3·10⁻⁷ | 0 |
| candidates above c | 20 848 | 2 417 | 133 | 0 |

The largest scanned weight is 3.184.

The local maximisation:

- **588 of the 600 searches end at 3.258474**, with all three pairings agreeing to 10⁻⁹.
  The other 12 end at a lower local maximum, 3.024.
- **The maximum sits at the edge of phase space:** m(K⁺K⁻) = 1.034 GeV, just above the
  φ, m(π⁺π⁻) = 0.720 GeV, m(K⁺π⁻) = 0.887 GeV on the K*(892)⁰, with both helicity angles
  at ±1 (collinear daughters). `tests/test_ceiling.py` pins it.

## The choice of ceiling

| Ceiling | Margin over 3.2585 | Generation speed-up vs 5 |
|---|---|---|
| 4.0 | 23% | 1.25× |
| **3.5 (C24)** | 7% | 1.43× (1.42× measured) |
| 3.3 | 1.3% | 1.52× |

The margin absorbs small changes of the model. The measured speed-up is for 2·10⁴ D⁰
events after the default acceptance, in the window [1, 10), on one core: 6.51 ms per
accepted event at M = 5 and 4.60 ms at M = 3.5 (three seeds each, run side by side).

## When to re-run the search

The supremum depends on the couplings and on the proposal. Re-run
`scripts/ceiling_search.py` before using 3.5 with other couplings (e.g. direct CP
violation per component) or another `kstar_fraction`. The older configs with
`kstar_fraction: 0` keep their ceiling of 6 and are not covered by this search.
