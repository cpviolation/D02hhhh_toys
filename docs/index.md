# D0 → K⁺K⁻π⁺π⁻ acceptance toys

This project uses toy studies to measure how much a mis-modelled LHCb-like acceptance
biases the mixing parameters x_CP, y_CP, Δx and Δy. These are measured in a
time-dependent amplitude fit of D0 → K⁺K⁻π⁺π⁻.

The amplitude model is the AmpGen model of JHEP 02 (2019) 126, taken from
[aman-examples](https://github.com/cpviolation/aman-examples) at tag `0.3.0`.

!!! success "No open decisions"
    The refinements of the resolution corrections (C30) were confirmed on 2026-12-11.
    See [Decisions](decisions.md).

## Status

| Phase | Content | Status | Notes |
|---|---|---|---|
| 0 | Inventory of the example | done | [inventory](notes/example_inventory.md) |
| 1 | Repository skeleton, CI | done | |
| 2 | Amplitude adapter, CP conjugation | done | [conventions](notes/conventions.md) |
| 3 | Time evolution | done | [conventions](notes/conventions.md) |
| 4 | Toy generation with mixing | done | [conventions](notes/conventions.md) |
| 5 | LHCb-like acceptance emulator | done | [acceptance](notes/acceptance.md) |
| 6 | Likelihood with external normalisation | done | [normalisation](notes/normalisation.md) |
| 7 | Scenarios and study driver, documentation site | done ([#1](https://github.com/cpviolation/D02hhhh_toys/pull/1), [#2](https://github.com/cpviolation/D02hhhh_toys/pull/2)) | [study](notes/study.md) |
| 7b | Normalisation as τ moments; variance budget of v | done ([#3](https://github.com/cpviolation/D02hhhh_toys/pull/3)) | [moments and v](notes/moments.md) |
| 8 | Validation and first results | done ([#4](https://github.com/cpviolation/D02hhhh_toys/pull/4)) | [results](notes/results.md) |
| 9 | Charge-asymmetric acceptance | done ([#6](https://github.com/cpviolation/D02hhhh_toys/pull/6)) | [charge asymmetry](notes/charge_asymmetry.md) |
| 10 | Decay-time window [1, 10) and faster generation | done ([#7](https://github.com/cpviolation/D02hhhh_toys/pull/7)) | [time window](notes/time_window.md) |
| 11 | Decay-time resolution (ignored by the fit) | done ([#8](https://github.com/cpviolation/D02hhhh_toys/pull/8)) | [time resolution](notes/time_resolution.md) |
| 12 | Phase-space (momentum) resolution | done ([#9](https://github.com/cpviolation/D02hhhh_toys/pull/9)) | [phase-space resolution](notes/ps_resolution.md) |
| 13 | Accept-reject ceiling from the supremum of \|A\|²/r | done ([#10](https://github.com/cpviolation/D02hhhh_toys/pull/10)) | [ceiling](notes/ceiling.md) |
| 14 | Both resolutions together (C25) | done ([#11](https://github.com/cpviolation/D02hhhh_toys/pull/11)) | [both resolutions](notes/combined_resolution.md) |
| 15 | Correcting the resolution bias (C27) | done ([#13](https://github.com/cpviolation/D02hhhh_toys/pull/13)) | [resolution correction](notes/resolution_correction.md) |
| 16 | Secondary D⁰ from b-hadron decays (C28) | in progress: ignored by the fit done ([#14](https://github.com/cpviolation/D02hhhh_toys/pull/14)), modelled mixture to do | [secondaries](notes/secondaries.md) |

The full plan is in the [study plan](TOY_STUDY_PLAN.md).
[Decisions](decisions.md) lists where the code departs from it.

## Key numbers so far

- **The fraction of CP-even decays** in the model is F₊ ≈ 0.73. CLEO-c measured
  0.75 ± 0.04.
- **About 10% of decays pass the default acceptance** (two-track HLT1 and the RF foil,
  over τ < 16). The acceptance rises to half its maximum at τ ≈ 1.2.
- **Decay time and phase-space position are correlated in the acceptance.** At large τ
  the acceptance in the lowest third of m(K⁺K⁻) is 1.5 times that in the highest third.
- **The finite normalisation sample offsets the closure** by σ_norm = √(v·N_data/N_norm),
  in units of σ_stat. On the full model v = 3.8 for y_CP and 3.4 for Δx; for Δy and
  x_CP it is small.
- **The fits no longer depend on the normalisation size.** The normalisation is
  evaluated from decay-time moments, which makes a likelihood call 24 times faster and
  shrinks the stored samples to a few kB.
- **Phase 8 results** (100 toys of 10⁵ events per tag, [results](notes/results.md)):
    - the closure is unbiased, with unit pull widths;
    - every moderate data/simulation difference moves **y_CP by 1–5σ_stat**, linearly in
      its size and almost independently of the true values;
    - x_CP and Δy move by less than 0.03σ, and Δx only in proportion to a non-zero true
      Δx (≤ 0.3σ at Δx = 5·10⁻³);
    - factorising the acceptance into ε(τ)ε(p) shifts y_CP by 8.5σ, and ignoring the
      time acceptance by about 300σ.
- **Phase 9 results** ([charge asymmetry](notes/charge_asymmetry.md)): a kaon tracking
  asymmetry A_K = 0.005 + 0.05 GeV/p, and a smaller pion one, fake almost no CP
  violation:
    - only the momentum-dependent part matters, because a constant asymmetry cancels
      between the two charges of each event;
    - ignoring the asymmetries moves Δy by 0.012–0.016σ (2·10⁻⁵), linearly in b_K;
    - Δx, x_CP and y_CP move by less than the normalisation noise (≤ 0.025σ).

- **Phase 10 results** ([time window](notes/time_window.md)): with the selection window
  τ ∈ [1, 10) and the same 10⁵ events per tag:
    - the y_CP shifts of the data/simulation differences fall to 20–60% of Phase 8
      (+1.15σ for `ip_resolution_+5%` against +2.80σ);
    - factorising the acceptance still shifts y_CP by 7σ, and ignoring the time
      acceptance by 23–37σ (it was 310σ);
    - σ_stat is 10% smaller, and the toys are generated 2× faster (K* peaks in the
      proposal, the window).

- **Phase 11 results** ([time resolution](notes/time_resolution.md)): a Gaussian
  decay-time resolution σ_t = 0.05 lifetimes, ignored by the fit:
    - shifts y_CP by −0.13σ (realistic) and −0.11σ (inflated), growing as σ_t²;
      x_CP, Δx and Δy move by ≤ 0.02σ;
    - adds to the data/simulation differences without amplifying them.

- **Phase 12 results** ([phase-space resolution](notes/ps_resolution.md)): a momentum
  resolution of LHCb size (C23, about 1 MeV on m(K⁺K⁻) at the φ), with a D⁰ mass
  constraint, ignored by the fit:
    - shifts y_CP by −0.17σ (default) and −0.15σ (inflated), growing as the square of the
      resolution (−0.63σ when doubled); x_CP, Δx and Δy move by ≤ 0.1σ;
    - comes from the amplitudes at the reconstructed points: a normalisation sample
      reconstructed like the data does not remove it.

- **Phase 13** ([ceiling](notes/ceiling.md)): the supremum of \|A\|²/r over phase space
  is 3.2585, so the accept-reject ceiling of future studies is 3.5 instead of 5, and
  generation is 1.42× faster.

- **Phase 14 results** ([both resolutions](notes/combined_resolution.md)): the time
  resolution (σ_t = 0.05) and the momentum resolution (C23) together, ignored by the fit:
    - shift y_CP by −0.30σ (default) and −0.28σ (inflated), the sum of their separate
      shifts; −1.2σ with both doubled (4×); x_CP, Δx and Δy move by ≤ 0.1σ.

- **Phase 15 results** ([resolution correction](notes/resolution_correction.md)):
  correcting both resolutions in the fit (C27, K = 20 copies):
    - removes 95% of the y_CP bias for the default truth: −0.28σ → −0.01σ (nominal),
      −1.16σ → −0.05σ (doubled); x_CP, Δx and Δy stay within 0.03σ;
    - leaves −0.05σ and −0.16σ for the inflated truth, from two second-order causes:
      the finite number of copies (−0.11σ at ×2, ∝ 1/K) and the mixing-clock shift
      σ_t² neglected by the time correction (−0.05σ at ×2, ∝ σ_t² y_CP);
    - a ±20% error on the assumed resolutions moves y_CP by ∓0.10σ;
    - with both causes corrected (C30: jackknife over the copies, clock shift), y_CP moves
      by at most 0.02σ (nominal) and 0.04σ (doubled) for both truths, within the C27
      criterion.

- **Phase 16, step 1** ([secondaries](notes/secondaries.md)): 3% of secondary D⁰ from
  b-hadron decays (C28), ignored by the fit:
    - no parameter moves by more than 0.04σ for the default truth;
    - x_CP and y_CP move by −0.13σ and −0.11σ for the inflated truth (−0.09σ and −0.04σ
      with IPχ²(D⁰) < 4).

## Quick start

```bash
uv sync                                   # add --extra cuda for the GPU
.venv/bin/d02hhhh-toys setup /path/to/large/disk/D02hhhh_toys/output   # once, see below
.venv/bin/python -m pytest                # add -m "slow or not slow" for full-model tests
.venv/bin/d02hhhh-toys study configs/study/smoke.yaml --out results/smoke --workers 8
.venv/bin/d02hhhh-toys summarise results/smoke
```

- **The output folder:** `setup` creates the folder and makes `results/` a symbolic
  link to it, so that the large outputs (stored toys: 3.4 GB per study) stay out of the
  repository. It never deletes data:
    - if `results/` already holds outputs, add `--move` to move them into the folder;
    - if it links to another folder, add `--force` to replace the link (the old folder
      is kept).

To build this site locally, run `uv run --group docs mkdocs serve`.
