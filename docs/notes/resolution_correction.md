# Phase 15 — Correcting the resolution bias

Phase 14 measured the bias of a fit that ignores both resolutions: y_CP moves by
−0.30σ_stat (−0.38·10⁻³), the sum of −0.14σ (time, σ_t = 0.05) and −0.15σ (momentum,
C23), and by −1.2σ with both doubled. This phase corrects it in the fit. Decision
[C27](../decisions.md#confirmed-decisions).

## Why two different corrections

The rate relative to e^{−τ} is linear in three bilinears of the amplitudes,

    |R_D⁰|² = |c|² |A_f|² + |s|²|ζ|² |Ā_f|² + 2 Re(c̄ s ζ A_f* Ā_f),

with c = cosh(wτ/2), s = sinh(wτ/2)/w and ζ = z_CP + Δz (for a D̄⁰: A_f ↔ Ā_f,
ζ = z_CP − Δz). Each term of c and s is an exponential e^{−aτ}, with a = 1 plus terms of
the size of the mixing parameters.

**Time resolution (B1): the normalisation.** A Gaussian resolution turns e^{−aτ} into
e^{−aτ + a²σ_t²/2} wherever τ is many σ_t above 0 (here τ ≥ 1 = 20σ_t). Relative to the
term with a = 1, that is a shift of the mixing clock by σ_t² = 0.0025 lifetimes, about
10⁻³ of the mixing terms: negligible. Any other per-event factor, such as the acceptance
at the true τ, does not depend on the mixing parameters and cancels in the data term,
which can keep the rate at the measured τ. What the resolution does change is the
*distribution* of the measured decay times: it is the true one, e^{−τ}ε(τ, p),
convolved with the resolution and then cut to the window. The fit learns y_CP partly
from the decay-time distribution (the effective lifetime), so a normalisation that
follows the true-τ distribution (Phases 11 and 14) leaves an additive bias. It is
nearly the same for both truths (−0.13σ and −0.11σ in Phase 11). B1 therefore
reconstructs the normalisation sample in decay time like the data: acceptance at the
true τ, window and moments at the measured τ.

The proposal (P26) had the moments at the true τ. A test on 4 stored toys showed that
version leaves the bias (−0.24σ against −0.23σ uncorrected, on one toy, with the same
data and almost the same normalisation events), and that moments at the measured τ
remove it:

| σ_t | Uncorrected | B1, moments at the true τ | B1, moments at the measured τ |
|---|---|---|---|
| 0.05 | −0.12 ± 0.05σ | (one toy: −0.24 vs −0.23 uncorrected) | +0.01 ± 0.05σ |
| 0.10 | −0.50 ± 0.08σ | — | −0.03 ± 0.08σ |

(4 toys of the default truth, 10⁶ normalisation events; C27 amended accordingly.)

**Momentum resolution (B2): the data term.** Phase 12 showed that this bias comes from
evaluating the amplitudes at the reconstructed points, where the narrow φ (Γ ≈ 4 MeV) is
broader than in the model; a normalisation reconstructed like the data does not remove
it. The likelihood of a reconstructed point is the rate averaged over the true points
that lead to it. Because the rate is linear in the bilinears, and the couplings are
fixed, it is enough to average the three bilinears per event:

    ⟨B⟩(p_reco) ≈ (1/K) Σ_k B(p_reco ⊕ δ_k),   B ∈ {|A_f|², |Ā_f|², A_f* Ā_f}

where each copy smears the reconstructed laboratory momenta again with the same
resolution model and mass constraint. The averages are computed once per toy, so the
fit is as fast as before. The normalisation then needs the rate at the true points,
which is the normalisation sample with its true kinematics.

The re-smearing around p_reco approximates the average over P(p_true | p_reco). The
rate itself, including the φ peak, is in the average; what is neglected is the
variation of the phase-space density, the acceptance and the resolution over about
1 MeV. That is second order, like the bias itself. The study measures what remains.

## Setup

- `Scenario.time_correction` (B1), `Scenario.momentum_correction` (B2), and
  `Scenario.correction_scale`: the resolutions the corrections assume, relative to the
  true ones (both parts). `StudyConfig.correction_copies` is K (20).
- **Normalisation (B1):** when a scenario has a time correction, the true τ of all the
  normalisation samples of the study are drawn in the generation window [0.5, 10.5).
  Each sample cuts its own window: the true τ in [1, 10) without a time correction,
  the measured τ with one (and its moments are then at the measured τ). The smearing draws are shared, so all scenarios keep common
  random numbers. A sample without smearing is then a different (equally distributed)
  draw from Phase 14's, so the uncorrected scenarios repeat Phase 14 only within the
  normalisation noise.
- **Data (B2):** `convolved_bilinears` makes K copies of each reconstructed event, with
  their own seed (`[seed, 4, toy]`). The reconstruction and the averages are done once per
  toy for all its events and shared by the scenarios that differ only by the τ cut.
  `RateSample.bilinears` carries them to the likelihood (`rate_from_bilinears`).
- **The staged evaluation of the amplitudes (C29)** makes the K copies affordable: 4× faster
  than the full chains on the NumPy backend.
- **Toys:** the stored toys of Phase 14, refitted (`--toys-from`); same seeds,
  generation settings and closure.

Studies: `configs/study/resolution_correction_{default,inflated}.yaml` (100 toys each),
and `resolution_correction_k80_default.yaml` (K = 80 on the first 20 toys of the default
study). Scenarios, each paired with the closure:

| Scenario | Data | Correction |
|---|---|---|
| `time_0.05`, `momentum_nominal`, `both_nominal`, `both_x2` | as in Phase 14 | none |
| `time_0.05_corrected` | σ_t = 0.05 | B1 |
| `momentum_nominal_corrected` | momentum scale 1 | B2 |
| `both_nominal_corrected` | both | B1 + B2 |
| `both_x2_corrected` | σ_t = 0.10, momentum scale 2 | B1 + B2 |
| `both_nominal_corrected_0.8`, `_1.2` | both | B1 + B2 assuming 0.8× and 1.2× the resolutions |

**Success criterion (C27):** residual |Δy_CP| ≤ 0.05σ for `both_nominal_corrected` and
≤ 0.1σ for `both_x2_corrected`, with x_CP, Δx and Δy unchanged.

## Results

Running.
