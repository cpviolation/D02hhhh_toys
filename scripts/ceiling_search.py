"""Phase 13: the supremum of |A|^2/r, for the accept-reject ceiling `sampler_maximum` (C24).

1. Scans N candidates of the proposal (`kstar_fraction`) in parallel, keeping the weight
   histogram and the largest weights with their events.
2. Maximises |A|^2/r locally from the largest weights, with each of the three pairings of
   the daughters (`d02hhhh_toys.ceiling`), and prints the distinct local maxima.

Re-run it whenever the couplings or the proposal change. Writes OUT/scan.npz and
OUT/maxima.npz (OUT is not overwritten unless --force).

    .venv/bin/python scripts/ceiling_search.py results/ceiling_scan --workers 40
"""

from __future__ import annotations

import argparse
import collections
import multiprocessing
import time
from pathlib import Path

import numpy as np
from tensorwaves.data.rng import NumpyUniformRNG

from d02hhhh_toys.ceiling import PAIRINGS, FourBodyPhaseSpace, maximise, weights
from d02hhhh_toys.model import AmplitudeModel, from_sample
from d02hhhh_toys.proposal import phase_space_proposal

EDGES = np.linspace(0, 8, 8001)
BUNCH = 200_000
KEEP = 500  # largest weights kept per worker
_STATE: dict = {}


def _scan(worker: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model, domain, bunches = _STATE["model"], _STATE["domain"], _STATE["bunches"]
    rng = NumpyUniformRNG(seed=_STATE["seed"] + worker)
    hist = np.zeros(len(EDGES) - 1)
    top_w, top_e = np.empty(0), np.empty((0, 4, 4))
    for _ in range(bunches):
        events = from_sample(domain.generate(BUNCH, rng))
        w = weights(model, domain, events)
        hist += np.histogram(w, EDGES)[0]
        top_w, top_e = np.concatenate([top_w, w]), np.concatenate([top_e, events])
        order = np.argsort(top_w)[::-1][:KEEP]
        top_w, top_e = top_w[order], top_e[order]
    return hist, top_w, top_e


def _maximise(job: tuple[int, np.ndarray]) -> tuple[float, np.ndarray]:
    pairing, u0 = job
    space = FourBodyPhaseSpace(_STATE["masses"], _STATE["parent"], PAIRINGS[pairing])
    return maximise(_STATE["model"], _STATE["domain"], space, u0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--candidates", type=float, default=4e8)
    parser.add_argument("--starts", type=int, default=200, help="per pairing")
    parser.add_argument("--kstar-fraction", type=float, default=0.2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=9_000_000)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if (args.out / "maxima.npz").exists() and not args.force:
        parser.error(f"{args.out}/maxima.npz exists: use --force to overwrite")
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    model = AmplitudeModel(backend="numpy")
    domain = phase_space_proposal(model.model, args.kstar_fraction)
    bunches = max(1, round(args.candidates / BUNCH / args.workers))
    _STATE.update(model=model, domain=domain, bunches=bunches, seed=args.seed)
    context = multiprocessing.get_context("fork")
    with context.Pool(args.workers) as pool:
        parts = pool.map(_scan, range(args.workers))
    n = bunches * BUNCH * args.workers
    hist = sum(p[0] for p in parts)
    top_w = np.concatenate([p[1] for p in parts])
    top_e = np.concatenate([p[2] for p in parts])
    order = np.argsort(top_w)[::-1]
    top_w, top_e = top_w[order], top_e[order]
    np.savez(
        args.out / "scan.npz", hist=hist, edges=EDGES, n=n, top_w=top_w, top_e=top_e
    )
    print(f"Scan: {n:.3g} candidates, mean {np.dot(hist, EDGES[:-1] + 5e-4) / n:.4f}")
    survival = hist[::-1].cumsum()[::-1] / n
    for c in (2.5, 2.75, 3.0, 3.25, 3.5):
        print(f"  P(w > {c}) = {survival[np.searchsorted(EDGES, c)]:.3g}")
    print(f"  largest weights: {np.round(top_w[:5], 4)}")

    starts = top_e[: args.starts]
    _STATE.update(masses=_mass_of(starts[0]), parent=float(starts[0, :, 3].sum()))
    jobs = []
    for k, pairing in enumerate(PAIRINGS):
        space = FourBodyPhaseSpace(_STATE["masses"], _STATE["parent"], pairing)
        jobs += [(k, u) for u in space.invert(starts)]
    with context.Pool(args.workers) as pool:
        maxima = pool.map(_maximise, jobs)
    values = np.array([m[0] for m in maxima])
    points = np.array([m[1] for m in maxima])
    pairing = np.array([k for k, _ in jobs])
    np.savez(args.out / "maxima.npz", values=values, points=points, pairing=pairing)
    for k, pairs in enumerate(PAIRINGS):
        print(
            f"Pairing {pairs}: largest local maximum {values[pairing == k].max():.6f}"
        )
    counts = collections.Counter(np.round(values, 3)).most_common(5)
    print("Distinct local maxima (value: starts):", dict(counts))
    best = int(np.argmax(values))
    print(
        f"Supremum {values[best]:.6f} at u = {points[best]} ({PAIRINGS[pairing[best]]})"
    )
    print(f"Done in {time.time() - start:.0f} s")


def _mass_of(event: np.ndarray) -> np.ndarray:
    return np.sqrt(event[:, 3] ** 2 - np.sum(event[:, :3] ** 2, axis=1))


if __name__ == "__main__":
    main()
