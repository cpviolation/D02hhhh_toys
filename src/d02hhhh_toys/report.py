"""Markdown tables from the ``summary.json`` of one or more studies.

``d02hhhh-toys report results/a [results/b ...] [--scenarios a,b]`` prints the closure
pulls, the normalisation offset and the shifts of every scenario (in units of σ_stat,
and in 10⁻³ with ``--absolute``). With several studies, each scenario row lists them in
turn, so that a re-run can be compared with its baseline.
"""

from __future__ import annotations

import json
from pathlib import Path

PARAMETERS = ("x_cp_mix", "y_cp_mix", "dx_mix", "dy_mix")
HEADER = ("x_CP", "y_CP", "Δx", "Δy")


def load(directory: str | Path) -> dict:
    return json.loads((Path(directory) / "summary.json").read_text())


def _row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [_row(header), _row(["---"] * len(header)), *map(_row, rows)]


def _number(entry: dict, absolute: bool) -> str:
    if absolute:
        return f"{entry['mean_1e3']:+.3f}"
    text = f"{entry['mean']:+.2f}"
    return f"{text} ± {entry['error']:.2f}" if entry["error"] > 0.005 else text


def report(
    directories: list[str],
    scenarios: list[str] | None = None,
    *,
    absolute: bool = False,
) -> str:
    """The markdown report of the studies in ``directories`` (the names are the directory names)."""
    studies = {Path(d).name: load(d) for d in directories}
    lines: list[str] = []
    lines += ["## Closure", ""]
    rows = []
    for name, s in studies.items():
        pulls, offset = s["closure_pulls"], s.get("norm_offset_sigma", {})
        rows.append(
            [name, f"pull mean ({s['closure_valid']}/{s['n_toys']} valid)"]
            + [f"{pulls[p]['mean']:+.2f} ± {pulls[p]['error']:.2f}" for p in PARAMETERS]
        )
        rows.append(
            ["", "pull width"]
            + [
                f"{pulls[p]['std']:.2f} ± {pulls[p]['width_error']:.2f}"
                for p in PARAMETERS
            ]
        )
        if offset:
            rows.append(["", "σ_norm"] + [f"{offset[p]:.2f}" for p in PARAMETERS])
        rows.append(
            ["", "σ_stat (10⁻³)"]
            + [f"{pulls[p]['mean_error_1e3']:.2f}" for p in PARAMETERS]
        )
    lines += _table(["Study", "", *HEADER], rows)
    unit = "10⁻³" if absolute else "σ_stat"
    lines += ["", f"## Shifts from the closure fit ({unit})", ""]
    names = scenarios or list(
        dict.fromkeys(n for s in studies.values() for n in s["shifts"])
    )
    rows = []
    for scenario in names:
        first = True
        for study, s in studies.items():
            shift = s["shifts"].get(scenario)
            if shift is None:
                continue
            note = "" if shift["valid"] == s["n_toys"] else f" ({shift['valid']} valid)"
            rows.append(
                [scenario if first else "", study + note]
                + [_number(shift[p], absolute) for p in PARAMETERS]
            )
            first = False
    lines += _table(["Scenario", "Study", *HEADER], rows)
    return "\n".join(lines) + "\n"
