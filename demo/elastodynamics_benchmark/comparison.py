"""Compare a run with the participants' results of the benchmark of Aróstica et al. (2025).

A sibling module of the two demos in this directory, not a demo itself.

- :func:`read_reference` reads one case's CSV from ``reference/`` (written by
  ``fetch_reference.py``): the smallest, median and largest displacement over the
  participating codes at each point, every 10 ms.
- :func:`plot_comparison` draws a run's displacements at the benchmark's points over that
  band.
- :func:`compare` gives, per point and component, how far the run is outside the band.
- :class:`PointRecorder` evaluates the displacement at the points during a run and saves it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REFERENCE = HERE / "reference"
COMPONENTS = ("ux", "uy", "uz")

#: The points where the benchmark compares the displacement, in metres
POINTS = {
    "lv": {"p0": (0.025, 0.03, 0.0), "p1": (0.0, 0.03, 0.0)},
    "biv": {"p0": (0.025, 0.03, 0.0), "p1": (0.0, 0.03, 0.0), "p2": (0.025, 0.0, 0.072)},
}


def read_reference(case: str) -> dict:
    """``{"time": t, "<point>_<component>_<min|median|max>": values}`` in s and m."""
    path = REFERENCE / f"{case}.csv"
    data = np.genfromtxt(path, delimiter=",", names=True, skip_header=2)
    return {name: np.asarray(data[name]) for name in data.dtype.names}


def compare(case: str, time: np.ndarray, displacement: dict[str, np.ndarray]) -> dict:
    """Per point and component: the largest distance outside the codes' band (m) and the
    band's largest width (m), over the reference times the run covers."""
    ref = read_reference(case)
    t = ref["time_s"]
    keep = (t >= time[0] - 1e-9) & (t <= time[-1] + 1e-9)
    out = {}
    for point, u in displacement.items():
        for c, component in enumerate(COMPONENTS):
            key = f"{point}_{component}"
            run = np.interp(t[keep], time, u[:, c])
            lo, hi = ref[f"{key}_min"][keep], ref[f"{key}_max"][keep]
            outside = np.maximum(lo - run, 0) + np.maximum(run - hi, 0)
            out[key] = {
                "max_outside_m": float(outside.max(initial=0.0)),
                "max_band_width_m": float((hi - lo).max(initial=0.0)),
            }
    return out


def plot_comparison(
    case: str,
    time: np.ndarray,
    displacement: dict[str, np.ndarray],
    path: Path,
    title: str | None = None,
    label: str = "pulse",
):
    """Plot ``displacement[point]`` (times x 3, m) over the codes' band, one panel per point
    and component, and save it to ``path``."""
    import matplotlib.pyplot as plt

    ref = read_reference(case)
    points = list(displacement)
    fig, axes = plt.subplots(
        3, len(points), sharex=True, figsize=(3.6 * len(points), 6.5), squeeze=False,
    )
    for k, point in enumerate(points):
        for c, component in enumerate(COMPONENTS):
            ax = axes[c, k]
            key = f"{point}_{component}"
            ax.fill_between(
                ref["time_s"],
                ref[f"{key}_min"] * 1e3,
                ref[f"{key}_max"] * 1e3,
                color="0.8",
                label="benchmark codes (min-max)",
            )
            ax.plot(
                ref["time_s"], ref[f"{key}_median"] * 1e3, color="0.45", lw=0.8,
                label="benchmark codes (median)",
            )
            ax.plot(time, displacement[point][:, c] * 1e3, color="C0", lw=1.4, label=label)
            ax.set_ylabel(f"$u_{component[1]}$ (mm)")
        axes[0, k].set_title(f"{point} = {POINTS['biv'].get(point)} m", fontsize=9)
        axes[-1, k].set_xlabel("time (s)")
    axes[0, 0].legend(fontsize=7, frameon=False)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


class PointRecorder:
    """Evaluate a displacement at the benchmark's points every step, and save the traces."""

    def __init__(self, u, points: dict[str, tuple[float, float, float]]):
        self.u = u
        self.points = points
        self._x = np.array(list(points.values()), dtype=float)
        self.time: list[float] = []
        self.values: list[np.ndarray] = []

    def record(self, t: float) -> None:
        import scifem

        self.time.append(float(t))
        self.values.append(scifem.evaluate_function(self.u, self._x).reshape(-1, 3).copy())

    def displacement(self) -> dict[str, np.ndarray]:
        values = np.array(self.values).reshape(-1, len(self.points), 3)
        return {name: values[:, k] for k, name in enumerate(self.points)}

    def save(self, path: Path) -> Path:
        np.savez(path, time=np.array(self.time), **self.displacement())
        return path
