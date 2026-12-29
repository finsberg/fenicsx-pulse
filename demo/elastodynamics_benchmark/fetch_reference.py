"""Write the participants' results of the benchmark of Aróstica et al. (2025) as small CSV files.

The time curves of every participating code are published as pickles in the
[cardiac-benchmark-toolkit](https://github.com/Reidmen/cardiac_benchmark_toolkit) repository
(MIT license). For each case this reads them from a fixed commit, puts every code's curves on
one time grid (0 to 1 s in steps of 10 ms, as published; a few codes reported at 1 ms and
999 ms instead of 0 and 1 s, and are interpolated) and writes, per point and component, the
smallest, median and largest displacement over the codes, in metres, to
``reference/<case>.csv``. The demos compare with these.

For the biventricular cases only the quadratic (P2) solutions are taken, as in Figs. 15 and
16 of the paper: the toolkit also holds each code's linear solution (``*_p1``), which the
paper compares separately (Figs. 17 and 18) and which differs from the quadratic one by more
than 5 mm. The demos solve for a quadratic displacement. Every monoventricular file is taken,
as in the paper's figures.

The pickles are read with an unpickler that accepts numpy arrays and nothing else, so a
changed file cannot run code here.

Run by hand, not as part of the documentation build::

    python3 fetch_reference.py
"""

from __future__ import annotations

import csv
import io
import pickle
import urllib.request
from pathlib import Path

import numpy as np

COMMIT = "e8d47553cfc83eb274eba3e177de33148e7f441c"
URL = f"https://raw.githubusercontent.com/Reidmen/cardiac_benchmark_toolkit/{COMMIT}/results/data"
API = (
    "https://api.github.com/repos/Reidmen/cardiac_benchmark_toolkit/git/trees/"
    f"{COMMIT}?recursive=1"
)
HERE = Path(__file__).parent
OUT = HERE / "reference"
TIME = np.round(np.linspace(0.0, 1.0, 101), 10)
COMPONENTS = ("ux", "uy", "uz")

#: Our name of each case, and the prefix of its files in the toolkit
CASES = {
    "lv_step0A": "monoventricular_nonblinded_step_0A",
    "lv_step0B": "monoventricular_nonblinded_step_0B",
    "lv_step1": "monoventricular_nonblinded_step_1",
    "lv_step2A": "monoventricular_blinded_A",
    "lv_step2B": "monoventricular_blinded_B",
    "lv_step2C": "monoventricular_blinded_C",
    "biv_coarse": "biventricular_coarse",
    "biv_fine": "biventricular_fine",
}


class _NumpyOnly(pickle.Unpickler):
    ALLOWED = {
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
    }

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"refused to load {module}.{name}")
        return super().find_class(module, name)


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def _files() -> list[str]:
    import json

    tree = json.loads(_get(API))["tree"]
    return [Path(t["path"]).name for t in tree if t["path"].startswith("results/data/")]


def _group(name: str, prefix: str) -> str:
    return name[len(prefix) + len("_group_") :].rsplit(".", 1)[0]


def fetch(case: str, prefix: str, files: list[str]) -> Path:
    names = sorted(f for f in files if f.startswith(prefix + "_group_"))
    if case.startswith("biv"):
        names = [n for n in names if not _group(n, prefix).endswith("_p1")]
    curves: dict[str, dict[str, np.ndarray]] = {}
    groups = []
    for name in names:
        data = _NumpyOnly(io.BytesIO(_get(f"{URL}/{name}"))).load()
        t = np.asarray(data["time"], dtype=float)
        groups.append(_group(name, prefix))
        for point, values in data["displacement"].items():
            for c in COMPONENTS:
                u = np.interp(TIME, t, np.asarray(values[c], dtype=float))
                curves.setdefault(f"{point}_{c}", []).append(u)  # type: ignore[attr-defined]
    columns = ["time_s"]
    table = [TIME]
    for key, rows in curves.items():
        stack = np.array(rows)
        for stat, values in (
            ("min", stack.min(0)),
            ("median", np.median(stack, 0)),
            ("max", stack.max(0)),
        ):
            columns.append(f"{key}_{stat}")
            table.append(values)
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{case}.csv"
    with open(path, "w", newline="") as f:
        f.write(f"# {prefix}, codes: {' '.join(groups)}\n")
        f.write(f"# from github.com/Reidmen/cardiac_benchmark_toolkit at {COMMIT} (MIT)\n")
        writer = csv.writer(f)
        writer.writerow(columns)
        for row in np.array(table).T:
            writer.writerow([f"{row[0]:.3f}", *(f"{v:.6e}" for v in row[1:])])
    return path


def main() -> None:
    files = _files()
    for case, prefix in CASES.items():
        print(f"{case}: wrote {fetch(case, prefix, files)}")


if __name__ == "__main__":
    main()
