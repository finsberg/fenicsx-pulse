"""Record the moving surface during a benchmark run, and turn finished runs into the figures
and videos the documentation shows.

A sibling module of the two demos in this directory, not a demo itself and not part of the
documentation build. The demos take one step under CI; the figures and videos in
``_static/`` come from full runs done by hand:

    cd demo/elastodynamics_benchmark
    for case in step0A step0B step1 step2A step2B step2C; do
        PULSE_BENCHMARK_CASE=$case PULSE_BENCHMARK_PSIZE=0.005 \\
            mpirun -n 12 python3 lv_ellipsoid.py
    done
    for mesh in coarse fine; do PULSE_BIV_MESH=$mesh mpirun -n 12 python3 biventricular.py; done
    python3 media.py

Two halves, kept apart:

:class:`SurfaceRecorder`
    Runs inside a simulation, on any number of processes. Gathers the boundary surface of the
    mesh once, and evaluates the displacement at its vertices every few steps. Needs dolfinx.
    ``demo/time_dependent/animation.py``'s ``FrameRecorder`` keeps each process's own values,
    so it records serial runs only; these runs need several processes.

:func:`main`
    Runs afterwards on the saved files. Needs pyvista, imageio-ffmpeg and matplotlib but not
    dolfinx, so redrawing a video does not mean rerunning a beat.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

import comparison

logger = logging.getLogger("media")

HERE = Path(__file__).parent
STATIC = HERE.parent.parent / "_static"

#: What each run is called in the documentation, where it writes, and what it shows
RUNS = {
    "lv_step0A": ("results-lv-step0A", "LV, step 0 case A: active response"),
    "lv_step0B": ("results-lv-step0B", "LV, step 0 case B: passive response"),
    "lv_step1": ("results-lv-step1", "LV, step 1: active and passive response"),
    "lv_step2A": ("results-lv-step2A", "LV, step 2 case A: stiffer, stronger"),
    "lv_step2B": ("results-lv-step2B", "LV, step 2 case B: stiffest, weaker"),
    "lv_step2C": ("results-lv-step2C", "LV, step 2 case C: softer, stronger"),
    "biv_coarse": ("results-biv-coarse", "BiV, coarse mesh"),
    "biv_fine": ("results-biv-fine", "BiV, fine mesh"),
}


class SurfaceRecorder:
    """Keep the displacement of the boundary surface every ``every`` steps, or with
    ``volume=True`` of every cell, so that the video can show a cut through the wall.

    The surface (or the cells) is gathered on every process when the recorder is made: its
    triangles from the exterior facets each process owns (or the corners of the cells it
    owns), and its vertices made unique by their coordinates. Each record evaluates the
    displacement at those vertices, which works the same on any number of processes, and
    rank 0 keeps the values.
    """

    def __init__(self, u, every: int = 10, enabled: bool = True, volume: bool = False):
        import dolfinx

        self.u = u
        self.every = max(int(every), 1)
        self.enabled = enabled
        self.frames: list[np.ndarray] = []
        self.times: list[float] = []
        if not enabled:
            return
        mesh = u.function_space.mesh
        comm = mesh.comm
        tdim = mesh.topology.dim
        self.volume = volume
        self.rank = comm.rank
        if volume:
            num_cells = mesh.topology.index_map(tdim).size_local
            nodes = mesh.geometry.dofmap[:num_cells]
            # The corners of each cell (quadratic geometries keep the corners first)
            self._set_points(
                comm, mesh.geometry.x[nodes[:, :4]], mesh.geometry.x[nodes].mean(axis=1),
            )
            return
        mesh.topology.create_connectivity(tdim - 1, tdim)
        facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
        facets = facets[facets < mesh.topology.index_map(tdim - 1).size_local]
        nodes = dolfinx.mesh.entities_to_geometry(mesh, tdim - 1, facets)
        # The corners of each triangle, as coordinates (quadratic geometries keep the corners),
        # ordered so that its normal points out of the cell it bounds
        triangles = mesh.geometry.x[nodes[:, :3]]
        f2c = mesh.topology.connectivity(tdim - 1, tdim)
        cells = np.array([f2c.links(f)[0] for f in facets], dtype=np.int32)
        centroids = mesh.geometry.x[mesh.geometry.dofmap[cells]].mean(axis=1)
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        inward = np.einsum("ij,ij->i", normals, triangles.mean(axis=1) - centroids) < 0
        triangles[inward] = triangles[inward][:, [0, 2, 1]]
        self._set_points(comm, triangles, centroids)

    def _set_points(self, comm, shapes: np.ndarray, centroids: np.ndarray) -> None:
        """Gather ``shapes`` (triangles or cells, as the coordinates of their corners) from
        every process and number their corners once each."""
        corners_per_shape = shapes.shape[1]
        corners = np.concatenate(comm.allgather(shapes)).reshape(-1, 3)
        self.points, first, inverse = np.unique(
            np.round(corners, 12),
            axis=0,
            return_index=True,
            return_inverse=True,
        )
        self.connectivity = inverse.reshape(-1, corners_per_shape)
        # A point on the boundary can fall just outside every cell in the point search, and
        # its displacement then comes back as NaN. Evaluate a millionth of the way towards
        # the centroid of a cell it bounds instead.
        owners = np.repeat(centroids, corners_per_shape, axis=0)
        owners = np.concatenate(comm.allgather(owners))[first]
        self.evaluation_points = self.points + 1e-6 * (owners - self.points)

    def record(self, t: float, step: int) -> None:
        import scifem

        if not self.enabled or step % self.every:
            return
        values = scifem.evaluate_function(self.u, self.evaluation_points)
        if not np.isfinite(values).all():
            raise RuntimeError("the displacement could not be evaluated at every point")
        self.frames.append(values.copy())
        self.times.append(float(t))

    def save(self, path: Path) -> Path | None:
        if not self.enabled or self.rank != 0 or not self.frames:
            return None
        np.savez_compressed(
            path,
            points=self.points,
            **{"tetrahedra" if self.volume else "triangles": self.connectivity},
            u=np.array(self.frames),
            time=np.array(self.times),
        )
        return Path(path)


# --- rendering ----------------------------------------------------------------------------


def _trace_panel(case, traces, t_now, width_px, height_px, dpi=100):
    """The displacement at the benchmark's points so far, over the codes' band."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref = comparison.read_reference(case)
    points = [k for k in traces.files if k != "time"]
    fig, axes = plt.subplots(
        3,
        1,
        sharex=True,
        figsize=(width_px / dpi, height_px / dpi),
        dpi=dpi,
    )
    time = traces["time"]
    upto = time <= t_now + 1e-9
    for c, (ax, component) in enumerate(zip(axes, comparison.COMPONENTS)):
        for k, point in enumerate(points):
            key = f"{point}_{component}"
            ax.fill_between(
                ref["time_s"],
                ref[f"{key}_min"] * 1e3,
                ref[f"{key}_max"] * 1e3,
                color=f"C{k}",
                alpha=0.2,
                lw=0,
            )
            ax.plot(
                time[upto],
                traces[point][upto, c] * 1e3,
                color=f"C{k}",
                lw=1.3,
                label=point,
            )
        ax.axvline(t_now, color="0.3", lw=0.6)
        ax.set_ylabel(f"$u_{component[1]}$ (mm)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_xlim(0, 1)
    axes[0].legend(fontsize=7, frameon=False, ncol=len(points), loc="upper right")
    axes[0].set_title("lines: pulse; bands: benchmark codes", fontsize=8)
    axes[-1].set_xlabel("time (s)", fontsize=8)
    fig.tight_layout()
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return image


def render(case: str, folder: Path, output: Path, title: str, fps: int = 20, size=(1100, 520)):
    """Write ``output`` (mp4): the mesh warped by the displacement and coloured by its
    magnitude on the left, the traces at the points on the right.

    A run that recorded every cell (``volume.npz``, the BiV) is shown cut along its long axis
    by the plane y = 0 and seen from the cut, base up, apex down and the RV on the left, with
    the section of the reference shape in grey. A run that recorded its surface
    (``surface.npz``, the LV) is shown whole, from the side.
    """
    import imageio.v2 as imageio
    import pyvista as pv

    pv.OFF_SCREEN = True
    traces = np.load(folder / "points.npz")
    clipped = (folder / "volume.npz").exists()
    frames = np.load(folder / ("volume.npz" if clipped else "surface.npz"))
    points, u = frames["points"], frames["u"]
    if clipped:
        # Every cell, cut along the long axis through the plane y = 0 so that both cavities show
        tets = frames["tetrahedra"]
        cells = np.hstack([np.full((len(tets), 1), 4), tets]).ravel()
        grid = pv.UnstructuredGrid(cells, np.full(len(tets), pv.CellType.TETRA), points.copy())
        outline = grid.extract_surface(algorithm="dataset_surface", pass_pointid=True)
    else:
        triangles = frames["triangles"]
        faces = np.hstack([np.full((len(triangles), 1), 3), triangles]).ravel()
        surface = pv.PolyData(points.copy(), faces)
        outline = pv.PolyData(points.copy(), faces)
    # The benchmark's points, moved with the tissue
    marker_names = [k for k in traces.files if k != "time"]
    markers = np.array([comparison.POINTS["biv"][k] for k in marker_names])
    # Each point keeps the colour it has in the traces, C0, C1, C2
    colours = ["#1f77b4", "#ff7f0e", "#2ca02c"][: len(marker_names)]
    magnitude = np.linalg.norm(u, axis=2) * 1e3
    clim = (0.0, float(np.nanmax(magnitude)))

    def shown(i):
        if not clipped:
            surface.points = points + u[i]
            surface["|u| (mm)"] = magnitude[i]
            return surface
        grid.points = points + u[i]
        grid["|u| (mm)"] = magnitude[i]
        # Remove the half y > 0, the side the camera looks from
        return grid.clip(normal=(0.0, 1.0, 0.0), origin=(0.0, 0.0, 0.0), crinkle=False)

    width, height = size
    view = int(width * 0.5)
    plotter = pv.Plotter(off_screen=True, window_size=(view, height))
    plotter.set_background("white")
    scalar_bar = {
        "title": "displacement (mm)",
        "vertical": False,
        "position_x": 0.2,
        "position_y": 0.04,
        "width": 0.6,
        "height": 0.06,
        "color": "black",
        "title_font_size": 14,
        "label_font_size": 12,
    }

    def draw(i):
        # Replacing the actor every frame is simplest: a clip is a new mesh each time
        plotter.add_mesh(
            shown(i),
            scalars="|u| (mm)",
            clim=clim,
            cmap="viridis",
            name="heart",
            smooth_shading=not clipped,
            scalar_bar_args=scalar_bar,
        )
        if clipped:
            # The wall's section, so that the cut walls stand out from the cavities behind
            moved = outline.copy()
            moved.points = outline.points + u[i][outline["vtkOriginalPointIds"]]
            plotter.add_mesh(
                moved.slice(normal=(0.0, 1.0, 0.0), origin=(0.0, 0.0, 0.0)),
                color="black",
                line_width=2,
                name="section",
            )

    draw(0)
    if clipped:
        # The reference shape's section by the cutting plane, as a grey outline
        plotter.add_mesh(
            outline.slice(normal=(0.0, 1.0, 0.0), origin=(0.0, 0.0, 0.0)),
            color="grey",
            line_width=1.5,
        )
        # Seen from the side the cut faces: base up, apex down and the RV (at +z) on the left
        plotter.camera_position = [(0.04, 0.3, 0.02), (0.04, 0.0, 0.02), (-1.0, 0.0, 0.0)]
        # Only the points on the cut face or behind it can be seen
        visible = markers[:, 1] <= 1e-9
        markers = markers[visible]
        marker_names = [n for n, v in zip(marker_names, visible) if v]
        colours = [c for c, v in zip(colours, visible) if v]
    else:
        plotter.add_mesh(outline, style="wireframe", color="lightgrey", opacity=0.15)
        # The base is the plane x = 0 and the apex at negative (LV) or positive (BiV) x: put
        # the long axis vertical and look from the side
        plotter.camera_position = "yz"
        plotter.camera.azimuth = 50
        plotter.camera.elevation = 15
        plotter.camera.up = (1.0, 0.0, 0.0) if case.startswith("lv") else (-1.0, 0.0, 0.0)
    plotter.reset_camera()
    plotter.camera.zoom(1.05)
    label = plotter.add_text("", position=(12, height - 52), font_size=9, color="black")
    dots = [pv.PolyData(markers[k : k + 1].copy()) for k in range(len(marker_names))]
    for k, dot in enumerate(dots):
        plotter.add_mesh(dot, color=colours[k], point_size=12, render_points_as_spheres=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        output,
        fps=fps,
        codec="libx264",
        quality=7,
        macro_block_size=8,
    )
    for i, t in enumerate(frames["time"]):
        draw(i)
        index = min(np.searchsorted(traces["time"], t - 1e-9), len(traces["time"]) - 1)
        moved = markers + np.array([traces[name][index] for name in marker_names])
        for k, dot in enumerate(dots):
            dot.points = moved[k : k + 1]
        label.input = f"{title}\nt = {t:.2f} s"
        plotter.render()
        left = plotter.screenshot(return_img=True)
        right = _trace_panel(case, traces, t, width - view, height)
        writer.append_data(np.hstack([left[:, :, :3], right[: left.shape[0]]]))
    writer.close()
    plotter.close()
    return output


def comparison_figure(case: str, folder: Path, output: Path, title: str) -> dict:
    traces = np.load(folder / "points.npz")
    displacement = {k: traces[k] for k in traces.files if k != "time"}
    comparison.plot_comparison(case, traces["time"], displacement, output, title=title)
    return comparison.compare(case, traces["time"], displacement)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="runs to draw (default: every finished run)")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    summary = {}
    for name in args.names or list(RUNS):
        folder, title = RUNS[name]
        folder = HERE / folder
        if not (folder / "points.npz").exists():
            logger.warning(f"{name}: no {folder / 'points.npz'}, run the demo in full first")
            continue
        traces = np.load(folder / "points.npz")
        if traces["time"][-1] < 1.0 - 1e-6:
            logger.warning(f"{name}: the run stops at t = {traces['time'][-1]:.3f} s")
            continue
        figure = STATIC / f"benchmark_{name}.png"
        summary[name] = comparison_figure(name, folder, figure, title)
        logger.info(f"{name}: wrote {figure}")
        if not args.no_video:
            video = render(name, folder, STATIC / f"benchmark_{name}.mp4", title)
            logger.info(f"{name}: wrote {video}")
    (HERE / "results_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
