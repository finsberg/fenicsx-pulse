# Cardiac elastodynamics benchmark

Aróstica et al. {cite}`arostica2025software` define a benchmark for cardiac elastodynamics solvers. Nine research groups solved it with their own codes and published the results, so a new solver can be checked against all of them. It tests:

- an orthotropic, nearly incompressible Holzapfel-Ogden material with viscous damping;
- an active stress and cavity pressures that follow the Bestel model {cite}`bestel2001biomechanical`;
- springs and dashpots on the epicardium and the base;
- inertia, through the generalized-$\alpha$ method.

There are two benchmark problems, one demo each:

- **[LV ellipsoid](lv_ellipsoid.py)** (Benchmark 1, Section 3 of the paper). A truncated ellipsoid, run in six cases:

  | Case | Pressure | Active stress | Material | Paper |
  |---|---|---|---|---|
  | `step0A` | none | $\sigma_0 = 1.5 \times 10^5$ Pa | Table 2 | Section 3.3.1 |
  | `step0B` | Table 4 | none | Table 2 | Section 3.3.2 |
  | `step1` | Table 4 | $\sigma_0 = 1.5 \times 10^5$ Pa | Table 2 | Section 3.4 |
  | `step2A` | Table 4 | $\sigma_0 = 2 \times 10^5$ Pa | three times stiffer | Section 3.5, Table 5 |
  | `step2B` | Table 4 | $\sigma_0 = 1 \times 10^5$ Pa | five times stiffer | Section 3.5, Table 5 |
  | `step2C` | Table 4 | $\sigma_0 = 2 \times 10^5$ Pa | three times softer | Section 3.5, Table 5 |

  Step 0 separates the active and the passive response, and step 1 is the full problem. The participants ran the step 2 cases without seeing each other's results.
- **[Biventricular geometry](biventricular.py)** (Benchmark 2, Section 4 of the paper). An idealized biventricular geometry with rule-based fibres and two cavity pressures. The benchmark provides two meshes, a coarse one (45 304 cells) and a fine one (121 133 cells), and the demo downloads either of them with its fibres.

## How we compare

Each participant reported the displacement over the beat at points in the wall:

- $\mathbf{p}_0 = (0.025, 0.03, 0)$ m and $\mathbf{p}_1 = (0, 0.03, 0)$ m in the LV;
- $\mathbf{p}_0$, $\mathbf{p}_1$ and $\mathbf{p}_2 = (0.025, 0, 0.072)$ m in the BiV.

Their traces are published in the [cardiac-benchmark-toolkit](https://github.com/Reidmen/cardiac_benchmark_toolkit) repository (MIT license), as is the whole dataset on Zenodo ([10.5281/zenodo.14260458](https://doi.org/10.5281/zenodo.14260458), CC-BY-4.0). [`fetch_reference.py`](https://github.com/finsberg/fenicsx-pulse/blob/main/demo/elastodynamics_benchmark/fetch_reference.py) reads them and stores, for each case, point and component, the smallest, median and largest value over the codes. These files are small and are kept in the `reference/` folder. The demos compare with them in [`comparison.py`](https://github.com/finsberg/fenicsx-pulse/blob/main/demo/elastodynamics_benchmark/comparison.py).

The figures below draw that range as a band, with the median as a grey line and pulse in color.

- **LV:** the band spans every code.
- **BiV:** the band spans the codes' quadratic (P2) solutions, which the demo also uses. The paper's main figures do the same. It shows the linear solutions separately, since they differ from the quadratic ones by more than 5 mm.

The demos stop after one time step when the documentation is built. The figures and videos here come from complete runs (1000 steps of 1 ms) on the benchmark's meshes, made by hand as described in [`media.py`](https://github.com/finsberg/fenicsx-pulse/blob/main/demo/elastodynamics_benchmark/media.py):

```bash
cd demo/elastodynamics_benchmark
for case in step0A step0B step1 step2A step2B step2C; do
    PULSE_BENCHMARK_CASE=$case PULSE_BENCHMARK_PSIZE=0.005 mpirun -n 12 python3 lv_ellipsoid.py
done
for mesh in coarse fine; do PULSE_BIV_MESH=$mesh mpirun -n 12 python3 biventricular.py; done
python3 media.py
```

The fine BiV mesh needs about 17 GB of memory for its LU factorization; the [demo](biventricular.py) shows how to run it out of core with less. On 12 processes, a time step took about 2 s for the LV cases, about 7 s for the coarse BiV mesh, and 40 to 45 s for the fine one, out of core. A beat is 1000 steps.

## Results

Every case was run to the end of the beat on the benchmark's meshes: the LV ellipsoid at a mesh size of 0.005 m (the benchmark's), the BiV on both of its meshes. The table gives, for each case, the largest distance by which pulse's displacement leaves the participants' band, over the points, the components and the beat, and the width of the band where that happens.

| Case | Largest excursion outside the band | Band width there |
|---|---|---|
| LV step 0A | 0.06 mm ($\mathbf{p}_1$, $u_z$) | 0.29 mm |
| LV step 0B | 0.38 mm ($\mathbf{p}_1$, $u_x$) | 10.9 mm |
| LV step 1 | 0.06 mm ($\mathbf{p}_1$, $u_z$) | 0.46 mm |
| LV step 2A | 0.05 mm ($\mathbf{p}_1$, $u_z$) | 0.46 mm |
| LV step 2B | 0.05 mm ($\mathbf{p}_1$, $u_z$) | 0.62 mm |
| LV step 2C | 0.06 mm ($\mathbf{p}_1$, $u_z$) | 0.46 mm |
| BiV coarse | 0.10 mm ($\mathbf{p}_0$, $u_z$) | 3.4 mm |
| BiV fine | 0.09 mm ($\mathbf{p}_1$, $u_x$) | 2.4 mm |

So pulse stays within, or a fraction of a millimetre outside, the range of the participating codes in every case. In each video the left panel shows the wall moved by the displacement and colored by its magnitude, and the right panel the displacement at the benchmark's points so far, over the bands. The LV is seen whole from the side, over its reference shape in grey. The BiV is cut along its long axis and seen from the cut, base up, apex down and the RV on the left, with the reference section in grey. Only $\mathbf{p}_2$ lies on the half that is shown.

:::::{tab-set}
::::{tab-item} LV step 0A
Active response, no pressure.

<video width="100%" controls preload="none" poster="">
  <source src="../../_static/benchmark_lv_step0A.mp4" type="video/mp4">
</video>

![LV step 0A](../../_static/benchmark_lv_step0A.png)
::::

::::{tab-item} LV step 0B
Passive response, no active stress.

<video width="100%" controls preload="none" poster="">
  <source src="../../_static/benchmark_lv_step0B.mp4" type="video/mp4">
</video>

![LV step 0B](../../_static/benchmark_lv_step0B.png)
::::

::::{tab-item} LV step 1
Active and passive response.

<video width="100%" controls preload="none" poster="">
  <source src="../../_static/benchmark_lv_step1.mp4" type="video/mp4">
</video>

![LV step 1](../../_static/benchmark_lv_step1.png)
::::

::::{tab-item} LV step 2A
Three times stiffer, $\sigma_0 = 2 \times 10^5$ Pa.

<video width="100%" controls preload="none" poster="">
  <source src="../../_static/benchmark_lv_step2A.mp4" type="video/mp4">
</video>

![LV step 2A](../../_static/benchmark_lv_step2A.png)
::::

::::{tab-item} LV step 2B
Five times stiffer, $\sigma_0 = 1 \times 10^5$ Pa.

<video width="100%" controls preload="none" poster="">
  <source src="../../_static/benchmark_lv_step2B.mp4" type="video/mp4">
</video>

![LV step 2B](../../_static/benchmark_lv_step2B.png)
::::

::::{tab-item} LV step 2C
Three times softer, $\sigma_0 = 2 \times 10^5$ Pa.

<video width="100%" controls preload="none" poster="">
  <source src="../../_static/benchmark_lv_step2C.mp4" type="video/mp4">
</video>

![LV step 2C](../../_static/benchmark_lv_step2C.png)
::::

::::{tab-item} BiV coarse
The coarse mesh, 45 304 cells.

<video width="100%" controls preload="none" poster="">
  <source src="../../_static/benchmark_biv_coarse.mp4" type="video/mp4">
</video>

![BiV coarse](../../_static/benchmark_biv_coarse.png)
::::

::::{tab-item} BiV fine
The fine mesh, 121 133 cells.

<video width="100%" controls preload="none" poster="">
  <source src="../../_static/benchmark_biv_fine.mp4" type="video/mp4">
</video>

![BiV fine](../../_static/benchmark_biv_fine.png)
::::
:::::

## Known differences

pulse does not solve exactly the benchmark's equations, in three ways:

- **Volumetric split.** pulse's Holzapfel-Ogden material uses $I_1 = \mathrm{tr}\,\mathbf{C}$. The benchmark uses the isochoric $I_1 = J^{-2/3}\mathrm{tr}\,\mathbf{C}$.
- **Fibre and sheet switch.** pulse switches the fibre and sheet terms on with a sharp step at $I_4 = 1$. The benchmark uses a sigmoid.
- **Bestel peaks.** The Bestel model, as `circulation.bestel` integrates it, reaches peaks up to 0.6 % below those quoted in the paper:

  | | pulse | paper |
  |---|---|---|
  | LV benchmark, active stress | 118 065 Pa | 118 817 Pa |
  | LV benchmark, pressure | 16 071 Pa | 16 118 Pa |
  | BiV benchmark, active stress | 120 092 Pa | 120 776 Pa |
  | BiV benchmark, RV pressure | 4 162 Pa | 4 171 Pa |

  The BiV benchmark's LV pressure peak, 16 490 Pa, agrees. A smaller time step does not change these numbers, and the cause is not known.

None of these differences shows at the benchmark's resolutions: in every case pulse stays within 0.4 mm of the codes' band, and within 0.1 mm in all but the passive LV case.

**The BiV fibres** are given at the nodes, as quadratic functions whose sign flips from node to node in about a fifth of the cells. The demo aligns the signs within each cell before it interpolates to the quadrature points (see the [demo](biventricular.py)). The paper attributes part of the spread between the codes in this benchmark to how each code brought the fibres to its quadrature points.

## References

```{bibliography}
:filter: docname in docnames
```
