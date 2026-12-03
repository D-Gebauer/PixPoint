# Changelog

## 8.2.1 (2026-12-03)

**Fix: patch centres are used exactly as given.** The patch disc, the aperture
disc, the aperture filter and the tangential direction of `Integrated3PCF` now
all refer to the patch centre itself, at full resolution and on a coarse
aperture level. This replaces the snapping of 8.2.0 (the constructor no longer
moves the centres; `pixpoint.utils.snap_to_pixel_centres` stays as a helper)
and fixes four things:

- **Coarse aperture level off centre.** With `aperture_nside` the aperture
  disc and filter sat on the centre of the coarse pixel that contains the patch
  centre, the pair disc on the patch centre. Centres from a HEALPix grid coarser
  than `aperture_nside` (`select_patch_centers`, `from_mask`) are vertices of
  the aperture level, so the offset was always close to its maximum, half a
  coarse pixel diagonal. On a DES-like Nside-1024 shear map this biased
  $\zeta_+$ by $-4\,\%$ ($\theta_Q = 30'$, `aperture_nside=512`) to $-19\,\%$
  (`aperture_nside=256`) against full-resolution apertures. The cells of the
  degraded map are now taken in the disc about the patch centre, with filter,
  tangential direction and the moment expansion about that centre: the same
  measurement is within $0.01\,\%$ and $0.15\,\%$ of full resolution
  ($1.5\,\%$ with `aperture_nside=128`, a pixel as large as $\theta_Q$). The
  coarse level is again exactly the full-resolution statistic of the degraded
  map at the same centres.
- **Scalar aperture without its central pixel.** $M_{\rm g}$ with a filter U
  (`m_g(..., aperture_filter=U)`, `OnePoint` `k` statistics with a filter) was
  summed over the shear aperture's pixels, which left out the pixel at the
  centre, where U has its maximum: the aperture missed $A_{\rm pix}\,U(0)\,
  f_c$. On a DES-like Nside-1024 map the aperture mass of the convergence was
  $1.0\,\%$ below that of the shear at $\theta_Q = 30'$ ($0.1\,\%$ at $70'$;
  now $0.01\,\%$ and $0.05\,\%$), and on a Gaussian test map $3\,\%$ and
  $11\,\%$ low for pixels of $0.23$ and $0.46\,\theta_Q$.
  A pixel (or coarse cell) centred on the patch centre now stays in the
  aperture disc: it carries $U(0)$ for a scalar filter (nothing if the filter
  diverges there) and, having no tangential direction, nothing for the shear.
  It counts in the aperture's area and weight sum, so $M_{\rm ap}$ at such a
  centre changes at rounding level for uniform weights and by a relative
  $(w_c - \bar w)/(N \bar w)$ otherwise ($N$ pixels in the disc).
- **Centre selection and coverage about another point.** `select_patch_centers`
  / `from_mask` and the coverage cut of `OnePoint` are computed about the grid
  centre; the measurement is now made about the same point.
- **Symmetric centre sets.** Moving a vertex centre to one of its four pixels
  cannot follow the symmetries of the HEALPix grid. With exact centres the map
  rotated by a grid symmetry, measured at centres $c$, equals the map measured
  at the rotated centres, for the pair statistics and the apertures, at full
  resolution and with `aperture_nside`.

Results change for every centre that is not an `nside` pixel centre (against
8.1.0: the filter moves onto the centre; against 8.2.0: the patch moves back to
the requested centre), for every coarse aperture level, and for the scalar
filter aperture at pixel centres. At `nside` pixel centres the pair statistics
are unchanged, and so is $M_{\rm ap}$ with full-resolution apertures up to the
weight sum above.

On a coarse aperture level the moment expansion (`cell_moments`) is in polar
coordinates about the patch centre, which can now lie inside a cell. It is
regular there for a filter that is smooth at the centre ($Q \propto \theta^2$,
$U' \propto \theta$: all shipped filters). A cell centred on the patch centre
gets no correction for the shear and the isotropic second-order term for a
scalar filter; for a filter that is not smooth at the centre the cells within
one cell size of it keep their plain term. Finite-difference derivatives of a
custom filter are taken with $|\theta - h|$ below the step.

**Pair files.** A pair file stores its aperture geometry. Files of PixPoint
≤ 8.2.0 keep theirs when loaded, and a scalar filter is evaluated about the
same pixel centre, so results from them do not change; a `UserWarning` says so
when that pixel centre is not the patch centre. `find_aperture_pairs()`
rebuilds the apertures about the patch centres. New files carry the attribute
`aperture_centre = "exact"`; the format version is unchanged.

Tests: `tests/test_patch_centres.py` (replaces `tests/test_centre_snapping.py`):
apertures against sums from vector geometry at vertex, arbitrary and pixel
centres, the rotation symmetry, the coarse level against the degraded map,
legacy pair files; `tests/test_cell_moments.py`: the exact child sums are taken
about the patch centre, with a cell at and next to the centre and a filter
that is singular there; the references of `tests/test_end_to_end.py` and
`tests/test_onepoint.py` are about the patch centre.

## 8.2.0 (2026-12-03)

**Fix: `Integrated3PCF` puts every patch centre on a pixel centre.** The
aperture filter $Q$ and the tangential angles of $M_{\rm a}$ are evaluated
about the centre of the pixel that contains the patch centre (`hp.ang2pix`),
but the aperture and pair discs were drawn around the patch centre itself.
For a centre that is not a pixel centre the filter sat off the disc centre by
up to half a pixel diagonal. This includes the usual case of centres on a
coarser HEALPix grid (`select_patch_centers`, `from_mask`): those are vertices
of four `nside` pixels, where `ang2pix` breaks the tie in a direction that
does not follow the symmetries of the grid, so a map rotated by 90° about the
pole (a symmetry of the HEALPix grid) did not give the measurement at the
rotated centres. The constructor now moves each centre to the centre of its
`nside` pixel (new `pixpoint.utils.snap_to_pixel_centres`); `phi_center` and
`theta_center` hold the moved centres, so filter and discs are concentric.
Results at centres that were not pixel centres change. Pair files written
before keep the centres stored in them when loaded: rebuild them to get the
fix. With `aperture_nside` the coarse aperture disc (and the patch-mean top
hat) is now drawn about the centre of the coarse pixel that contains the
centre, where its filter was already evaluated, so the coarse level is
concentric as well and stays equal to the aperture statistics of the degraded
map. `OnePoint` builds its apertures with the same code: its centres (pixel
centres of `centre_nside`, vertices at `nside`) move to `nside` pixel centres
too, and its values change accordingly; its coverage cut is still computed
about the grid centre. New tests `tests/test_centre_snapping.py`; the seed of
the sampled pairs in the `cell_moments` expansion gate changed (the old sample
missed the factor-2 margin with the moved centres; one in three samples
misses it with or without them).

**Breaking: `Global3PCF` uses the shear convention of the other estimators.**
It measured its position angles from east towards north and projected the
shear as $-\gamma e^{-2i\beta}$, i.e. with the opposite handedness to
`Global2PCF`, `Integrated3PCF` and `OnePoint` ($-\gamma e^{+2i\varphi}$ in the
east angle): it measured the conjugate (mirror-image) field, with the opening
angle reversed, so the same `flip_g1` meant different things for the 2- and
the 3-point functions (matching TreeCorr needed `flip_g1=True` for one and no
flip, plus a complex conjugation, for the other). Now `Global3PCF` measures
every angle from west towards north (the sense of the (west, north) shear
frame): the projected shear is exactly $\gamma_{\rm t} + i\gamma_\times$ of
the two-point estimators, the opening angle runs in TreeCorr's sense, and
TreeCorr `LogMultipole` on a catalogue with the same flags gives the same
multipoles up to its centre projection (index shift), leg labels and the
sign $(-1)^{n_{\rm shear}}$. No kernel changed: `preprocess` stores
$\pi - \varphi$ of the pair finder. Pair files are format 2; format-1 files are
converted when loaded. Multipoles measured with 8.1.0 and earlier are not
comparable with the new ones (for scalar-only `kkk` they are the complex
conjugate). New gate G7 (`tests/test_global_3pcf.py`): a field that is purely
tangential about one pixel in the two-point convention has `Global2PCF.kg`
$\gamma_{\rm t} = 1$ and projects to exactly 1 at every outer vertex of the
3PCF.

**Documentation: the shear convention is stated correctly.** No code change;
every estimator measures what it measured before. `docs/conventions.md` and
`docs/estimator_note.md` wrote the textbook rotation $-\gamma e^{-2i\varphi}$
together with a position angle measured from east towards north, which is not
what PixPoint (or TreeCorr) computes. They now say that the shear components
are expected in the local (west, north) frame, that with the east-to-north
angle the rotation is $\gamma_{\rm t} + i\gamma_\times = -\gamma e^{+2i\varphi}$,
and which flags each map convention needs: healpy spin-2 maps (e.g.
Kaiser–Squires with `hp.alm2map_spin`) `flip_g1=True`, IAU maps both flips,
TreeCorr-frame maps none. The moment expansion in the estimator note is
written out for PixPoint's sign instead of with a sign symbol.

## 8.1.0 (2026-11-04)

**`Global2PCF` sizes its tiles for packed pairs before searching.** Packed
pairs (`pack_pairs=True`, `pack_host_pairs=True`) index their map rows with
16-bit indices local to the row block of their (tile, resolution level), so a
block may hold at most 65536 rows. The default tiles (`tile_nside=None`: the
smallest tiles whose side is still >= `theta_max`) ignored that, and at
`nside=2048` with bins up to 250′ a full tile at the finest treecode level
holds 65536 core pixels plus its halo (70363 rows on DES Y3): the pair search
ran to the end and the packing step then raised. Now:

- Before any pair search, `Global2PCF` bounds every packed row block from the
  footprint alone
  (`pixpoint.global_geometry.packed_block_rows_bound`; 1–6 s per tiling at
  nside 2048 with the treecode, 14 s at full resolution, on 32 cores): the
  whole core of the tile at that level, plus the halo
  elements that can pair with it -- in a reached tile, with a higher id than
  the core's lowest (the tile that owns a pair is the one of its lower id),
  and within the search radius of the tile's edge. The bound is never below
  the real block (gated per block against the packed payload): on DES Y3 at
  nside 2048, k = 2.9 and `tile_nside` 8 it is 72624 rows for a real largest
  block of 70363 (+3 %).
- With `tile_nside=None` the tiles are halved in side until the bound fits
  (at most to the coarsest treecode level). A configuration whose bound fits
  keeps exactly the tiles it had, so its results and pair files do not change;
  only one whose largest block is within the bound's margin of the limit (or
  above it, which used to fail) gets finer tiles. The estimate
  does not depend on the tiling (tile invariance is a gate). On DES Y3 with
  bins up to 250′ the choice is `tile_nside` 8 at nside 512 and 1024
  (unchanged), 16 at nside 2048 with k = 2.9, and 64 at nside 2048 at full
  resolution (whose halo of 250′ alone nearly fills a block).
- An explicit `tile_nside` is kept; if the bound exceeds the limit a warning
  names a `tile_nside` that fits (or says to use `pack_pairs=False`). The bound
  is conservative, so the exact check of the packing step still decides.
- `Global2PCF.packed_block_rows_bound`: the bound the choice was made with
  (`None` without packing). It is refined only as far as the decision needs,
  so a tiling that fits easily reports a coarse value (63188 for a real
  largest block of 19477 at nside 1024); for the tight bound of every block
  call `packed_block_rows_bound` without `limit`.

Cost of finer tiles (A100, DES Y3, nside 1024, 20 bins 2.5′–250′, 4 bins,
float32 maps, float64 accumulation, `pack_host_pairs`,
`benchmarks/global/bench_tiles.py`, k = 2.9, 1.45 × 10⁸ pairs): `tile_nside`
8 → 16 makes `find_pairs` 2.6× slower (52 → 138 s: every tile searches its own
halo) and the measurements 10–18 % faster (`gg` 20.1 → 17.5 ms, `kk` 6.3 →
5.2 ms, `kg` 34.2 → 30.9 ms per map; smaller row blocks, more local gathers);
`prepare` and device memory barely change. So the automatic choice refines
only when packing needs it (`benchmarks/global/RESULTS.md`).

A pair file saved by 8.0.x is loaded only into an estimator with the same
tiles; if the new check would choose finer tiles for it, pass the file's
`tile_nside` explicitly. `Global3PCF` does not pack pairs and is unchanged;
`Integrated3PCF` patches are part of the estimator and are never resized.

**Also in this release.**

- Citing: the Zenodo DOI is the one for all versions,
  `10.5281/zenodo.23915406` (`docs/citing.md`, `CITATION.cff`, the README
  badge); the per-version DOI is no longer quoted.

## 8.0.1 (2026-11-03)

**Fix: the GPU kernels compile with CuPy 13 again.** Two comment lines added
with the moment-carrying cells in 8.0.0 (`cuda/pair_tiles.cuh`,
`cuda/aperture_tomo.cu`) contained a non-ASCII character. CuPy 13 encodes a
kernel source as ASCII when it is compiled with `name_expressions`, which
PixPoint always does, so with CuPy 13 every kernel built from those files
failed to compile: the packed ξ± kernel and the aperture-mass kernels, i.e.
`Integrated3PCF.gg` and `OnePoint` on the GPU. The packed path then raised a
misleading "packed ξ± kernel is unavailable" error. CuPy 14 was not affected,
and neither was any result: a measurement either failed or was correct. The
sources are ASCII again, and `tests/test_cuda_sources.py` keeps every
`cuda/*.cu` and `*.cuh` file ASCII.

**Also in this release.**

- Tests for every refusal of `load_pairs` (a pair file from another
  estimator, binning, angular range, mask, format or treecode level), so a
  broken check cannot measure the wrong estimator silently.
- Removed the internal, unused `PairFinder.get_pairs_patch` (per-bin split)
  and its `PairGeometry` wrapper; every pair search goes through
  `get_pairs_patch_flat`. Neither was exported or documented.
- PyPI classifier `Development Status :: 5 - Production/Stable` (was
  `4 - Beta`, left over from 2025).
- Citing: the Zenodo DOI (`CITATION.cff`, `docs/citing.md`), one per release
  plus `10.5281/zenodo.23915406` for all versions.

## 8.0.0 (2026-11-03)

**Renamed: CosmoFuse is now PixPoint.** The distribution and the import are
`pixpoint` (`pip install pixpoint`, `from pixpoint import Global2PCF`); there
is no `CosmoFuse` alias package, so `import CosmoFuse` becomes `import
pixpoint` and nothing else changes in the API. The repository moved to
`github.com/D-Gebauer/PixPoint` (GitHub redirects the old URL) and the
documentation to `pixpoint.readthedocs.io`. Pair files written by
`Global2PCF` / `Global3PCF` carry the new `kind` strings
`pixpoint.Global2PCF` / `pixpoint.Global3PCF`; files with the old names are
still read. The HDF5 writers store `pixpoint_version` instead of
`cosmofuse_version`. Earlier entries of this changelog keep the old name.

**Documentation.** A Sphinx site (`docs/`, Markdown via MyST, the furo
theme) replaces the long README: getting started, concepts for cosmologists
who have never touched a GPU, one guide per estimator with `Global2PCF`
first, the treecode and its price, running on GPUs in plain terms, files
and streaming, conventions (shear signs, bin labels, the 3PCF projection),
the formal estimator note, an autodoc API reference, citing (references
checked), and contributing. `make docs` builds it with warnings as errors,
CI builds it on every push, `.readthedocs.yaml` publishes it. The repository
gains CONTRIBUTING.md, a Contributor Covenant code of conduct, SECURITY.md,
CITATION.cff, issue and pull-request templates; the README is rewritten
around `Global2PCF`.

**Packaging.** PixPoint is on PyPI (`pip install pixpoint`) and archived on
Zenodo with a DOI per release. A published GitHub release triggers
`.github/workflows/publish.yml`, which builds, checks and test-installs the
sdist and wheel and uploads them by trusted publishing; `.zenodo.json` holds
the Zenodo metadata. The `gpu` extra installs `cupy-cuda12x` (it named
`cupy`, CuPy's source distribution, which compiles on install).

**Breaking.** The estimators lose the two pieces of error estimation they
had grown. PixPoint measures; covariances, jackknives and projections are
the analysis's job. Before and after:

| 7.7.0 | 8.0.0 |
|---|---|
| `import CosmoFuse` | `import pixpoint` (no alias package) |
| `TwoPointResult.tile_num[name]`, `.tile_weight`, `.n_tiles` | `num[name]`, `weight`: the sums over the footprint, `(ncomb, nbins)` |
| `TwoPointResult.jackknife()` | removed: one `Global2PCF` per region, or a mask per region |
| `result_a + result_b` concatenates the tiles | adds the sums |
| `ThreePointResult.to_centroid()` | removed: convert the theory to the x-projection per triangle |
| `Integrated3PCF.compute_sumofweights()`, `sumofweights=` on `gg` / `kk` / `kg` | removed: the kernels accumulate Σ w_i w_j in the same pass |
| `Integrated3PCF.zeta_*()`, `calculate_all_zetas()` | `IntegratedResult.zetas()`, `pixpoint.correlation_helpers` |
| pair-file `kind` `CosmoFuse.Global2PCF` / `CosmoFuse.Global3PCF` | `pixpoint.Global2PCF` / `pixpoint.Global3PCF` (old files still read) |
| HDF5 attribute `cosmofuse_version` | `pixpoint_version` |
| treecode cells carry Σ w and the weighted mean | plus the dipole and quadrupole (`cell_moments="quad"`); `cell_moments=None` is the 7.7.0 estimator |
| — | `OnePoint`, `OnePointResult`, `OnePointWriter`, `ResultWriter`, `result_arrays` |

- **`TwoPointResult` holds the sums, not the per-tile sums.** `num[name]` and
  `weight` are `(ncomb, nbins)` float64 arrays, Σ w_i w_j f_i f_j and Σ w_i w_j
  over every pair of the footprint; `tile_num`, `tile_weight`, `n_tiles` and
  `jackknife()` are gone, and `+` adds two results instead of concatenating
  their tiles. One device reduces its tiles exactly as the old properties
  did (same float64 sum over the same array), so single-device estimates are
  unchanged; with `device=[...]` every device reduces its own tiles and the
  totals add in device order, so a multi-device result now equals the
  single-device one to the order of that final add (gate: ≤ 1e-13 of the
  largest sum, `tests/test_global_multi_device.py`) instead of bitwise. Tiles
  remain the unit of the pair search, of the device split and of the pair
  files (format unchanged); a tile-wise jackknife is a different measurement
  (one `Global2PCF` per region, or a mask per region), not a result method.
- **`ThreePointResult.to_centroid()` removed.** `Global3PCF` reports spin-2
  values in the x-projection (every vertex projected along its leg to the
  centre, f̃ = −f e^{−2iβ}); a theory prediction is converted to that
  projection per triangle. The flat-sky rotation to the centroid projection
  lives on in the paper repository's scripts.
- **`compute_sumofweights()` and the `sumofweights=` keyword of `gg`, `kk`,
  `kg` removed.** The tomographic kernels accumulate Σ w_i w_j in the same
  pass over the pairs on both backends, so a precomputed sum only replaced the
  kernel's own denominators and never saved a reduction; the plumbing
  (`_normalize_tomo_sumofweights_*`, `_symmetrised_denominators`,
  `_compute_tomo_sumofweights`, the `_tomo_sumofweights_cache*` fields of
  `ComputeContext`) goes with it. The private single-map references keep
  their `sumofweights=` argument and `_compute_xipm_sumofweights`, because
  their GPU kernels do not accumulate denominators.
- **Moment-carrying treecode cells (`cell_moments`, default `"quad"`).**
  Every coarse treecode cell now carries, besides its weight sum and mean,
  the dipole and quadrupole of the weighted shear about its centroid, with
  the shear parallel-transported into the cell frame, and the pair kernels
  of the coarse bins correct the rotation phase of every child pair to
  second order in the children's offsets (`pixpoint/moments.py` has the
  expansion). The plain treecode suppressed ξ− by `⟨cos 4δφ⟩` (~3 % at
  k = 4, 10 % at k = 2) and leaked the parity-odd pair product as noise; with
  `"quad"` the mean ξ− error of the test field drops 6× at p/θ = 0.23 and
  20–50× at production resolutions (`benchmarks/moments/RESULTS.md`), γ_t
  gets the same window with the lens cell's scalar moments, ξ+ uses the
  transported mean (1e-5 shifts), ξ_g is untouched. `"dipole"` is the
  first order alone (removes the information loss, flips the sign of the
  mean error; cheaper), `None` the cells of 7.x. **Treecode measurements
  change with this release** unless `cell_moments=None` is passed; full
  resolution is bitwise unchanged (nothing is allocated or launched).
  Implementation: the coarse pairs carry the full position angles at both
  ends and 1/separation (`pair_phi`, `pair_inv_d`; packed: the uint16
  angle codes of the coarse blocks encode φ instead of 2φ, plus a uint16
  separation code per coarse pair, 10 B/pair there), the moments are
  built per level straight from the pixel rows (`cuda/moment_rows.cu`,
  one kernel per level; a Numba twin), and the coarse bins run a second
  pass through moment-corrected tiles (`tile_xipm_mom`, `tile_ds_mom`,
  `tile_multi_mom` in `pair_tiles.cuh`, `MOM` ∈ {1, 2}) after the plain
  tiles. `cell_moments` is part of `level_table` and of `ZetaWriter`'s
  provenance; pair files with moments carry format version 5 (`Global2PCF`
  version 3), and a file written without them refuses a moment estimator.
  Measured (A100, `benchmarks/moments/RESULTS.md`): the T10 ζ-level price
  of k = 2.9 falls from 0.27 to 0.20 σ_patch and of k = 1.5 from 0.81 to
  0.39 (ζ_a,−; ζ_a,+ is a binning window and unchanged); the cost is nil at
  one source bin; at four the quad tile first spilled registers (gg 1.6 →
  5.4 ms at nside 1024, k = 4). The moment tiles now load the two ends'
  contractions inside the (bin, bin) double loop instead of caching them per
  end (`tri_index`; same operations, same accumulation order, bitwise the
  same sums): the ξ± tile needs 168 registers and no local memory at nz = 4,
  and quad `gg` costs 3.7 ms unpacked / 3.2 ms packed (mono 2.6 / 2.0,
  dipole 2.4; `benchmarks/moments/RESULTS.md`, B5).
- **Moment-carrying aperture cells** (`aperture_nside` with `cell_moments`).
  The aperture is the γ_t pair statistic between the patch centre and the
  disc cell, so the same cells fix the tangential phase and, with the
  filter's derivatives (`correlation_helpers.filter_derivatives`: analytic
  for the shipped filters, finite differences otherwise), the filter value
  at the children instead of at the cell centre. `M_a`, `M_g` with a filter
  U and the aperture sections of `three_by_two_pt` run the moment kernels
  (`gpu_aperture_*_tomo_mom`, `gpu_3x2pt_tomo_aperture_mom`); the patch-mean
  `M_g` has a constant filter and needs nothing. On the test field at
  p/θ_Q = 0.18 the per-cell residual goes 4–9 % → 0.5 % → 0.03 % for mono →
  dipole → quad and the patch sums from ±4 % to ±5e-4.
- **One-point statistics: `OnePoint`** (`pixpoint/onepoint.py`).
  A fourth estimator, pair-free: the distribution of an aperture field over
  the footprint. `OnePoint(nside, mask, scales, ...)` puts a centre on every
  `centre_nside` pixel (default: the level whose pixel is closest to θ/2)
  whose disc coverage -- the unmasked fraction of its map pixels, from the
  binary mask, independent of the weights and of `aperture_nside` -- is at
  least `min_coverage` (0.8), and measures per scale and tomographic bin
  `g(shear, w)`: the aperture mass `M_ap` and its cross component `M_x`
  (`cross=False` skips it), and `k(maps, w)`: κ or δ through a circular top
  hat of radius θ (default), the HEALPix-pixel top hat of the centre pixel
  (`k_aperture_filter="healpix"`, = the masked `ud_grade`) or a filter U on
  the 5 θ discs. The values are the `M_a` / `M_g` of an `Integrated3PCF`
  whose patches are the centres -- the same kernels, bitwise, with
  `aperture_nside` and the moment-carrying aperture cells included -- and
  `M_x` is the tangential kernel on the swapped components `(γ_2, −γ_1)`,
  exact by construction (one more pass over the discs, no new kernel). The
  reduction (on the backend's array module) returns an `OnePointResult` of
  *sums* over the apertures, unit weight each (the DES Y3 moments convention;
  the aperture value is already normalised by its Σ w): a histogram on fixed,
  user-given edges (half-open bins, under/overflow reported; `edges` on the
  constructor or per call, per scale and bin), the raw moments Σ x^k for
  k = 1..5 and the tomographic cross moments Σ x_i x_j, Σ x_i² x_j,
  Σ x_i x_j x_k, with `moments()`, `central_moments()`, `cross_moments()`,
  `pdf()` formed on access and `+` adding devices or footprints; an aperture
  whose disc holds no weight in one of the bins (Σ w = 0 there, found from
  the weights alone in one extra pass over the discs -- the kernels return
  NaN or 0 for it depending on the backend) is left out of every bin and
  `count` says how many entered; `values=True` keeps the raw `(nz,
  n_apertures)` arrays. `device=[...]` splits the centres of every scale by
  disc size. Mass mapping is not part of it: κ comes from upstream. Gates
  (`tests/test_onepoint.py`): values ≡ `m_a` / `m_g` bitwise (full and coarse
  apertures), `M_x` ≡ an independent projection ≤ 1e-12, reduction ≡ numpy
  ≤ 1e-12, pixel top hat ≡ masked `ud_grade`, coverage, two devices ≡ one,
  emulated GPU ≡ CPU, and the real-GPU gate `benchmarks/onepoint/gpu_gate.py`.
  Timing (A100, nside 1024, `benchmarks/onepoint/RESULTS.md`): `g` 12–13 ms
  per scale without `M_x`, 20–22 ms with it, `k` 7–10 ms, of which ~6 ms is the
  reduction floor and ~2 ms the Σw pass; `aperture_nside` with quad cells at nz = 4 saves memory
  (4×/16×) but no time (the cell moments are 192 B per disc entry). The
  prices of the `aperture_nside` and pixel-top-hat windows on a PDF are not
  measured in the library and are not the 0.07 σ measured for ζ (the tails
  respond to the effective smoothing scale): measure them on the simulations
  before use.
- **`ResultWriter`, `OnePointWriter`** (`pixpoint/result_writer.py`). The
  streaming HDF5 writer is now a base every estimator shares: one row per
  map under one group, provenance in the file attributes, `constants/`
  written once, `flush_every` / `n_flushed` / `resume` / SWMR as before.
  `ZetaWriter` is a subclass (same file layout, same tests), `OnePointWriter`
  streams `OnePointResult`s (sums, histogram, optional values; scales, edges,
  names and cross index written once), and a `TwoPointResult` /
  `ThreePointResult` streams through the plain base via `result_arrays()`.
  `ResultWriter.collect_provenance(estimator)` is the provenance of any
  estimator (an `OnePoint` contributes its `provenance` property).
- **Surface that was not the estimator's, removed.** `Integrated3PCF.zeta_*`
  (8 methods) and `Integrated3PCF.calculate_all_zetas` were pass-throughs to
  the `correlation_helpers` functions, duplicated by `IntegratedResult.zetas()`;
  `get_pairs_patch`, `get_pairs_patch_M_a`, `__get_pairs_helper__`,
  `__get_pairs_M_a_helper__` and `aperture_filter_key` were forwarding shims
  to `PairGeometry`'s static methods (which `pair_geometry.py` now calls
  directly); the setters of `inds_dev`, `exp2phi_dev`, `bins_dev`,
  `tot_bins_dev`, `tot_bins_reduceat_dev` and `ntotpairs` existed for tests
  (`prepare()` and the tests write the `ComputeContext`); the getters stay.
  None of these had a caller in the package.

**Unchanged.** The default construction measures the exact pixel-pair
estimator: `resolution_factor=None`, `aperture_nside=None` and
`pack_pairs=False` stay the defaults, and that configuration is bitwise
4.20.0 (except `M_a`, corrected in 7.6.0, and `M_g`, the patch mean since
7.6.2); `cell_moments=None` reproduces the 7.x treecode bitwise for every
`resolution_factor`; `Global3PCF` is untouched by the new features (full
resolution only). An edge-splitting pair search (`edge_slop`) that removed
the treecode's binning window was implemented, measured and removed again
before the release: at k = 4 it carried 1.5–2.6× (patches) to 4.4–10.8×
(footprint) the pairs of the static list and ran about twice as slow per
pair -- `three_by_two_pt` 9.8 → 56 ms per map on 69 patches at nside 1024,
`Global2PCF` 0.12 → 2.7 s per map -- only ~1.5× cheaper than full
resolution; the code and its measurements are in the history (`a2fe1a1`,
`65f0ece`; removed in `16d3d69`). The binning window of the static list
(pairs exchanged across bin edges, ±2 % at k = 4, alternating at the level
seams) remains a deterministic property of the treecode estimator, identical
for data and simulations.

**Verified.** CPU suite (`pytest -m "not gpu"`, slow gates included) green;
`pytest -m gpu` on an A100 80 GB (CuPy 14.2, CUDA 13.0): 11 passed, the two
tests that need two GPUs skipped; `benchmarks/static_treecode/bitwise_check.py`
(tiled vs per-row kernels, 48 DES Y3 patches at nside 512) bitwise on every
output; `benchmarks/onepoint/gpu_gate.py` 80/80; `make lint`, `make docs`
(warnings as errors) and `make build` (the wheel carries `cuda/*.cu`,
`cuda/*.cuh` and `py.typed`) clean.

## 7.7.0 (2026-10-26)

**CUDA kernels compile as C++20.** Every NVRTC compilation (`RawModule`,
`RawKernel`, `ElementwiseKernel`) now uses `--use_fast_math --std=c++20`
instead of `--std=c++14`. CuPy 14 on CUDA 13 ships CCCL 3, whose Thrust
headers stop at anything below C++17 ("Thrust requires at least C++17"), so
with it every GPU kernel failed to compile. **CUDA ≥ 12 is now required**
(CUDA 11's NVRTC has no C++20). Results are unchanged: `pytest -m gpu` passes
on an A100 80 GB with CuPy 14.2 / CUDA 13.0 (9 passed; the two tests that need
two GPUs skipped), including the bitwise and ≤ 1e-12 GPU-vs-CPU gates, and the
CPU suite passes (518 passed).

GPU benchmark tooling follows seitz1 onto the el9 cluster (seitz1/seitz2 are
SLURM nodes `usm-cl-seitz1/2` since 2026-10-21): `deploy_seitz1.sh` is now
`benchmarks/static_treecode/deploy_el9.sh`, and `remote_run.sh` runs the
command through `srun` on an A100 node with `~/.venvs/cosmo` (allocation via
`SRUN_OPTS`). The deploy no longer `--delete`s probe JSONs that scripts wrote
next to themselves in the deployed tree.

## 7.6.2 (2026-10-26)

**`M_g` defaults to the patch mean of Halder et al. 2023.** In "Beyond
3×2-point cosmology" (arXiv:2305.17132, eq. 3.11 and Sec. 5) M_g is the mean
of the density contrast over the top-hat window W *in which the patch 2PCFs
are measured* (radius θ_T = `patch_size`, normalised by the area of W). 7.6.1
approximated this with a top-hat filter of radius θ_Q on the aperture discs of
`M_a`, normalised like every filter aperture (`A · Σ w f U / Σ w` over the
5 θ_Q disc), which differs from the paper whenever θ_Q ≠ `patch_size`, by
the pixelisation of the cap area (N_in Ω_pix / A_cap), and with a mask
(masked pixels in the cap lowered M_g). The default is now exact:
`M_g = Σ_W w f / Σ_W w` over the unmasked pixels within `patch_size` of the
centre, centre pixel included -- the pixels the 2PCF search uses. With
`aperture_nside` it is the patch mean of the degraded map, so
`TestCoarseApertureLevel` (aperture statistics ≡ those of the degraded maps)
still holds. **`M_g` changes again**, from 7.6.1 and from 7.6.0. A filter
still selects the filter aperture: `aperture_filter=Q_crittenden` is 7.6.0
(bitwise), `aperture_filter=U_tophat` is 7.6.1, `U_crittenden` the κ
aperture mass.

The scalar aperture now has its own geometry (`KApertureGeometry`: rows,
values, offsets, area), built from the patch discs (cached per footprint and
centres) or, for a filter, the aperture discs of `M_a` plus the evaluated U.
The fused 3x2pt aperture kernels (`tomo_fused_3x2pt.cu`, both variants, and
the CPU kernel) therefore take `k_inds`, `k_val`, `k_offsets`, `k_area` for
section 1 in place of 7.6.1's `k_val` alone; the emulation twin follows. The
single-map CPU kernel `_cpu_aperture_density_kernel` returns 0 instead of NaN
for an empty aperture, like every other `M_g` path.

## 7.6.1 (2026-10-26)

**`M_g` has its own filter, by default a top hat of radius θ_Q.** The scalar
aperture used the shear filter `Q_crittenden` (θ²-weighted, zero at the
centre, peaking at √2 θ_Q), so `M_g` was a ring-weighted mean of δ rather than
a count in an aperture. It now takes a scalar filter U: by default the new
`U_tophat`, U = 1/(2π(1 − cos θ_Q)) inside θ_Q, normalised over the cap, so that
with uniform weights `M_g` is the mean of the field in the cap. **`M_g` changes
with this release** (and with it ζ_gg, ζ_g±, ζ_gt); `M_a` and all 2PCFs are
untouched. Pass `aperture_filter=Q_crittenden` to `m_g`/`kk` (or
`k_aperture_filter=Q_crittenden` to `kg`/`three_by_two_pt`) to reproduce
7.6.0 bitwise (checked at float32 and float64 rotation precision).

**Convergence aperture mass.** `U_crittenden` and `U_schneider` (exported
before only for theory work and patch selection) are now measurement filters: `kk(kappa_maps, w,
aperture_filter=U_crittenden)` gives M_ap = ∫ U κ dΩ. On a healpy-generated
κ field and its E-mode shear it equals `m_a` with `Q_crittenden` to slope
1.0015 and 0.6 % of the rms at θ_Q = 13 pixels (1.5 % at 6.6 pixels: the
residual is pixelisation); `tests/test_scalar_aperture.py` gates it.

**API.** `aperture_filter` stays the filter of the aperture a method
measures: Q for `m_a`/`gg`, U for `m_g`/`kk`. `kg` and `three_by_two_pt`
measure both, so there `aperture_filter` is now the shear filter of `M_a` only
and the new `k_aperture_filter` is the scalar filter of `M_g`; a filter passed
as `aperture_filter` no longer reaches `M_g`. `preprocess()` and
`find_aperture_pairs()` take `k_aperture_filter` too. The aperture discs stay
shared: U is evaluated from the stored geometry (pixel and centre-pixel
distances, as for Q) and cached per geometry and filter, so changing it needs
no new disc search, and pair files need no new dataset (old files load
unchanged). The fused 3x2pt aperture kernels (`tomo_fused_3x2pt.cu`, both
variants, and the CPU kernel) take a second filter array `k_val` for section
1; the emulation twin follows.

## 7.6.0 (2026-10-22)

**Fix: the aperture mass `M_a` projects the shear along the great circle at
the pixel.** `PairGeometry.get_pairs_patch_M_a` took the position angle from
the bearing formula, but its x component carried cos(dec) of the *pixel*
where the bearing at the pixel needs that of the *patch centre*. The two
components therefore belonged to different bearings: |e^{2iφ}| was not 1
off the centre (0.98–1.02 at 4.6°), and the direction was off too. **`M_a`
changes with this release.** For nside 512 and θ_Q = 90′ on a lensing-like
Gaussian field the old values differ from the corrected ones by 2.6 % (Dec
−30°), 3.6 % (−45°) and 6.5 % (−60°) of the rms of `M_a`, and correlate
with them at 0.998–0.9997. `M_g` (no angle), the patch and global 2PCFs and
`Global3PCF` (exact pair rotations, gated against TreeCorr) are unchanged.
Measurements made before 7.6.0 used one deterministic estimator for data and
simulations, so they are internally consistent but must not be mixed with
7.6.0 ones, and they differ from analytic `M_a` predictions at the level
above.

The end-to-end numpy reference copied the package's formula, so it could not
catch this. It now projects with vector geometry (the tangent basis at the
pixel), and a new test, `test_end_to_end_maperture_shear_matches_treecorr`,
measures `M_a` with TreeCorr (a brute-force `NGCorrelation` with the centre
pixel as the only lens and the filter in the source weights). Both tests fail
on the old formula and pass to 1e-6 (TreeCorr) / 1e-8 (numpy).

## 7.5.1 (2026-10-22)

**Fix: the tile reach of the global pair searches covers float32
over-acceptance.** With `pair_search_precision="float32"`, `Global2PCF` and
`Global3PCF` bin pairs on a float32 cosine, which accepts separations up to
~1′ beyond `theta_max` (3.2e-4 rad measured at `theta_max` = 1′; the
cosine resolution near θ = 0 is coarse). `TileSet.reach` widened its
candidate disc by only 1e-9 rad, so such a pair could be dropped whenever its
tile lay outside the disc, and the result then depended on the tiling.
The margin is now `global_geometry.search_slack(radius, precision)`, which
bounds that excess (cosine error of 4 eps plus 8 eps of position error per
point; the measured excess stays below 0.5 of it from 1′ to 20°). At float64
the bound is below 1e-9 for any radius above 1e-6 rad, so the default search
is unchanged, bit for bit. The 2PCF tiling gate
(`test_full_resolution_any_tiling`) now runs at float32 as well, and
`TestReachMargin` checks the bound directly. With the old margin the test
footprint loses no pair at any tiling (the HEALPix disc query is
conservative), but nothing guaranteed it.

## 7.5.0 (2026-10-21)

**`mypy --strict` passes, and the package ships a `py.typed` marker**, so type
checkers use CosmoFuse's annotations in downstream code. No numerical change:
every public GPU path is bitwise identical to 7.3.0/7.4.0.

- `pyproject.toml` sets `strict = true` (it listed most strict flags but not
  all, and `mypy src` reported 349 errors; 374 under `--strict`). healpy,
  h5py, cupy and tqdm ship no type information and are typed as `Any`.
- Annotations that were wrong, now fixed: functions that return a cupy array
  with `return_device=True` were annotated `np.ndarray` (`m_a`, `m_g`, the
  `zeta_*` methods and functions, the private pair paths) and are now `Any`;
  the aperture filters `Q_crittenden`, `U_crittenden` and `Q_schneider`
  take arrays as well as floats; `_compute_pairs_impl` returns 7 arrays, not 8.
- `ComputeContext` declares its runtime attributes; `pair_inds`,
  `pair_exp2phi` and `bins` are `Optional` (they are `None` after
  `prepare(release_host_pairs=True)`), checked where they are used.
- The launch wrappers' run-time switches (`kernel.tiled`, and `mode` /
  `max_accumulators` of the single-pass 3x2pt tile) are attributes of small
  wrapper classes (`backend.combinations.TiledWrapper`, `SinglePassWrapper`)
  instead of attributes set on functions; usage is unchanged.
- `numba.prange` is typed through `CosmoFuse._numba` (an alias of `range`
  for the type checker, the real `prange` at run time).
- CI gains a `lint` job (`make lint`: black, isort, flake8, mypy) with the
  linters, numpy, numba, scipy and `scipy-stubs` pinned (checked in a clean
  Python 3.12 venv), so the count cannot creep back up. `scipy-stubs` joins
  the `dev` extras.

## 7.4.0 (2026-10-21)

**Typed CUDA launches; `backend.py` split into a package.** No numerical
change: every public GPU path is bitwise identical to 7.3.0 (90 of 90 arrays: patch
estimators at full resolution, packed, k = 2.9, per-row fallback, float64;
`Global2PCF`; `Global3PCF`), and wall times are within run-to-run noise
(A100: two 7.3.0 runs differ by up to 9 %, 7.4.0 lands within -6 % / +7 %).

- A CuPy `RawKernel` launch is untyped -- its arguments are passed as raw
  bytes in the order given -- so a scalar of the wrong width or an array of
  the wrong dtype was not an error but a kernel reading garbage. Every launch
  now goes through `backend.raw.TypedKernel`, which checks it against the
  signature **parsed from the `.cu` source**: argument count, the dtype of
  every pointer argument (template types resolved from the instantiation),
  C-contiguity (except the parameters a kernel addresses through explicit
  strides), and the range of every scalar, which it casts to the exact C
  type. The 44 hand-written `np.int32(...)` / `np.int64(...)` casts in the
  wrappers are gone. Because the numpy emulation of the tests launches
  through the same layer, a wrapper that disagrees with its kernel now fails
  in CI on a CPU-only machine.
- Unsupported dtypes raise `TypeError` instead of silently selecting the
  `double` / `long long` instantiation (`backend.raw.c_real`, `c_index`,
  `c_complex`).
- The aperture kernels use the shared compile cache: a *transient* NVRTC
  failure is now retried on the next call instead of pinning the process to
  the elementwise fallback (deterministic failures stay cached), as the other
  kernels already did.
- `CosmoFuse/backend.py` (3,019 lines) is now the package `CosmoFuse.backend`:
  `core` (`Backend`, `get_backend`, `safe_divide`), one module per kernel
  family with the Numba kernel and the GPU wrapper side by side (`aperture`,
  `density`, `shear`, `three_by_two`, `degrade`, `threepoint`), `combinations`
  (layouts of the tiled kernels) and `raw` (compile + launch).
  `CosmoFuse.backend` still exports `Backend`, `get_backend` and
  `safe_divide`; private names moved to the submodules, and
  `CosmoFuse.threepoint_kernels` is now `CosmoFuse.backend.threepoint`.
- New gate `tests/test_kernel_signatures.py`: every `__global__` kernel in
  `cuda/` has a numpy twin in `tests/cuda_emulation.py`, every parameter type
  is known, and the launch checks reject what they should.

## 7.3.0 (2026-10-21)

**Global3PCF: `ggg()` 1.29x faster** (nside 512, DES Y3, A100: 2.01 -> 1.56 s;
`kgg()` 2.67 -> 2.43 s). Results change only by rounding (<= 5.7e-15
relative against 7.2.1, normalisations <= 5.5e-18); every brute-force gate
holds at 1e-12. Measured with `benchmarks/global/step1_probe.py` and
`step2_probe.py` before anything was changed:

- **Only the pair products the components read.** Step 1 computed the
  degenerate-term products for every sigma in {-2, 0, 2} and both types; `ggg`
  reads four of the six (sigma, type) blocks. 276 -> 244 outputs per pair, so
  a 128-thread block needs 2 output slots per thread instead of 3. Bitwise
  equal to before, 1.12x on step 1 (`Global3PCF._pair_products`).
- **Step-1 kernel**: the accumulation loop is ~90 % of step 1 (ablation:
  staging alone 0.07 s of 1.02 s) and FP64-instruction bound, so every
  complex multiply-add is now four FMAs instead of mul + fma + add per
  component; complex values in shared memory are 2-vectors; a thread map
  (a sixth descriptor array) puts the G_m of one m for all fields on
  neighbouring threads. 1.12x more. Measured and *not* faster: register
  tiling (up to 1.9x slower), splitting the staging over two threads, a half
  power table, other block and chunk sizes.
- **Step 2**: components that share their leg-3 factor (gamma0..2) are one
  batched matmul over their operands side by side (1.04x, bitwise), and a
  component whose leg-swapped twin is requested is relabelled instead of
  computed: Gamma'_n(z2, b2; z3, b3) = Gamma_{sigma1 - n}(z3, b3; z2, b2)
  (`Global3PCF._swap_twins`; gamma3 from gamma2, 1.11x). The source twin is
  computed for the two extra multipoles the shift needs.
- Step 1 now takes 0.95 s and step 2 0.70 s per `ggg()` at nside 512 (from
  1.16 s and 0.88 s).
- New gate: `test_leg_swap_twins` (spin-0, shear and conjugated-shear centres,
  mixed and conjugated legs, against the brute-force sums). The CUDA twin
  checks that the thread map is a permutation.

## 7.2.1 (2026-10-21)

**Packed rotation angles are encoded at float64: the nearest code, the same
on every machine.** Only `pack_pairs=True` / `pack_host_pairs=True` results
change; exact pairs are untouched.

- `packing.encode_angles` computed the angle of complex64 rotation factors
  with a float32 `arctan2`, whose last bit depends on numpy's SIMD path,
  i.e. on the CPU. For 0.070 % of the pairs (DES Y3, nside 512: 935,938 of
  1.34 × 10⁹ codes) it then picked the neighbouring code instead of the
  nearest one, and the same geometry packed differently on a laptop and on
  seitz1. The angle is now always computed at float64 (complex64 values are
  cast first), so the error is ≤ half a step (4.8e-5 rad) for every rotation
  precision, as `packing.py` always claimed. Inputs that were already
  complex128 encode exactly as before.
- Effect: those pairs move by one step (9.6e-5 rad); packing as a whole moves
  each estimate by ~1e-5 of its statistical error, and this is a small part
  of that. Cost: 41 instead of 29 ns per angle on one thread, invisible in
  `prepare()` at nside 512 (3.37 vs 3.41 s repeated, seitz1) and hidden
  behind the pair search with `pack_host_pairs`.
- Pair files written with `pack_host_pairs=True` by CosmoFuse ≤ 7.2.0 hold
  the old codes and still load, reproducing the old numbers. To get the new
  codes, pack again from the exact pairs (`find_pairs()`, or an exact file
  with `pack_pairs=True`).
- Gate: `test_codes_are_the_nearest_at_every_precision` (complex64 values just
  off every half-step boundary; the float32 encoder missed 44 % of them).
  Identical inputs now give identical codes on the laptop and on seitz1
  (they did not before).

## 7.2.0 (2026-10-21)

**The precompute, not the measurement: `prepare()` and `load_pairs()` 11–14×
faster, and `pack_host_pairs` for `Global2PCF`.** No number changes: on
seitz1 the whole device state and the `gg` output hash identically to 7.1.0
at nside 512, 1024 and 2048, on every path (exact pairs, find-time packing,
exact and packed pair files).

- **Sort-free row blocks.** Packing found the row block of every (patch,
  level) with `np.unique(..., return_inverse=True)`, an argsort of every
  pair's ids: about half of `prepare()`. It now marks the ids in a table
  spanning their range and numbers the marks in order
  (`packing.block_local_indices`, a Numba `nogil` kernel with a vectorised
  numpy twin for `NUMBA_DISABLE_JIT`), which is bitwise `np.unique`'s output.
  3.9 instead of 49 ns per pair.
- **Patches are packed in parallel.** `Integrated3PCF.prepare()` (and so
  `Global2PCF`) and the find-time packing run one thread per patch/tile, as
  many as Numba uses (`NUMBA_NUM_THREADS`), each writing its own slice of the
  preallocated payload. Packing now runs on the global ids and translates
  only the small row blocks to device rows (id → row is increasing, so the
  payload is the same; this is the invariant `pack_host_pairs` already
  relied on). The angles are encoded in chunks of 2²⁰ pairs so that the
  temporaries stay bounded while many tiles are packed at once.
- **`Global2PCF(..., pack_host_pairs=True)`**: every tile is packed in a
  worker thread right after its pair search (hidden behind the search), and
  its exact arrays are dropped. Host RAM and the pair file hold 8 instead of
  24 bytes per pair; the file is format version 2 (exact files stay version
  1) and loads on one device or several. As for `Integrated3PCF`, the file
  decides what an instance holds, not the flag.
- `Global2PCF.save_pairs` writes the exact pairs tile by tile instead of
  concatenating the whole catalogue first (a 16 GB copy at nside 512).

DES Y3 on seitz1 (A100, Xeon Gold 6138, 160 threads), 20 bins 15–250′,
`pack_pairs=True` (`benchmarks/global/bench_prepare.py`):

| nside | pairs | `prepare` 7.1.0 → 7.2.0 | `load_pairs` (exact file) | packed: `prepare` / `load_pairs` / file |
|---|---|---|---|---|
| 512, full resolution | 6.7 × 10⁸ | 119.8 → 8.7 s | 117.2 → 9.5 s | 1.2 s / 3.3 s / 5.4 GB (exact 16.1 GB) |
| 1024, k = 2.9 | 7.0 × 10⁷ | 9.9 → 1.1 s | 9.5 → 1.2 s | 0.33 s / 0.55 s / 0.61 GB |
| 2048, k = 2.9 | 7.0 × 10⁷ | 9.7 → 1.2 s | 9.8 → 1.4 s | 0.36 s / 0.67 s / 0.72 GB |

Peak host memory at nside 512 is 52.9 GB (46.2 GB in 7.1.0) because several
tiles are packed at once. `find_pairs` (27–31 s) is now the slowest one-off
step, almost entirely in the pair-search kernel.

Tried and dropped: a fused Numba angle encoder. On seitz1 it changes 51,823
of 9.5 × 10⁷ float32 codes by one step against numpy (numpy's SIMD
`arctan2` differs from libm's) and is only 8 % faster, so the numpy encoder
stays. The same comparison showed that numpy's float32 encoding itself
differs between machines for ~0.07 % of the pairs; encoding at float64 would
make it exact and machine-independent, but that changes numbers and is left
for a separate decision.

Gates: `test_pair_packing.py` (the kernel and its twin == `np.unique` on
random blocks, `out=`, `map_patches`), `test_global_2pcf.py` G6 (find-time
packing == packing in `prepare()` bitwise, packed files, several devices).
The full suite passes locally and on seitz1 with the GPU tests (493 passed;
the two-GPU tests skip on its single A100). A mixed `device=[0, "cpu"]`
group on seitz1 reproduces a one-GPU run bitwise per tile (`Global2PCF`) and
to 3e-15 (`Global3PCF`).

## 7.1.0 (2026-10-21)

**Several GPUs for the global estimators.** `Global2PCF(..., device=[0, 1])`
and `Global3PCF(..., device=[0, 1])` used to raise `NotImplementedError`.

- **`Global2PCF`** gives every device an engine of its own with a contiguous
  range of tiles (`tile_ranges`, balanced by pair count) and the whole row
  space, treecode cells included, because a pair can reach into a tile that
  another device owns. Measurements run in one thread per device. The
  per-tile sums are concatenated in tile order, so the result is **bitwise**
  that of one device: full resolution, static treecode and packed pairs,
  `gg`, `kk`, `kg` and `three_by_two_pt`.
- **`Global3PCF`** gives every device a contiguous range of centres
  (`centre_ranges`, balanced by pair count) with its slice of the pair CSR.
  The removal of the degenerate terms is linear, so every device returns the
  finished multipoles of its centres and the results add. They differ from
  one device only by summation order (≤ 1e-13, the same as the centre
  chunking).
- Device memory for the pairs scales as 1 / n_devices; the maps are copied to
  every device. A multi-device call takes host arrays and returns host
  results, as for `Integrated3PCF`. Unlike the patch group, both global
  estimators also *write* pair files from a group, and a file written by a
  group loads on one device and vice versa.
- `multi_device.py` now holds the shared pieces (device-list validation, the
  thread-per-device runner, the host-array guard, `balanced_ranges`), and the
  `Integrated3PCF` group uses them unchanged.
- Gates: `tests/test_global_multi_device.py` covers two and three CPU
  "devices" against one device, pair files, the split, the GPU orchestration
  of every engine via the numpy twins, and a real two-GPU test (`gpu`
  marker; it skips below two GPUs). Not yet benchmarked on real multi-GPU
  hardware.

## 7.0.1 (2026-10-17)

Packaging and hygiene, no change to any number.

- **Python >= 3.12** (was 3.10): `requires-python`, the classifiers, black's
  target, mypy's `python_version` and the CI matrix (3.12, 3.13).
- **`black`, `isort` and `flake8` are clean** over `src` and `tests`
  (`make lint`); flake8 reads `.flake8`, which mirrors black's line length.
  Lambdas assigned to names became `def`s, dead imports went, the test files
  no longer edit `sys.path`, and three tests stopped mocking a function the
  pair finder had not called for several releases.
- `Integrated3PCF._invalidate_aperture_device_buffers` was defined twice; the
  shadowed first definition is gone (the one that ran is unchanged).
- `mypy --strict` still reports ~370 errors, most of them dynamically set
  `ComputeContext` attributes and the backend module typed as `object`; not
  addressed here.

## 7.0.0 (2026-10-17)

**Breaking.** One vocabulary for three estimators, labelled results instead
of positional tuples, and two new estimators that measure the whole footprint
instead of patches.  There are no aliases for the old names.

- **Classes are named after the statistic they deliver**: `Integrated3PCF`
  (was `Correlation`), `Global2PCF`, `Global3PCF`.  The multi-GPU class is
  internal; `Integrated3PCF(..., device=[0, 1])` builds it.
- **Methods are TreeCorr's field codes** -- `g` = shear, `k` = scalar field
  (overdensity δ or convergence): `gg`, `kk`, `kg`, `three_by_two_pt` on the
  2-point estimators, `ggg`, `kkk`, `kgg`, `kkg`, `measure` on `Global3PCF`.
  The density statistics are field estimators (TreeCorr `KK`/`KG` with
  `k = δ`), which the names now say.
- **Results are labelled objects**: `IntegratedResult` (`M_a`, `M_g`, `xi_p`,
  `xi_m`, `xi_g`, `xi_t` + `gg/kk/kg_combinations`, `theta`, `zetas()`),
  `TwoPointResult` (per-tile sums, `xi_p`/`xi_m`/`xi`, `combinations`,
  `jackknife()`, `+`), `ThreePointResult` (multipole sums, `binned()`,
  `to_centroid()`, `+`).

| before | after |
|---|---|
| `Correlation` | `Integrated3PCF` |
| `MultiDeviceCorrelation` | internal (`Integrated3PCF(..., device=[...])`) |
| `get_full_tomo_shear(...)` → `(M_a, xi_p, xi_m)` | `gg(...)` → `IntegratedResult` |
| `vectorized_shear_shear(...)` → `(xi_p, xi_m)` | `gg(..., apertures=False)` |
| `get_full_tomo_density(...)` → `(M_g, xi_g)` | `kk(...)` |
| `vectorized_density_density(...)` → `xi_g` | `kk(..., apertures=False)` |
| `get_full_tomo_ggl(..., return_N_ap, return_M_ap)` | `kg(..., m_g=, m_a=)` |
| `vectorized_density_shear(...)` → `xi_t` | `kg(...)` |
| `get_3x2pt_tomo(...)` → 6-tuple | `three_by_two_pt(...)` → `IntegratedResult` |
| `_compute_tomo_aperture_shear` / `_density` (private) | `m_a` / `m_g` (public) |
| `get_aperture_*`, `compute_*` (single map / map pair) | removed from the public API (private `_*_single` references remain) |
| `calculate_pairs_2PCF` / `calculate_pairs_M_a` | `find_pairs` / `find_aperture_pairs` |
| `_aperture_filter_key` (private) | `aperture_filter_key` (public) |
| `ggl_combinations(..., ggl_bin_combinations=)` | `kg_combinations(..., combinations=)` |
| keyword `gc_auto_correlations_only` / `ggl_bin_combinations` | `auto_only` / `combinations` |
| `ZetaWriter.submit_shear(tuple)` / `submit_3x2pt(tuple)` / `submit(M_a=..., xi_p=...)` | `ZetaWriter.submit(result)` -- an `IntegratedResult` only |

Numbers are bitwise unchanged: the public methods wrap the unchanged
implementations and only label their outputs.  The three pair statistics now
normalise through one method (`_finish_pair_sums`).

Nothing of the pre-7.0 surface survives: `ZetaWriter.submit` takes a result
and nothing else (`TypeError` otherwise), the private
`_zeta_from_cross_fields` alias of `_zeta_from_fields` is gone, and the
README no longer mentions the pre-5.0 loader names.

### New: `Global2PCF`

`gg` (ξ±), `kk` (w(θ)) and `kg` (γ_t) of the whole footprint, every pixel
pair once, ratio of sums over the footprint; equal to TreeCorr `brute=True`
with `metric="Arc"` on the pixel centres up to TreeCorr's rounding (~1e-8).  Pairs are found once per HEALPix tile
(`tile_nside`) and measured with the patch estimator's own kernels (CPU Numba,
GPU tiled/packed CUDA, row space, static treecode with footprint-wide cells,
payload packing).  The result keeps the per-tile sums (`jackknife()`).
Gate: equals an `Integrated3PCF` whose one patch holds the whole footprint to
<= 1e-12, for any tiling, with the treecode and with packing.

### New: `Global3PCF`

Footprint-wide three-point functions by multipole decomposition: shear
Γ₀…Γ₃ (`ggg`), the scalar ζ (`kkk`), `kgg`, `kkg`, and any spin-0/spin-2
triplet with any conjugations (`measure` + `Component`).  Returns a
`ThreePointResult` (numerator and weight multipoles, `binned()` into
opening-angle bins, `to_centroid()`).  New CUDA kernel `cuda/threepoint_multipoles.cu` (+ numpy
twin); step 2 is batched GEMMs on the device.  Gate: every component equals an
explicit triplet loop with independent geometry to <= 1e-12.  Full resolution
and one device only.  Measured cost: `benchmarks/global/RESULTS.md` (nside 512
DES Y3, n_max 20, 12 bins, 4 source bins: 1.9 s per map on an A100).

### Fixed

- The GGL packed-kernel error path raised `NameError` (`nzbins`) instead of
  its intended message.

## 6.4.0 (2026-09-19)

Weak lensing and galaxy clustering may now carry **different tomographies**.
A full 6x2pt i3PCF -- 4 source bins against 5 lens bins -- did not run before
this release: three of the eight ζ estimators raised.

### Mixed-sample ζ estimators

`zeta_g_plus`, `zeta_g_minus` and `zeta_a_g` cross one sample's aperture with
the other sample's 2PCF, but were built on `_zeta_from_fields`, which asserted
that the annulus held the upper triangle of the *centre's* bins and laid the
output out as `combinations_with_replacement(range(nzbins), 3)`.  With
`n_source != n_lens` that assertion is simply false, and
`calculate_all_zetas(M_a=..., M_g=..., xi_p=..., xi_g=...)` died on it:

    ValueError: annulus_field has incompatible number of tomographic pairs;
    expected 15 for 5 bins, got 10

- **The triangle rule is now applied only where it means something.**
  `_zeta_from_fields` takes `symmetric`: `True` keeps the upper triangle and
  the count check, `False` gives one row per `(z_center, annulus_combination)`
  centre-major, `None` infers from the counts.  `_zeta_from_cross_fields`
  becomes an alias of it -- the two only ever differed in this.
- `zeta_a_plus`, `zeta_a_minus` and `zeta_g_g` are built from a single sample,
  so they pass `symmetric=True` and keep the strict check they always had.
  The three mixed estimators default to inference, and gained an explicit
  `symmetric` argument.
- **`_batched_zetas` no longer requires the centrals to agree on `nzbins`.**
  It read one `nzbins` off the first central and bailed out when another
  disagreed, so M_ap over 4 source bins beside M_g over 5 lens bins fell back
  to the per-estimator path -- which then raised.  Offsets and layouts are
  taken per field; the 4+5 case batches and is bitwise equal to eight separate
  calls.
- `calculate_all_zetas` gained `symmetric`, a per-estimator override
  (`{"zeta_a_g": False}`).  `xi_t_symmetric` is retained as the older spelling
  of the same thing for γ_t, and `symmetric` wins where both name an
  estimator.

### The one ambiguous case, unchanged

With `n_source == n_lens` a cross annulus holds exactly `nz(nz+1)/2`
combinations, so inference cannot distinguish it from the triangle.  That case
keeps the historical reading -- every pre-6.4.0 output is bit-for-bit
unchanged -- and `symmetric=False` is how you ask for the other one.  This is
the trap `_zeta_from_cross_fields` has always documented for γ_t; it now
applies to five estimators and is spelled the same way for all of them.

### Row order

- **`Correlation.zeta_cross_triplets(n_central_bins, n_annulus_combinations)`**
  gives the row order of every cross-sample ζ: `(z_center, annulus_row)`,
  centre-major, where `annulus_row` indexes `tomo_combinations` (ξ±, ξ_g) or
  `ggl_combinations` (ξ_t).  ζ_g_t and ζ_a_t had used this layout since 5.0
  with no public accessor for it.
- `zeta_triplets` is unchanged and now says which estimators it describes.

### What this costs

One assertion.  `zeta_g_plus(M_g, xi_p)` with a non-triangular annulus used to
raise and now returns a cross layout, so a genuinely mis-shaped ξ± is no
longer caught by the pair count -- it cannot be, once the count is legal.
`symmetric=True` reinstates the check for callers who want it, and the
same-sample estimators never lost it.

### Tests

`tests/test_correlation_helpers.py` grew the 4-source/5-lens table: all eight
estimators against the literal definition, 415 triplets per angular bin, the
batched path equal to the single calls, the equal-count case pinned to the old
layout, the override, and `zeta_cross_triplets` gated against `_cross_indices`.

## 6.3.0 (2026-09-19)

An audit pass: everything that could be done without losing performance,
growing memory, or moving a number that was already right.
Every public GPU call is **bitwise identical** to 6.2.0 (measured, A/B) except
`compute_density_density`, which was measuring the wrong estimator.

### Performance

- **The zeta reduction is vectorised over the triplet list.**
  `_zeta_from_fields` and `_zeta_from_cross_fields` walked the tomographic
  triplets in Python, about five array operations per triplet on ~1 MB of
  data.  At the production geometry that made the reduction the largest item
  in a map-set -- roughly nine times the measurement it follows -- and all of
  it host-side launch overhead.
  - All eight estimators now go through one `_zeta_covariance()`.  The triplet
    list becomes a pair of index arrays (`_ZetaIndices`), so a reduction is
    one gather, one product and one mean regardless of the triplet count:
    ~800 array operations become ~80.
  - The index arrays are memoised per binning and **uploaded once per
    device**.  A fresh host index array costs ~0.28 ms per estimator to
    upload -- more than the arithmetic it indexes, and 40 % of what remained
    once the loop was gone.  `getDevice()` keys the cache.
  - **And then all eight share one gather.** Each estimator was a single
    gather, but eight of them is still eight times the fixed array-op cost --
    and at these sizes that cost *is* the runtime (~0.03 ms per cupy call on
    ~1 MB).  Concatenating the centres once and the annuli once makes it one
    set of operations for the whole reduction.  The batch is skipped, and the
    per-estimator path taken, when the inputs do not share a dtype
    (concatenation would silently raise an output's precision) or when the
    annuli disagree on the patch/angular axes.
  - A100, 450 patches, float64, all eight estimators from device-resident
    input: **31.5 -> 0.80 ms (39x)** at 4 tomographic and 10 angular bins.
    The reduction was nine times the measurement; it is now a fifth of it.
    Bit-for-bit identical on numpy; <= 0.3 ULP on cupy.

- **One fused kernel for the safe divide** (`backend.safe_divide`).  `den != 0`
  + `where` + `divide` + `astype` + `*=` is five kernels and two full-size
  temporaries per output array, and `get_3x2pt_tomo` produces six.  Written
  out element by element it is one kernel and no temporary: **0.745 -> 0.068 ms**
  for the six at production shapes.  `_normalize_by_weights` shares it, which
  is three more per `get_full_tomo_shear`.
  - Deliberately the *same expression* rather than a tidier one: the `den == 0`
    branch still multiplies the quotient by zero instead of assigning it, so a
    negative numerator still yields `-0.0` and a non-finite one still yields
    `NaN`.  Verified bit-for-bit over 32 dtype/shape combinations.

- **`get_full_tomo_ggl` shares one row expansion** between its passes, as the
  other `get_full_tomo_*` methods already did -- four expansions per call
  became two when an aperture output is requested.  The scope is taken only
  then, because it is the `aperture_tomo.cu` leaf that fixes the layout at
  `"soa"`; a xi_t-only call keeps its direct AoS write.

- Measured end to end on the A100 (12 patches, 11 M pairs, all values bitwise
  unchanged):

  | call | 6.2.0 | 6.3.0 |
  |---|---|---|
  | `get_3x2pt_tomo` | 4.713 ms | 4.607 ms |
  | `get_full_tomo_shear` | 3.041 ms | 3.000 ms |
  | `get_full_tomo_ggl` (+N_ap, +M_ap) | 3.929 ms | 3.892 ms |
  | `get_3x2pt_tomo`, k = 2 | 1.762 ms | **1.104 ms** |
  | `get_full_tomo_shear`, k = 2 | 1.097 ms | **0.778 ms** |
  | `get_full_tomo_ggl`, k = 2 | 1.455 ms | **1.256 ms** |

  The treecode configurations gain most: the kernels are small there, so the
  host side is the wall clock.

- **The frozen-map memo is bounded by bytes**, not by 16 entries.  Sixteen is
  a harmless count and a ruinous size: one frozen `(4, 2, npix)` float32
  shear map-set is 1.6 GB at nside 2048, so the entry bound alone permitted
  ~25 GB of VRAM for a cache whose stated purpose is a handful of fixed
  weight maps.
- **`release_device_memory()`** (new): drops the pair scratch (32 B/pair), the
  frozen-map memo and the weight-sum caches without touching the prepared
  geometry.  A long-lived `Correlation` can now share a GPU.
- **HDF5 chunks are capped by `flush_every`** (`ZetaWriter`).  A ~1 MiB chunk
  against a 50-map flush window means every flush rewrites a partially filled
  chunk.
- The pair search no longer fills a **write-only `bin_indices` array**: 8 B
  per pair written once and never read (only its `.size`, which is
  `inds_a.size`).

### Fixed -- silent wrong answers

- **`compute_density_density` used a mean of ratios where everything else uses
  a ratio of sums.**  `0.5*(N_ab/D_ab + N_ba/D_ba)` instead of
  `(N_ab+N_ba)/(D_ab+D_ba)`; the two agree only when both orientations carry
  the same weight, i.e. never for a cross pair.  Measured discrepancy against
  `vectorized_density_density` and `get_3x2pt_tomo` on a cross pair:
  **3.7 % relative**.  The auto case is unchanged.  **This changes numbers**
  -- it is the one output in this release that moves.  `tests/test_estimator_parity.py`
  is the gate that was missing: single-map vs vectorised vs fused, per
  statistic, on both backends.
- **`get_3x2pt_tomo(return_device=True)` returned cached buffers** that the
  next call overwrote in place, so `[corr.get_3x2pt_tomo(...) for _ in ...]`
  produced N references to the last realisation with no error.  Each call now
  allocates its outputs; the pool recycles them, so a consume-and-discard loop
  holds no more device memory than the cache did (measured: +0.02 MB per live
  result at production shape).
- **Three caches were keyed on a recycled address.**  `id()` and a CUDA pool
  pointer identify an object only while it is alive: CPython reuses addresses
  and cupy's pool hands a freed pointer straight to the next allocation.  None
  of the three held a reference to what it had keyed.
  - a transient `aperture_filter` -- a lambda or `functools.partial` written
    inline, which is the documented way to pass it -- was silently ignored,
    and the measurement made with the *previous* filter's Q values;
  - `for k: w = cp.asarray(w_host[k]); corr.compute_shear_shear(..., w, w)`
    gave the second map the first one's sum of weights;
  - a frozen host weight map rebuilt per realisation inherited the previous
    one's digest.
  All three now go through `utils.live_object_serial`, which pins nothing and
  cannot be forged by a recycled address.  `tests/test_identity_caches.py`
  recycles the addresses deliberately.
  - **Two more of the same class, not in the audit**, found by sweeping for
    `id()`-keyed cache keys: `_combination_layout` (a module-level cache keyed
    on `(id(comb_i), id(comb_j))`, while an explicit `ggl_bin_combinations`
    selection builds fresh arrays every call and drops them -- a stale hit
    would scatter the results into the *previous* selection's rows), and the
    aperture-cell cache keyed on `id(self.map_inds)`, which `load_pairs()`
    reassigns.  Neither could be made to fire here -- the layout key needs
    *both* ids to recycle at once and CPython's LIFO free lists tend to swap
    rather than match them (0 of 4000 alternating calls) -- but both are
    allocator luck rather than a guarantee, and the fix is a dict lookup of
    the same cost.
- **`MultiDeviceCorrelation.__getattr__` forwarded anything it did not know to
  `parts[0]`**, so `compute_shear_shear`, `phi_center`, `n_patches` and the
  rest silently returned *one device's share* of the patches -- 459 of 917,
  with no error.  It now forwards an explicit allow-list of attributes that
  are the same on every part and raises `NotImplementedError` for the rest.
- **Loading a packed pair file no longer flips `pack_host_pairs`.**  The flag
  is the user's request for how future pair finding should behave; setting it
  from a file made a later `preprocess()` silently measure with uint16
  rotations, which is a different estimator.
- **The CPU accumulators are explicitly float64.**  `zero = x[0] * 0.0` types
  as float64 under numba but as float32 under `NUMBA_DISABLE_JIT=1`, which
  pytest-env forces -- so the suite was measuring a float32 accumulation of
  four kernels that ship accumulating in float64.  The shipped numbers do not
  move; the tests now exercise them.

### Fixed -- failures

- **A packed file written with `aperture_nside` can be read back.**  The
  writer chose its dataset names from one rule and the reader from another,
  which disagreed for exactly that combination (`tc_Q_inds` present,
  `tc_pair_inds` absent), so the load raised `KeyError: 'Q_inds'`.  The flag
  is now written as a file attribute; the inference is kept as a fallback for
  older files and fixed.  This is `pack_host_pairs` + `aperture_nside`, i.e.
  the nside 2048 archive.
- **`preflight_pair_memory` projects the resource it is budgeting against.**
  It charged the 24 B/pair *host* layout against free *device* memory, so runs
  that fit were rejected with `MemoryError` -- exactly the large-geometry case
  `pack_pairs` exists for.  It now uses 8 B/pair when the relevant packing is
  on, and the report and the error name which resource.
- **`save_pairs()` after `release_host_pairs=True` raises** instead of warning
  and returning.  The job used to exit 0 with no file, after hours of pair
  finding, and the warning is invisible under `-W ignore`.
- **A failed `prepare()` refuses to measure.**  It published the device
  buffers before setting `ntotpairs`, so an OOM part-way through left an
  object that `_ensure_prepared()` could not tell from a good one and that
  returned finite numbers from a torn state.
- **`device='auto'` falls back to CPU** when cupy imports but no device is
  usable (driver/runtime mismatch, `CUDA_VISIBLE_DEVICES=""`, an unusable
  card).  It only caught `ImportError`.  `device='gpu'` and an explicit id
  stay strict.
- **Every aperture entry point works on a fresh instance.**  `Q_inds` and its
  siblings are initialised in `__init__`, so `ensure_aperture_pairs` builds
  the geometry on demand instead of raising `AttributeError`; and a
  measurement with no pair geometry at all now states the precondition.
- **`MultiDeviceCorrelation.get_full_tomo_ggl(return_N_ap=True)`** no longer
  raises `IndexError`: `_PATCH_AXIS` declares all three outputs, and a
  mismatch between the declared axes and the returned arity is now an error
  that says so.
- **A transient kernel-compilation failure is no longer cached.**  A failed
  NVRTC compile was cached negatively forever, so one transient hiccup (a
  disk-cache read error) silently pinned the process to the slower fallback
  kernel for its whole lifetime.  Deterministic compile errors are still
  cached; transient ones are retried.  *(Found while running this release's
  tests, not in the audit.)*

### API

- **`Correlation.tomo_combinations()`, `.ggl_combinations()`,
  `.zeta_triplets()`** (new): the row order of every tomographic output, which
  had to be guessed.  Gated against the private builders so they cannot drift.
- **`Correlation.compute_sumofweights()`** (new): the public `sumofweights=`
  argument had no supported way to produce a value.
- **`zeta_g_t` / `zeta_a_t` / `calculate_all_zetas` take `symmetric=`**.  The
  γ_t layout was inferred from the combination *count*, so a GGL subset that
  happens to hold `nz(nz+1)/2` entries was silently treated as the symmetric
  shear ordering -- 10 rows of wrong pairings instead of 40.  The inferred
  default is unchanged.
- **The directional `sumofweights` form is decided from the whole shape.**
  `shape[0] == 2` alone made the per-combination form unusable whenever there
  happened to be exactly two tomographic combinations.
- **`pack_pairs=True` past the accumulator limit** now says where the limit
  is and why there is no fallback, instead of a bare decline.
- The device-buffer property setters **invalidate the caches derived from
  them** (`inds_i_dev`/`inds_j_dev`, the aperture device buffers).
- `radius_filter` is now the single source of the `5 * theta_Q` truncation
  radius rather than an unread attribute beside three literals.

### Numerics

- The zeta reduction is **bit-for-bit identical on numpy** to the per-triplet
  loop.  On cupy it moves by <= 1 ULP (a larger output changes the reduction
  blocking) and gains a property the loop lacked: reducing one map-set at a
  time now gives bitwise the same numbers as a stacked batch, so `ZetaWriter`'s
  device route and a batch reduction agree exactly.
- Integer `central`/`annulus` input to the zeta helpers is no longer truncated
  to integer output.

### Tests

- `tests/test_estimator_parity.py` (new): one estimator per statistic across
  the single-map, vectorised and fused paths, on both backends, plus the
  combination-ordering accessors and the precomputed sum of weights.
- `tests/test_identity_caches.py` (new): the three recycled-address caches,
  with the addresses recycled deliberately.
- **83 lines of test are collected again.**
  `test_xipm_gpu_fallback_path_with_fake_cupy` was nested inside the body of
  the test above it, so pytest never saw it -- and it did not pass once it
  ran (it referenced attributes the test class does not have, and its fake
  cupy was missing half the module surface).  Both fixed.
- **The degrade fixture is built once per configuration**, not once per
  subclass: ~54 s off the suite.
- Two tests that asserted only `len(outputs) == 8` -- which no input can
  falsify -- now assert what the clamp branches actually do.
- **Coverage is no longer forced on every invocation** (`make coverage` and CI
  ask for it), and `make lint` / `make format` have recipes instead of being
  `.PHONY` entries that exit 0 having checked nothing.

### Docs

- `docs/estimator_note.md` said `compute_shear_shear` keeps the historical
  average-of-ratios form.  It does not, and since this release neither does
  `compute_density_density`: every entry point is the ratio of sums.  This was
  the most misleading line in the repo -- a scientific claim, not a cosmetic
  one.
- `README.md`: the ξ± formula now shows the rotation into the pair frame
  (without it ξ− is not rotation-invariant, so the formula was wrong even
  though the code is right); format version 1 files are *not* readable, as
  `MIN_FORMAT_VERSION = 2` has always enforced; `U_crittenden`/`U_schneider`
  are named; and `return_device` is documented, including that it defaults to
  `True`, that a multi-device group ignores it, and that the returned arrays
  are the caller's.
- `warmup()` compiles the pair-search kernel at `pair_search_precision`, which
  is what `preprocess()` uses -- it compiled it at `rotation_precision`, so
  the compile it paid for was never the one that ran.  The docstring now says
  the pair search is Numba on both backends.
- CI: `codecov-action@v4` gets a token and no longer fails the run on an
  upload error unrelated to the code.

### Removed

- `block_reduce_sum` (`cuda/common.cuh`), `_resolve_aperture_filter`, a dead
  `npix` local, and `cross_definition_check()` from
  `benchmarks/static_treecode/benchmark_treecorr.py` -- the last recombined
  CosmoFuse's numerators "TreeCorr-style" to compare against the pre-5.0 cross
  estimator, so since 5.0 it compared the estimator against itself.
- `_get_or_create_fused_post_buffers`, the cache behind the aliasing above.

## 6.2.0 (2026-09-18)

### Performance
- **One block per patch in the aperture kernels, not one per (patch, tomo
  bin).** The aperture pass was the largest non-pair item in
  `get_full_tomo_shear` and the only one the treecode does not shrink, because
  each block re-read the disc geometry -- `q_inds` + `q_cos` + `q_sin` +
  `q_val`, 16 B per disc pixel -- once per tomographic bin while using 12 B of
  map data: 28*nz B/pixel where one block per patch needs 16 + 12*nz (112 vs
  64 at nz = 4). 6.1.0 measured that L2 does not catch those re-reads; this
  ships the restructure. `gpu_aperture_shear_tomo_fused`,
  `gpu_aperture_density_tomo_fused` and `gpu_3x2pt_tomo_aperture_fused` loop
  the bins inside one block, with NZ a template parameter so the per-thread
  accumulators stay in registers, and `block_reduce_sum_pair_into` reduces on
  caller-supplied shared buffers so the bin loop pays for one buffer pair
  rather than one per call site.
  - Measured on the A100 at nside 512, k = 2.9, 450 patches, 4 bins, float32
    maps: the aperture kernel **0.451 -> 0.259 ms** in the probe and
    **431 -> 236 us (1.83x)** inside the real `get_full_tomo_shear` (nsys).
    `get_3x2pt_tomo` -- the 3x2pt production path, where both sections run --
    **4.455 -> 3.962 ms** of wall time.
  - `get_full_tomo_shear` itself gains the same 0.2 ms of *GPU* time
    (1.567 -> 1.367 ms per call) but only 0.02 ms of wall time: at this size
    the isolated call is host-bound, ~1.78 ms of wall against ~1.37 ms of
    kernel time. The saving is real; it shows up as device idle rather than
    wall clock unless the call is overlapped or the kernels are larger
    (nside 2048), which is where the 2.08x of the probe applies.
  - **Bitwise identical**, which is required: `resolution_factor=None` must
    stay bit-for-bit identical to 4.20.0 and this kernel is on that path. Only
    the bin loop moves inside the block -- the thread->pixel mapping,
    `BLOCK_SIZE` and the reduction tree are untouched, so every bin sums the
    same partials in the same order. `tests/test_aperture_fused.py` (new) is
    the gate: `np.array_equal`, never a tolerance, through the real wrappers
    against the numpy twins and, marked `gpu`, against the real kernels
    compiled with the library's own `--use_fast_math` options.
  - The per-(patch, bin) kernels stay as the fallback and are launched
    unchanged beyond `_MAX_FUSED_APERTURE_BINS` = 16 tomographic bins (the
    accumulators would spill) or below 2 blocks/SM of patches (the fused grid
    is `ntomo` times smaller and would underfill the device).
  - SoA stays: AoS wins only at nside-2048-sized discs, so `_expansion_scope`
    and `_pair_row_layout` are unchanged.

## 6.1.0 (2026-09-18)

### Measured (no library change)
- **The aperture pass: both of its levers, quantified.** `gpu_aperture_shear_tomo`
  is the largest non-pair item in `get_full_tomo_shear` (0.450 ms of 1.796 ms at
  nside 512) and the only one the treecode does not shrink. Two benchmarks
  settle what can be done about it; results in
  `benchmarks/static_treecode/APERTURE_RESULTS.md`.
  - `benchmarks/static_treecode/aperture_reuse_probe.py` (new) answers whether
    the kernel really pays for re-reading the disc geometry once per tomographic
    bin. `ncu` cannot say -- performance counters need root on the A100 node
    (`ERR_NVGPUCTRPERM`) -- so it compiles probe kernels and measures the end
    state instead. It does pay: one block per patch instead of one per
    (patch, bin) is **1.75x** at nside 512 (0.451 -> 0.258 ms) and **2.08x** at
    nside 2048, exactly the 112 -> 64 B/pixel traffic ratio, and **bitwise
    identical** to the shipped kernel in every configuration. AoS wins only at
    nside-2048-sized discs, so the scope-chosen layout stays as it is. The
    kernel itself is NOT changed here.
  - `t10_zeta_level.py` gained `--aperture-nside`, so the zeta price of a coarse
    aperture can be measured the way T10 measured the price of a coarse pair
    level. With `resolution_factor=None` only M_ap moves: base 512 -> aperture
    128 costs **0.07 sigma_patch** (aperture 256: 0.04), against the 0.27
    sigma_patch at which treecode k = 2.9 was accepted. That run is 4x more
    aggressive in pixel/theta_Q than pinning the aperture to 512 at base nside
    2048, which is therefore safe by a wide margin -- and worth **20x** on that
    pass (9.10 -> 0.455 ms). Unlike `resolution_factor` the effect is flat in
    theta, so the two knobs are not interchangeable.

### Performance
- **The row expansion writes the kernels' layout, and carries the sign
  flip** (idea #3, the remaining two sub-items). Between the degrade and
  the pair kernels sat three more passes over the map-set: a stack that
  glued the two shear components back together, a SoA -> AoS transpose
  (0.077 ms; the packed `perm` gather adds another 0.105 ms), and --
  whenever `flip_g1`/`flip_g2` was set -- a scale-and-stack copy that
  `get_full_tomo_shear` made *twice*, once per leaf (0.257 ms, **15 %** of
  the call; the production script runs `flip_g1=True`). The fused degrade
  now takes four element strides per buffer instead of one, so it writes
  the interleaved `(nz, 2, n_rows)` or AoS `(n_rows, nz, 2)` layout each
  call wants directly, and applies the sign while it copies the pixel rows
  -- the cell rows inherit it, because level 0 reads the already-signed
  rows. `get_3x2pt_tomo` no longer stages its four inputs through separate
  cached buffers at all (`ComputeContext`'s `fused_*_soa` are gone).
  Measured on the A100 (nside 512, 450 patches, 18.3 M pairs, k = 2.9,
  4 tomographic bins, float32 maps + float64 accumulators):

  | | before | after |
  |---|---|---|
  | `_expand_shear_rows` | 0.361 ms | **0.274 ms** |
  | `vectorized_shear_shear` | 1.439 ms | **1.320 ms** |
  | `vectorized_shear_shear`, `flip_g2` | 1.560 ms | **1.338 ms** |
  | `get_full_tomo_shear`, `flip_g2` | 1.973 ms | **1.796 ms** |
  | `get_3x2pt_tomo` | 4.592 ms | **4.439 ms** |
  | cost of a flip, `get_full_tomo_shear` | 0.257 ms | **0.090 ms** |
  | cost of a flip, `vectorized_shear_shear` | 0.121 ms | **0.018 ms** |

  `get_full_tomo_shear` *without* a flip is unchanged (1.716 -> 1.707 ms,
  within the run-to-run scatter): its aperture pass keeps the SoA layout,
  so its 2PCF leaf still transposes. That is deliberate and measured --
  `aperture_tomo.cu` gathers aperture discs, whose row ids are largely
  contiguous, and AoS costs it **0.450 -> 0.600 ms**, far more than the
  0.077 ms transpose it would save. The layout is therefore chosen by the
  enclosing call (`_expansion_scope(layout=...)`) so that all of its
  leaves agree and one degrade still serves the whole call; the aperture
  kernels take a second element stride so either layout *can* be passed.
  A public AoS *input* layout was rejected: it only helps at full
  resolution, and it would add a second accepted layout to
  `_coerce_map_input_array`, `MapLoader`, `ZetaWriter` and every
  row-space gate. Both changes are pure data movement, and the tests
  require **bitwise** equality with the code they replace: a sign is +-1
  so scaling is exact, the degrade is linear in the values, and a
  transpose moves floats without touching them
  (`tests/test_row_layouts.py`).
- **Fused static-treecode row degrade** (idea #3). Building the virtual
  rows was a chain of sparse matrix products over an
  `(n_active, K * n_lead)` temporary plus two transposes. Two new CUDA
  kernels (`cuda/degrade_rows.cu`) walk each level's CSR children directly
  into an `(n_lead, n_appended)` accumulation-dtype scratch and then
  normalise and scatter into the row buffers: no pair-sized temporary, no
  transpose, no atomics. The number of lanes cooperating on one cell is
  sized from the mean number of children - a treecode level halves nside,
  so a cell has exactly 4 children and a full warp per cell idled 87 % of
  its lanes (2.1x instead of 3.9x). On an A100 (nside 512, 450 patches,
  18.3 M pairs, `resolution_factor=2.9`, 4 tomographic bins, float32 maps
  + float64 accumulators): `_expand_rows` **1.071 -> 0.273 ms (3.9x)**,
  `get_full_tomo_shear` 2.533 -> 1.721 ms (-32 %), `get_3x2pt_tomo`
  6.069 -> 4.584 ms (-24 %). It is the same recursion as the sparse chain
  and differs only in the order of summation inside a cell: the weight
  rows come out bitwise identical at float32 and the value rows agree to
  one ULP (5.96e-8 at float32, **2.0e-16 at float64**). The sparse chain
  stays as the CPU path and the fallback, and `resolution_factor=None`
  reaches neither. Validated against TreeCorr run on the degraded cells
  themselves (`tests/test_degrade_treecorr.py`).

### Added
- **`ZetaWriter`**: streams each map-set's i3PCFs to HDF5 from a background
  thread instead of holding every per-patch array in RAM. zeta averages over
  patches, not over maps, so map-set *k* can be reduced as soon as it is
  measured. At the DES Y3 production geometry that is 9 kB per map-set
  instead of 1.06 MB (90 MB instead of 10.6 GB for 10,000 realisations);
  `reduce="none"` keeps the per-patch arrays, from which zeta, a jackknife
  or a different binning can still be derived. On a GPU the reduction runs
  on the device before the copy, so only the data vector crosses PCIe; with
  a `MultiDeviceCorrelation` (host arrays) it runs on the CPU in the writer
  thread. The file carries `n_flushed` plus `level_table` / `row_pix_hash`
  provenance, and `resume=True` continues after a crash. `swmr=True` is
  available but off by default — it trades a worse crash story (stale write
  lock, needs `h5clear -s`) for a live view of the file.
- The zeta reduction in `correlation_helpers` now dispatches on the array
  module, so it runs on cupy arrays without a host round-trip.

## 6.0.0 (2026-09-18)

Compatibility cleanup: everything that existed only to keep pre-5.0 code,
pickles and files working is gone. No measurement path was rewritten —
except the one estimator inconsistency listed first.

### Removed / breaking

- **`compute_shear_shear` now uses the same cross-bin estimator as
  everything else.** For a cross pair it took the mean of the two
  orientation *ratios*, `(N_ab/W_ab + N_ba/W_ba) / 2`, while every
  tomographic method moved to the ratio of the summed orientations,
  `(N_ab + N_ba) / (W_ab + W_ba)`, in 5.0. It now does the same, so the
  package measures one ξ± estimator. Auto combinations, and cross
  combinations with an explicit `sumofweights`, are unchanged; with
  different per-bin weights the estimate moves (~3 % of max|ξ+| per patch
  on DES Y3, 0.02 σ). Gated by
  `tests/test_correlations_core.py::TestCrossOrientationEstimator`.
- **ξ± no longer follows the rotation precision.** The reduced numerators
  were cast back to float32 whenever `rotation_precision="float32"`; the
  returned estimates now carry the accumulation dtype, like every other
  statistic. Values are unchanged where the cast was lossless.
- Deprecated names removed: `PinnedMapPipeline` (use `MapLoader`),
  `RowSpaceMapLoader` (`MapFileLoader`), `Correlation.precompute()`
  (`preprocess()`), `Q_T` (`Q_crittenden`).
- `select_patch_centers` / `Correlation.from_mask`: the `filter_weighted`
  argument is gone (use `filter_weighting`), as are the values `"raw"`
  (use `"signed"`) and `"pixels"`. A constant `aperture_filter` reproduces
  the plain pixel fraction exactly if you want it.
- `pair_search_precision` accepts only `"float32"` and `"float64"`;
  `"rotation"` and `"auto"` are gone. `"float64"` remains the default.
- Pair files: **format version 1** (one HDF5 group per patch) is no longer
  read; `load_pairs` raises and says to convert with 5.x. Versions 2-4 are
  unaffected.
- `Correlation.__setstate__` no longer migrates pickles written by older
  versions; it only rebuilds what `__getstate__` drops. Re-pickle with 5.x
  first if you hold old pickles. `ComputeContext.ensure_runtime_state()`
  was removed with it.
- The aperture-filter cache key for the default filter is `"Q_crittenden"`
  instead of `"Q_T"` (internal, visible in pickled state).

### Kept deliberately

Full-sky map inputs (they are a convenience, not a compatibility shim),
the per-(bin, row) GPU kernels and `kernel.tiled = False` (they are the
fallback beyond the tile's accumulator budget), the ElementwiseKernel and
CPU fallbacks (they cover missing hardware, not old versions), and the
bit-for-bit guarantee of `resolution_factor=None`.

## 5.1.0

### Added
- **Multi-GPU by patch range.** `Correlation(..., device=[0, 1, ...])` returns a
  `MultiDeviceCorrelation`: one `Correlation` per device over a contiguous
  range of patches, measurement calls run one thread per device and the
  per-patch outputs are concatenated in patch order. Results are bitwise
  identical to a single-device run, and device memory per GPU scales as
  `n_patches / n_devices`. A single device stays the default and is
  unaffected. `load_pairs()` gives each device its own slice of one pair
  file; `save_pairs()` is not supported on a group (write it from a
  single-device instance).

- **`pack_host_pairs=`** (opt-in, default `False`): applies the payload
  packing of `pack_pairs` already at pair-finding time, so the host arrays
  and the pair file hold 8 instead of 24 bytes per pair as well
  (`pair_inds` / `pair_exp2phi` become `None`; the payload is in
  `packed_pairs`). The row blocks store global ids, so a packed file is
  still mask-independent and still slices by patch. Independent of
  `pack_pairs`, and bitwise identical on the device to packing inside
  `prepare()`. The price: the geometry is quantised everywhere, so the file
  is no longer exact and cannot be turned back into one. Such files are
  written as **format version 4** and carry a `packed_pairs` attribute;
  earlier CosmoFuse versions reject them instead of misreading them.

### Changed
- `PinnedMapPipeline` is now **`MapLoader`** and `RowSpaceMapLoader` is now
  **`MapFileLoader`**. The old names still work and warn.

### Performance
- **Pair search: no more sorting.** The search kernel counted accepted pairs
  per row and the result was then put in angular-bin order with an `argsort`
  plus seven fancy-indexed gathers — at nside 2048 that was 97 % of the
  per-patch preprocessing time and ~600 MB of temporaries per patch. The
  kernel now counts per (row, bin) and writes the pairs already grouped by
  bin, in exactly the same order as the stable sort produced. Preprocessing
  is **3.3× faster at nside 512** (16.4 → 5.0 ms/patch) and **6.6× faster at
  nside 2048** (9.1 → 1.4 s/patch, i.e. ~2.3 h → ~21 min for 917 patches).
  Pair output is unchanged bitwise.
- **Batched normalisation of the tomographic wrappers.** `vectorized_shear_shear`,
  `vectorized_density_density`, `vectorized_density_shear` and the device path
  of `get_3x2pt_tomo` normalised one tomographic combination at a time, which
  issued roughly a dozen tiny elementwise kernels per combination; the GPU was
  idle waiting for launches. The whole stack is now normalised in one set of
  operations. Results are bitwise unchanged (verified on an A100 over 56
  DES-Y3-sized map-sets). On an A100 at nside 512, 917 patches, 4 source bins,
  `resolution_factor=2.9`: `vectorized_shear_shear` 4.40 → 3.03 ms and
  `get_full_tomo_shear` 5.84 → 4.40 ms per map-set with device-resident input.

### Testing
- The handful of exactness gates that dominate the suite wall time are marked
  `slow`; `pytest -m "not gpu and not slow"` runs 308 of 317 tests in ~1 min
  instead of ~5.5 min. CI still runs them (it only deselects `gpu`).

## 5.0.0 (2026-09-18)

Major release: static treecode, compact row space, combination-tiled and
packed GPU kernels for every pair statistic, ring-buffer map loader.

**Breaking / result-changing (hence 5.0):**
- cross-bin xi+- is now the ratio of the summed orientations (was the mean of
  the two orientation ratios) — see *Changed*;
- the pair search runs at float64 by default (`pair_search_precision`);
- `select_patch_centers` / `Correlation.from_mask` select patches by
  |filter|-weighted masked fraction by default;
- map arrays of the wrong length raise; pair files with virtual rows use
  format version 3 (unreadable by <= 4.20 by design);
- internal kernel contracts changed (one output row per combination; the
  GPU `kernel_3x2pt_tomo_fused` wrapper became `kernel_3x2pt_tomo_aperture` +
  `kernel_3x2pt_tomo_pairs`).

Unchanged: with explicit patch centres and `pair_search_precision="rotation"`
the auto-combination results of every public method are bit-for-bit those of
4.20.0 (verified on CPU, and on an A100 against 4.20.0 on the DES Y3
production geometry with real maps); existing full-resolution pair files
load as before.

### Added
- **Static treecode** (`Correlation(..., resolution_factor=True)` for the
  default `k = 4`, or `resolution_factor=k`; opt-in, default `None` = full
  resolution). Every
  angular bin is measured on the coarsest HEALPix level whose pixel size is
  `<= theta_lo / k`; coarse cells are built per patch (exact top-hat patch
  window), carry weighted means / weight sums, and sit at the binary-mask
  centroid of their members. Pair geometry shrinks by orders of magnitude
  (nside 2048, 5'–175', 917 DES patches, k = 2.9: 592 M pairs / 17.7 GB instead
  of ~72 G pairs). **It is a different, windowed estimator** — see
  `benchmarks/static_treecode/STAGE1_RESULTS.md` for the measured suppression
  per `k`. No CUDA kernel was changed for it:
  cells are appended as virtual rows behind the pixel rows.
- `aperture_nside=`: aperture statistics on the (weighted-mean) degraded map.
- `Correlation.level_table`: per-bin resolution provenance; written to pair
  files and pickles. `load_pairs` adopts the file's estimator and raises on an
  explicitly conflicting request.
- Preflight memory check before pair finding (`memory_budget_gb=`): raises a
  `MemoryError` naming a `resolution_factor` that fits.
- **Compact row space**: device map buffers and device indices cover only the
  unmasked pixels. Measurement methods accept full-sky *or* row-space maps
  (`Correlation.row_pix`, `n_active`, `to_row_space()`, `row_pix_hash`).
  Masked pixels are never read (they may be NaN). Read-only weight maps are
  gathered / uploaded / degraded once.
- **Combination-tiled GPU pair kernels** for xi+-, xi_g and xi_t (default;
  `kernel.tiled = False` restores the per-row kernels): one pass over the
  pairs for all tomographic combinations, shared tiles in
  `cuda/pair_tiles.cuh`. The fused 3x2pt path (`get_3x2pt_tomo`) runs its
  pair statistics in the same tiled kernels (its own kernel keeps only the
  aperture sections). Auto-only (`gc_auto_correlations_only`) and subset
  (`ggl_bin_combinations`) requests are served by the tiles too.
  `get_3x2pt_tomo` walks the pairs **once** for all three statistics
  (`cuda/tomo_tiled_3x2pt.cu`, up to 120 accumulators per thread; 8–20 %
  faster than three passes for 4 + 4 bins on an A100). xi+-:
  bit-identical auto combinations, 4.2–4.5x faster on an A100.
- **Payload packing** (`pack_pairs=True`, opt-in): 8 instead of 24 bytes per
  pair on the device (uint16 rotation angles + uint16 patch-local row indices,
  per-patch contiguous row blocks; kernels `gpu_tiled_packed_reduce_{xipm,dd,ds}`).
  A100: pair memory 6.6 → 2.3 GB (nside 512 production), 14.5 → 5.2 GB
  (nside 2048, k = 2.9), speed unchanged; GPU vs CPU 5e-15. Not bit-identical
  to unpacked: estimates move by 3e-5 (rms) of their patch scatter, unbiased.
  Serves every tomographic method (`vectorized_*`, `get_full_tomo_*`,
  `get_3x2pt_tomo`) and the aperture statistics on the GPU; the single-map
  `compute_*` methods need `pack_pairs=False`.
- `RowSpaceMapLoader`: reader threads + ring of pinned buffers + upload
  stream; results identical to the serial loop, GPU idle < 5 %.
- `pair_search_precision=`: precision of the pair search, decoupled from the
  stored rotation precision; **default `"float64"`** (no memory cost).
  `"rotation"` restores the historical search at rotation precision (float32
  by default), `"auto"` keeps that at full resolution and uses float64 with
  `resolution_factor`. A float32 search resolves separations only to
  `6e-8 / theta^2` (3 % at 5'); on the DES Y3 nside-512 production geometry it
  mis-bins pairs at the 0.05 sigma (rms) / 0.9 sigma (max) per-patch level
  against the exact result. A warning is logged when the jitter exceeds 1 %
  at `theta_min`.

### Changed
- **Cross-bin xi+- estimator.** For a tomographic combination (i, j) with
  i != j every pair contributes in both orientations (bin i at pixel a and j
  at b, and vice versa). CosmoFuse used to average the two orientation
  *ratios*, `(N_ab/W_ab + N_ba/W_ba) / 2`; it now takes the ratio of the
  summed orientations, `(N_ab + N_ba) / (W_ab + W_ba)` — the standard
  weighted estimator, TreeCorr's definition, and what xi_g and xi_t already
  did. The two coincide for equal per-bin weights; with the real per-bin DES
  Y3 weights they differ by ~3 % of max|xi+| per patch (0.02 sigma). The old
  form also halved a bin's estimate wherever one orientation had zero weight
  (bins with different masks). Auto combinations are unchanged. Applies to
  `vectorized_shear_shear`, `get_full_tomo_shear` and `get_3x2pt_tomo` on
  both backends; an explicit directional `sumofweights` is summed the same
  way. The single-map `compute_shear_shear` keeps its historical form.
- **Pair search precision default** is `"float64"` (see *Added*).
- **Patch selection default** (`select_patch_centers`, `Correlation.from_mask`):
  the filter-support masking check now uses the |filter|-weighted masked
  fraction by default (`filter_weighting="abs"`); `"signed"`/`"raw"` measures
  the deviation of the filter integral instead, `"pixels"` restores the old
  default. Always from the binary mask. New `U_crittenden`, `U_schneider`.
  Explicitly passed patch centres and existing pair files are unaffected.
- Map arrays whose last axis is neither `npix` nor `n_active` now raise a
  `ValueError` (previously undefined behaviour / out-of-bounds gathers on GPU).
- Pair file format: files **with virtual rows** are written as
  `format_version = 3` and store their index datasets under new names
  (`tc_pair_inds`, `tc_Q_inds`). CosmoFuse <= 4.20 accepts any version >= 2
  and would read virtual-row ids as pixel ids; with the new names it fails
  with a `KeyError` instead. Full-resolution files are still written as
  version 2 and remain readable by old versions. Unknown future versions are
  now rejected.

### Fixed
- Cumulative pair offsets were built as int32 and overflowed beyond 2^31
  pairs; now int64.
- `PinnedMapPipeline`: (i) a pinned host slot could be refilled while its
  previous asynchronous copy was still queued, and (ii) the upload stream did
  not wait for queued kernels that still read the device slot it overwrites.
  Both only bite when results stay on the device and the host runs ahead of
  the GPU. Covered by a CUDA stream simulator test (`tests/cuda_stream_sim.py`).

### Performance (A100 80 GB, DES Y3, 917 patches, 4 source bins, float32 maps + float64 accumulators)
| workload | 4.20.0 | 5.0.0 |
|---|---|---|
| nside 512, 15'–176', full resolution, real maps from disk (bit-identical results) | 157 ms / map-set | 26 ms |
| same, `resolution_factor=4` | — | 11.5 ms |
| same, `resolution_factor=2.9` | — | 9.1 ms |
| nside 2048, 5'–175', `resolution_factor=2.9`, `aperture_nside=512` | impossible (~1.7 TB) | 78 ms (17.7 GB) |
| `get_full_tomo_density`, nside 512, 4 lens bins, row-space host input (4.20 column: its per-row kernels) | 31.5 ms | 8.4 ms |
| `get_full_tomo_ggl`, 4 lens x 4 source bins | 96.4 ms | 23.6 ms |
| `get_3x2pt_tomo`, 4 + 4 bins | 203 ms | 38.7 ms |
| `get_3x2pt_tomo`, nside 2048, `resolution_factor=2.9`, packed | impossible | 266 ms |
