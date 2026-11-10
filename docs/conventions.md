# Conventions

## Angles and units

- All angular scales you pass (`theta_min`, `theta_max`, `patch_size`,
  `theta_Q`, the scales of `OnePoint`) are in **arcminutes**; result bin
  centres (`theta`) are in arcminutes too. `binedges` are in radians.
- Patch centres of `Integrated3PCF` are `(phi, theta)` in **radians**, in
  healpy's convention: $\theta$ is the colatitude (0 at the north pole),
  $\phi$ the longitude. `healpy.pix2ang` returns `(theta, phi)`, so the
  argument order is reversed from what healpy gives you.
- Maps are HEALPix **RING** ordered.

## Shear sign and the position angle

PixPoint expects the shear components in the local **(west, north)** frame,
the sky as seen from the ground (north up, east to the left): $\gamma_1 > 0$
is an elongation along east–west, $\gamma_2 > 0$ one along the NW–SE
diagonal. This is TreeCorr's convention on the sphere; PixPoint agrees with
TreeCorr's `GGCorrelation` and `KGCorrelation` on a catalogue of the pixel
centres, given the same `flip_g1`/`flip_g2`, to rounding.

Shear is projected onto the separation vector of a pair with the position
angle $\varphi$ measured at the pixel where the shear is defined, from the
local **east** direction towards north (the angle PixPoint stores). The
tangential and cross components are

$$
\gamma_{\rm t} = -\gamma_1 \cos 2\varphi + \gamma_2 \sin 2\varphi,
\qquad
\gamma_\times = -\gamma_1 \sin 2\varphi - \gamma_2 \cos 2\varphi,
$$

so that a positive $\gamma_{\rm t}$ means tangential alignment about the other
pixel (a mass concentration produces positive $\gamma_{\rm t}$). In complex
notation $\gamma_{\rm t} + i\gamma_\times = -\gamma\, e^{+2i\varphi}$ with
$\gamma = \gamma_1 + i\gamma_2$: the rotation is $e^{+2i\varphi}$ because the
shear frame (west, north) and the angle (from east) have opposite handedness.
With the angle measured from west instead, $\varphi_{\rm W} = \pi - \varphi$,
it is the familiar $-\gamma\, e^{-2i\varphi_{\rm W}}$.

Maps made in other frames differ by the sign of one or both components:

| map convention | frame of $(\gamma_1, \gamma_2)$ | flags |
|---|---|---|
| healpy / HEALPix spin-2 (e.g. Kaiser–Squires with `hp.alm2map_spin`) | $\hat\theta$ (south), $\hat\phi$ (east) | `flip_g1=True` |
| IAU (position angles north through east) | north, east | `flip_g1=True, flip_g2=True` |
| TreeCorr / (west, north) | west, north | none |

healpy differs from the IAU convention by the sign of the second component;
flipping both components only flips the sign of $\gamma_{\rm t}$ and
$\gamma_\times$ (and of `M_ap`, `M_x`), not $\xi_\pm$. A map binned from a
catalogue inherits whatever the catalogue's $e_1$, $e_2$ were defined with.
`flip_g1=True` / `flip_g2=True` on every shear method multiply that component
by −1 before measuring, at no cost, so you never have to rewrite a map.

Check the convention empirically rather than reasoning it out: measure
galaxy-galaxy lensing between the density contrast and the shear map of one
simulation (`Global2PCF.kg`), where $\gamma_{\rm t}$ must be positive on all
scales, and measure $\xi_\pm$ on an E-mode-only simulation, where a flipped
component turns $\xi_-$ into something that no longer follows the E-mode
prediction while $\xi_+$ is unaffected. Both checks take one call each.

For example, for a Gaussian convergence map turned into shear with
`hp.alm2map_spin`, `kg(kappa, shear, ..., flip_g1=True)` is positive on all
scales, `flip_g2=True` gives exactly its negative, and no flip (or both) gives
a $\gamma_{\rm t}$ an order of magnitude smaller that changes sign between
bins.

## Which bin is which

Results carry their row labels; never infer them from the array shape.

- `gg`, `kk`: `combinations` lists the tomographic pairs $(i, j)$ with
  $i \le j$, row-major: (0,0), (0,1), ..., (0,nz−1), (1,1), ...
- `kg`: `combinations` lists (lens bin, source bin), lens-major.
- Cross rows sum both orientations of every pixel pair.
- Mixed samples (different numbers of lens and source bins) work everywhere.

The same orders without measuring:

```python
from pixpoint import Integrated3PCF
Integrated3PCF.tomo_combinations(4)                  # [(0,0), (0,1), ...]
Integrated3PCF.tomo_combinations(4, auto_only=True)  # the diagonal
Integrated3PCF.kg_combinations(2, 4)                 # (lens, source) rows for 2 lens, 4 source bins
```

## Three-point functions: the x-projection

{class}`~pixpoint.Global3PCF` reports spin-2 three-point functions in the
**x-projection**: a triangle is seen from its *centre* vertex, legs 2 and 3
run from the centre to the outer vertices, and the shear at every vertex is
projected along the leg that connects it to the centre (the centre's shear
along leg 2), with the projection of the two-point estimators:

$$
\tilde\gamma = -\gamma\, e^{-2i\beta} = -\gamma\, e^{+2i\varphi},
\qquad \tilde\gamma = \gamma_{\rm t} + i\gamma_\times \text{ about the centre},
$$

where $\varphi$ is the position angle from local east towards north (as
above) and $\beta = \pi - \varphi$ the same direction measured from local
**west** towards north. `Global3PCF` measures all its angles from west, in
the sense of the (west, north) shear frame, so the opening angle
$\phi = \phi_3 - \phi_2$ (the position angles of the two legs as seen from the
centre, from west towards north) runs in the same sense as TreeCorr's, and
the multipoles are in $e^{in\phi}$. The same `flip_g1`/`flip_g2` as for the
two-point estimators apply: TreeCorr's `LogMultipole` run on a catalogue with
the same flags gives the same multipoles, up to its centre projection (a shift
of the multipole index by one), the labels of the legs and the sign
$(-1)^{\text{number of shear vertices}}$ (TreeCorr projects without the minus
sign of $\gamma_{\rm t}$).

Up to 8.1.0 `Global3PCF` measured its angles from east, which projected the
conjugate (mirror-image) shear field and reversed the opening angle: its
results matched TreeCorr only *without* `flip_g1` and conjugated. Results of
8.1.0 and earlier are not comparable with later ones; pair files are
converted when loaded. The four
shear components $\Gamma_0 \ldots \Gamma_3$ are labelled by which vertices are
conjugated: $\Gamma_0 = \langle \tilde\gamma\tilde\gamma\tilde\gamma\rangle$,
$\Gamma_1 = \langle \tilde\gamma^*\tilde\gamma\tilde\gamma\rangle$ (centre
conjugated), $\Gamma_2$ (leg 2), $\Gamma_3$ (leg 3). A theory prediction is
compared by converting it to this projection per triangle; the flat-sky
rotation to the centroid projection of Schneider & Lombardi (2003) is a
phase per triangle that you can apply yourself, and that PixPoint deliberately
does not apply for you.
