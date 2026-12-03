"""
Pair geometry and aperture filter calculations.

Handles the spatial geometry needed for 2-point and aperture statistics:

- **2PCF pair geometry**: For each HEALPix sky patch, finds all pixel pairs
  within the configured angular separation bins and computes the rotation
  factors e^{2iφ} needed to rotate the spin-2 shear field into the pair frame.

- **Aperture geometry**: For the aperture mass M_ap, computes for each pixel
  within a patch the angular distance θ to the patch centre, the compensated
  filter Q(θ), and the cos(2φ)/sin(2φ) factors needed to project the shear
  into tangential and cross components.  The scalar aperture M_g has its
  own geometry: by default the weighted mean of the field over the patch
  disc (the window of the patch 2PCFs, Halder et al. 2023), otherwise a
  filter U(θ) evaluated on the shear aperture discs on demand.
"""

from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Tuple,
    Union,
    cast,
)

import healpy as hp
import numpy as np
from tqdm import trange

from .correlation_helpers import Q_crittenden, filter_derivatives
from .moments import cell_frames, pair_angles, unit_vectors
from .packing import PACKED_BYTES_PER_PAIR, map_patches, pack_host_patch
from .treecode import (
    PatchCells,
    TreecodeGeometry,
    build_patch_cells,
    estimate_pairs_per_bin,
    level_groups,
)
from .utils import live_object_serial, pixel2RaDec

# A pixel (or coarse cell) whose centre lies within this angle (radians) of an
# aperture centre is *at* the centre: the tangential direction is not defined
# there.  0.2 arcsec: far below any pixel size, above the rounding of a centre
# held in float32 (3e-7 rad).
COINCIDENT = 1e-6
# Separation at which the limit theta -> 0 of a polar expansion is written.
_LIMIT = 1e-12


def _at_centre(ra: np.ndarray, dec: np.ndarray, ra_c: Any, dec_c: Any) -> np.ndarray:
    """Pixels within :data:`COINCIDENT` of the centre (haversine: the law of
    cosines resolves no separation below ~1e-8 rad)."""
    hav = (
        np.sin(0.5 * (dec - dec_c)) ** 2
        + np.cos(dec) * np.cos(dec_c) * np.sin(0.5 * (ra - ra_c)) ** 2
    )
    return np.asarray(hav < (0.5 * COINCIDENT) ** 2)


def _smooth_at_centre(
    aperture_filter: Callable[..., Any], theta_Q: float, scalar: bool
) -> bool:
    """Whether the filter's kernel is twice differentiable at the aperture
    centre: ``U' ~ theta`` for a scalar filter, ``Q ~ theta^2`` for a shear
    filter (``Q(theta) e^{-2 i phi}`` is singular at the centre otherwise).
    Decided from the scaling between ``1e-3 theta_Q`` and twice that."""
    eps = 1e-3 * np.radians(theta_Q / 60)
    t = np.array([eps, 2 * eps])
    with np.errstate(all="ignore"):
        if scalar:
            f = np.abs(filter_derivatives(aperture_filter, t, theta_Q)[0])
            bound = 0.6
        else:
            try:
                v = aperture_filter(t, theta_Q)
            except TypeError:
                v = aperture_filter(t)
            f = np.abs(np.asarray(v, dtype=np.float64))
            bound = 0.3
    if not np.all(np.isfinite(f)):
        return False
    return bool(f[0] <= bound * f[1])


class KApertureGeometry(NamedTuple):
    """CSR geometry of the scalar aperture ``M_g`` in *row space*:
    ``M_g = area · Σ w f val / Σ w`` over ``rows[offsets[p]:offsets[p+1]]``."""

    rows: np.ndarray
    values: np.ndarray
    offsets: np.ndarray
    area: np.ndarray


if TYPE_CHECKING:
    from .correlations import Integrated3PCF


class PairGeometry:
    @staticmethod
    def resolve_aperture_filter(
        aperture_filter: Optional[Callable[..., Any]] = None,
    ) -> Callable[..., Any]:
        return Q_crittenden if aperture_filter is None else aperture_filter

    @staticmethod
    def aperture_filter_key(aperture_filter: Callable[..., Any]) -> Any:
        """Identify the filter the cached aperture geometry was built with.

        Not ``id()``: nothing here holds a reference to the filter, so a
        transient one — a lambda or a ``functools.partial`` written inline,
        which is the documented way to pass this argument — is collected the
        moment the call returns, and the next one lands on the same address
        and is taken for it.  The result is a measurement silently made with
        the *previous* filter's Q values.  ``live_object_serial`` is unique
        per live object, so a recycled address cannot forge a hit.
        """
        if aperture_filter is Q_crittenden:
            return "Q_crittenden"
        return ("filter", live_object_serial(aperture_filter))

    @staticmethod
    def aperture_centres(
        owner: "Integrated3PCF", nside_level: int, n_patches: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """``(ra, dec)`` of the points the aperture filters are evaluated
        about: the patch centres.  Aperture geometry loaded from a pair file
        of PixPoint <= 8.2.0 was built about the centre of the pixel (at the
        aperture level) that contains the patch centre, and keeps it."""
        theta_c = np.asarray(owner.theta_center[:n_patches], dtype=np.float64)
        phi_c = np.asarray(owner.phi_center[:n_patches], dtype=np.float64)
        if getattr(owner, "_legacy_aperture_centre", False):
            ra_c, dec_c = pixel2RaDec(
                hp.ang2pix(nside_level, theta_c, phi_c), nside_level
            )
            return np.asarray(ra_c, np.float64), np.asarray(dec_c, np.float64)
        return phi_c, np.pi / 2.0 - theta_c

    @staticmethod
    def evaluate_aperture_filter(
        owner: "Integrated3PCF",
        aperture_filter: Callable[..., Any],
        theta: np.ndarray,
    ) -> np.ndarray:
        try:
            values = aperture_filter(theta, owner.theta_Q)
        except TypeError:
            values = aperture_filter(theta)
        return np.asarray(values, dtype=owner.rotation_dtype)

    @staticmethod
    def ensure_aperture_pairs(
        owner: "Integrated3PCF",
        aperture_filter: Optional[Callable[..., Any]] = None,
    ) -> None:
        filter_fn = PairGeometry.resolve_aperture_filter(aperture_filter)
        filter_key = PairGeometry.aperture_filter_key(filter_fn)
        if owner.Q_inds_flat is None:
            if owner.Q_inds and owner._aperture_filter_active_key == filter_key:
                owner._prepare_aperture_flat()
                return
            owner.find_aperture_pairs(aperture_filter=filter_fn)
            return

        if owner._aperture_filter_active_key != filter_key:
            owner.find_aperture_pairs(aperture_filter=filter_fn)

    @staticmethod
    def k_aperture_geometry(
        owner: "Integrated3PCF",
        aperture_filter: Optional[Callable[..., Any]] = None,
    ) -> KApertureGeometry:
        """Geometry of the scalar aperture ``M_g`` (host, row space, cached).

        ``aperture_filter=None`` (default): the weighted mean of the field
        over the patch disc, ``Σ w f / Σ w`` over the unmasked pixels within
        ``patch_size`` of the centre -- the top-hat window W in which the
        patch 2PCFs are measured (Halder et al. 2023, eq. 3.11; "the mean of
        the pixel values" for unit weights).  With ``aperture_nside`` it is
        the patch mean of the map degraded to that level (cells whose centre
        lies in the disc), like every aperture statistic.

        A filter U: the shear aperture discs (radius 5 θ_Q, coarse at
        ``aperture_nside``) with U evaluated on them about the patch centre
        and the filter normalisation ``A · Σ w f U / Σ w`` of ``M_a``.
        """
        if aperture_filter is None:
            return PairGeometry._patch_mean_geometry(owner)
        values = PairGeometry.k_aperture_values(owner, aperture_filter)
        if owner.Q_inds_flat is None:  # no patches
            empty = np.zeros(0, dtype=owner.rotation_dtype)
            return KApertureGeometry(
                np.zeros(0, dtype=np.int64), empty, np.zeros(1, np.int64), empty
            )
        return KApertureGeometry(
            owner._aperture_row_inds(),
            values,
            np.asarray(owner.Q_offsets, dtype=np.int64),
            np.asarray(owner.Q_patch_area_flat, dtype=owner.rotation_dtype),
        )

    @staticmethod
    def _patch_mean_geometry(owner: "Integrated3PCF") -> KApertureGeometry:
        ap_cells = owner._aperture_cells()
        key = (
            int(owner.nside),
            owner.aperture_nside,
            float(owner.patch_size),
            int(owner.n_patches),
            live_object_serial(owner.map_inds),
            live_object_serial(owner.theta_center),
            live_object_serial(owner.phi_center),
        )
        cache = owner.__dict__.get("_patch_mean_cache")
        if cache is not None and cache[0] == key:
            return cast(KApertureGeometry, cache[1])
        radius = np.radians(owner.patch_size / 60)
        npix = hp.nside2npix(owner.nside)
        discs = []
        for i in range(int(owner.n_patches)):
            vec = hp.ang2vec(owner.theta_center[i], owner.phi_center[i])
            if ap_cells is None:
                disc = hp.query_disc(owner.nside, vec=vec, radius=radius)
                discs.append(disc[owner.map_mask[disc]])
                continue
            # coarse aperture level: observed cells -> virtual ids npix + cell
            assert owner.aperture_nside is not None
            cell_pix = ap_cells[0]
            disc = hp.query_disc(int(owner.aperture_nside), vec=vec, radius=radius)
            pos = np.minimum(np.searchsorted(cell_pix, disc), max(cell_pix.size - 1, 0))
            observed = (
                cell_pix[pos] == disc if cell_pix.size else np.zeros(disc.size, bool)
            )
            discs.append(pos[observed].astype(np.int64) + npix)
        sizes = np.array([d.size for d in discs], dtype=np.int64)
        offsets = np.zeros(sizes.size + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(sizes)
        pix = np.concatenate(discs) if discs else np.zeros(0, dtype=np.int64)
        lut = owner._global_to_row_lut()
        rows = owner._global_ids_to_rows(pix.astype(owner.index_dtype), lut)
        geometry = KApertureGeometry(
            np.asarray(rows, dtype=owner.index_dtype),
            np.ones(pix.size, dtype=owner.rotation_dtype),
            offsets,
            np.ones(sizes.size, dtype=owner.rotation_dtype),
        )
        owner.__dict__["_patch_mean_cache"] = (key, geometry)
        return geometry

    @staticmethod
    def k_aperture_values(
        owner: "Integrated3PCF",
        aperture_filter: Callable[..., Any],
    ) -> np.ndarray:
        """Flat values of a scalar filter U on the shear aperture discs,
        aligned with ``Q_inds_flat`` (cached per geometry and filter).

        The shear filter Q is evaluated while the aperture discs are found
        (and is stored in pair files); U is evaluated here from the same
        pixels and patch centres, so a change of U needs no new disc search
        and pair files need no extra dataset.  Builds the aperture geometry
        first if there is none.
        """
        filter_fn = aperture_filter
        if owner.Q_inds_flat is None:
            if owner.Q_inds:
                owner._prepare_aperture_flat()
            else:
                owner.find_aperture_pairs()
        if owner.Q_inds_flat is None:  # no patches
            return np.zeros(0, dtype=owner.rotation_dtype)
        key = PairGeometry.aperture_filter_key(filter_fn)
        ctx = owner.compute_context
        cached = ctx.Q_val_k_cache
        # (geometry, key, filter): the filter is held so that its key, a
        # live-object serial, cannot be reissued while the entry exists.
        if cached is not None and cached[0] is owner.Q_inds_flat and cached[1] == key:
            return cast(np.ndarray, cached[3])
        values = PairGeometry._evaluate_k_aperture_filter(owner, filter_fn)
        ctx.Q_val_k_cache = (owner.Q_inds_flat, key, filter_fn, values)
        return values

    @staticmethod
    def aperture_moment_geometry(
        owner: "Integrated3PCF",
        aperture_filter: Callable[..., Any],
        scalar: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Per disc cell of a coarse aperture level: the position angle
        ``psi`` of the centre seen from the cell (east -> north, the pair
        finder's convention; the stored bearing is ``pi - psi``), ``1 /
        theta`` and the filter's first and second derivative at ``theta``
        (``correlation_helpers.filter_derivatives``) -- what the moment
        kernels need on top of the plain geometry.  Rotation precision,
        aligned with ``Q_inds_flat``; cached per geometry and filter.

        ``scalar``: the filter is a scalar filter U (``False``: a shear
        filter Q).  The expansion is in polar coordinates about the patch
        centre, which a cell may contain:

        * a cell *at* the centre (:data:`COINCIDENT`) has no direction.  A
          shear cell gets no correction (its plain term is zero); a scalar
          cell gets the isotropic second-order term ``U''(0) (xx + yy) / 2``,
          written as the limit ``theta -> 0`` of the polar terms;
        * a filter that is not smooth at the centre (``Q(0) != 0``, a cusp
          of U) has no expansion there: cells closer to the centre than one
          cell size keep their plain term only.
        """
        assert owner.aperture_nside is not None
        if owner.Q_inds_flat is None:
            if owner.Q_inds:
                owner._prepare_aperture_flat()
            else:
                owner.find_aperture_pairs()
        rot = owner.rotation_dtype
        if owner.Q_inds_flat is None:  # no patches
            empty = np.zeros(0, dtype=rot)
            return empty, empty, empty, empty
        key = (PairGeometry.aperture_filter_key(aperture_filter), bool(scalar))
        ctx = owner.compute_context
        cache = ctx.__dict__.setdefault("aperture_moment_cache", {})
        hit = cache.get(key)
        if hit is not None and hit[0] is owner.Q_inds_flat:
            return cast(Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], hit[2])
        ap_cells = owner._aperture_cells()
        assert ap_cells is not None
        nside_q = int(owner.aperture_nside)
        q_inds = np.asarray(owner.Q_inds_flat, dtype=np.int64)
        offsets = np.asarray(owner.Q_offsets, dtype=np.int64)
        n_patches = offsets.size - 1
        counts = np.diff(offsets)
        pix = ap_cells[0][q_inds - hp.nside2npix(owner.nside)]
        geom = cell_frames(*pixel2RaDec(pix, nside_q))
        ra_c, dec_c = PairGeometry.aperture_centres(owner, nside_q, n_patches)
        xc = np.repeat(unit_vectors(ra_c, dec_c), counts, axis=0)
        east = np.einsum("ij,ij->i", geom[:, 3:6], xc)
        north = np.einsum("ij,ij->i", geom[:, 6:9], xc)
        psi = np.arctan2(north, east)
        # sin(theta) = |tangential part of the centre|: exact at small theta,
        # where a cell may now lie (arccos resolves nothing below ~1e-8 rad)
        theta = np.arctan2(
            np.hypot(east, north), np.einsum("ij,ij->i", geom[:, 0:3], xc)
        )
        at_centre = theta < COINCIDENT
        safe = np.where(at_centre, 1.0, theta)
        inv_theta = np.where(at_centre, 0.0, 1.0 / safe)
        dval, ddval = filter_derivatives(aperture_filter, safe, owner.theta_Q)
        dval = np.where(at_centre, 0.0, dval)
        ddval = np.where(at_centre, 0.0, ddval)
        psi = np.where(at_centre, 0.0, psi)
        smooth = _smooth_at_centre(aperture_filter, owner.theta_Q, scalar)
        if not smooth:
            near = theta < hp.nside2resol(nside_q)
            inv_theta = np.where(near, 0.0, inv_theta)
            dval = np.where(near, 0.0, dval)
            ddval = np.where(near, 0.0, ddval)
        elif scalar and np.any(at_centre):
            # the limit theta -> 0 of  U'' Qqq / 2 + (U' / theta) Qpp / 2  is
            # U''(0) (Qqq + Qpp) / 2: written with U' = U''(0) theta at theta =
            # _LIMIT, where the first-order term U' Dq has vanished
            hess = filter_derivatives(aperture_filter, np.zeros(1), owner.theta_Q)[1][0]
            if np.isfinite(hess):
                inv_theta = np.where(at_centre, 1.0 / _LIMIT, inv_theta)
                dval = np.where(at_centre, hess * _LIMIT, dval)
                ddval = np.where(at_centre, hess, ddval)
        out = (
            psi.astype(rot),
            inv_theta.astype(rot),
            np.asarray(dval, dtype=rot),
            np.asarray(ddval, dtype=rot),
        )
        cache[key] = (owner.Q_inds_flat, aperture_filter, out)
        return out

    @staticmethod
    def _evaluate_k_aperture_filter(
        owner: "Integrated3PCF", filter_fn: Callable[..., Any]
    ) -> np.ndarray:
        """U(ϑ) for every aperture pixel, ϑ measured from the patch centre
        exactly as :meth:`get_pairs_M_a_helper` measures it for Q.  A pixel
        at the centre carries U(0) (zero if the filter is singular there)."""
        q_inds = np.asarray(owner.Q_inds_flat, dtype=np.int64)
        offsets = np.asarray(owner.Q_offsets, dtype=np.int64)
        n_patches = offsets.size - 1
        counts = np.diff(offsets)
        ap_cells = owner._aperture_cells()
        if ap_cells is None:
            nside_q = int(owner.nside)
            pix = q_inds
        else:
            # coarse aperture level: ids are virtual rows npix + cell index
            assert owner.aperture_nside is not None
            nside_q = int(owner.aperture_nside)
            pix = ap_cells[0][q_inds - hp.nside2npix(owner.nside)]
        ra_c, dec_c = PairGeometry.aperture_centres(owner, nside_q, n_patches)
        ra_c = np.repeat(np.asarray(ra_c), counts)
        dec_c = np.repeat(np.asarray(dec_c), counts)
        ra, dec = pixel2RaDec(pix, nside_q)
        cos_vartheta = np.cos(ra - ra_c) * np.cos(dec_c) * np.cos(dec) + np.sin(
            dec_c
        ) * np.sin(dec)
        at_centre = _at_centre(ra, dec, ra_c, dec_c)
        vartheta = np.where(at_centre, 0.0, np.arccos(np.clip(cos_vartheta, -1.0, 1.0)))
        with np.errstate(all="ignore"):
            values = PairGeometry.evaluate_aperture_filter(owner, filter_fn, vartheta)
        return np.where(at_centre & ~np.isfinite(values), 0.0, values).astype(
            owner.rotation_dtype, copy=False
        )

    @staticmethod
    def get_pairs_helper(
        owner: "Integrated3PCF",
        i: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        vec = hp.ang2vec(owner.theta_center[i], owner.phi_center[i])
        patch_inds = hp.query_disc(
            owner.nside, vec=vec, radius=np.radians(owner.patch_size / 60)
        )
        pix_inds = patch_inds[owner.map_mask[patch_inds]]
        ra, dec = pixel2RaDec(pix_inds, owner.nside)
        owner._pair_finder.kernel = owner._compute_pairs_kernel
        all_inds, exp2theta, ninds = owner._pair_finder.get_pairs_patch_flat(
            pix_inds,
            ra,
            dec,
        )
        return (
            all_inds,
            exp2theta.astype(owner.rotation_complex_dtype, copy=False),
            ninds.astype(owner.index_dtype, copy=False),
        )

    @staticmethod
    def coarse_nsides(owner: "Integrated3PCF") -> Tuple[int, ...]:
        """Distinct coarse levels used by the 2PCF bins, descending nside."""
        levels = {int(ns) for ns in owner.level_nside if int(ns) != int(owner.nside)}
        return tuple(sorted(levels, reverse=True))

    @staticmethod
    def get_pairs_helper_levels(
        owner: "Integrated3PCF",
        i: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, PatchCells, np.ndarray, np.ndarray]:
        """Static-treecode pair search for patch ``i``.

        Every resolution level is searched only in the (contiguous) bin
        range it owns.  Coarse pair indices are returned as ``npix +
        patch-local cell index``; :meth:`find_pairs` shifts them
        to global virtual-row ids once all patches are known.

        The last two arrays are the moment geometry of the coarse-level
        pairs (a contiguous tail of the pair list, since the levels get
        coarser with the bin): the full position angles at both ends
        ``(2, n_coarse)`` and the inverse separation ``(n_coarse,)``, at the
        rotation precision.  Empty when ``cell_moments`` is off.
        """
        vec = hp.ang2vec(owner.theta_center[i], owner.phi_center[i])
        patch_inds = hp.query_disc(
            owner.nside, vec=vec, radius=np.radians(owner.patch_size / 60)
        )
        pix_inds = patch_inds[owner.map_mask[patch_inds]]
        coarse = PairGeometry.coarse_nsides(owner)
        cells = build_patch_cells(owner.nside, pix_inds, coarse)

        npix = hp.nside2npix(owner.nside)
        owner._pair_finder.kernel = owner._compute_pairs_kernel
        want_moments = getattr(owner, "cell_moments", None) is not None
        all_inds, all_exp, all_ninds = [], [], []
        all_phi: List[np.ndarray] = []
        all_inv_d: List[np.ndarray] = []
        for nside_b, b0, b1 in level_groups(owner.level_nside):
            if nside_b == owner.nside:
                ids = pix_inds
                ra, dec = pixel2RaDec(pix_inds, owner.nside)
                shift = 0
            else:
                level = coarse.index(nside_b)
                ids = np.arange(cells.n_cells[level], dtype=np.int64)
                ra, dec = cells.ra[level], cells.dec[level]
                shift = npix
            inds, exp2theta, ninds = owner._pair_finder.get_pairs_patch_flat(
                ids, ra, dec, binedges=owner.binedges[b0 : b1 + 1]
            )
            if shift and want_moments:
                phi, inv_d = PairGeometry.coarse_pair_geometry(
                    owner, ra, dec, inds[0], inds[1]
                )
                all_phi.append(phi)
                all_inv_d.append(inv_d)
            if shift:
                inds = inds + owner.index_dtype.type(shift)
            all_inds.append(inds)
            all_exp.append(exp2theta)
            all_ninds.append(ninds)

        rot = owner.rotation_dtype
        return (
            np.concatenate(all_inds, axis=1).astype(owner.index_dtype, copy=False),
            np.concatenate(all_exp, axis=1).astype(
                owner.rotation_complex_dtype, copy=False
            ),
            np.concatenate(all_ninds).astype(owner.index_dtype, copy=False),
            cells,
            (
                np.concatenate(all_phi, axis=1)
                if all_phi
                else np.zeros((2, 0), dtype=rot)
            ),
            np.concatenate(all_inv_d) if all_inv_d else np.zeros(0, dtype=rot),
        )

    @staticmethod
    def coarse_pair_geometry(
        owner: "Integrated3PCF",
        ra: np.ndarray,
        dec: np.ndarray,
        ids_a: np.ndarray,
        ids_b: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Full position angles ``(2, n)`` and inverse separation ``(n,)`` of
        the element pairs ``(ids_a, ids_b)`` of one level, from the elements'
        positions, at the rotation precision (``moments.pair_angles``)."""
        geom = cell_frames(ra, dec)
        a = np.asarray(ids_a, dtype=np.int64)
        b = np.asarray(ids_b, dtype=np.int64)
        phi_a, phi_b, inv_d = pair_angles(geom[a], geom[b])
        rot = owner.rotation_dtype
        return (
            np.stack((phi_a, phi_b)).astype(rot, copy=False),
            inv_d.astype(rot, copy=False),
        )

    @staticmethod
    def preflight_pair_memory(owner: "Integrated3PCF") -> Optional[Dict[str, Any]]:
        """Project the pair memory *before* pair finding and fail early.

        Uses the analytic pair-separation distribution of a disc with the
        actual number of unmasked pixels per patch.  Raises ``MemoryError``
        (naming a ``resolution_factor`` that fits) if the projection exceeds
        the budget: ``owner.memory_budget_gb`` if given, otherwise the free
        device memory on GPU backends.  Returns the projection.
        """
        budget = owner.memory_budget_gb
        budget_is_device = False
        if budget is None:
            if owner.backend.name != "cupy":
                return None
            try:
                free_bytes, _ = owner.backend.module.cuda.runtime.memGetInfo()
            except Exception:  # pragma: no cover - driver query failed
                return None
            budget = free_bytes / 1e9
            budget_is_device = True
        if not np.isfinite(budget):
            return None

        radius = np.radians(owner.patch_size / 60)
        n_pix = np.empty(owner.n_patches, dtype=np.int64)
        for i in range(owner.n_patches):
            vec = hp.ang2vec(owner.theta_center[i], owner.phi_center[i])
            disc = hp.query_disc(owner.nside, vec=vec, radius=radius)
            n_pix[i] = int(np.count_nonzero(owner.map_mask[disc]))

        # Project the resource actually being budgeted against.  The two are
        # not the same number: the exact geometry is 24 B/pair and lives in
        # host RAM, while what ``prepare()`` uploads is 8 B/pair whenever
        # ``pack_pairs`` is on.  Charging the host layout against free
        # *device* memory rejects runs that fit -- which is exactly the
        # nside 2048 case packing exists for.
        exact_bytes_per_pair = (
            2 * owner.index_dtype.itemsize + 2 * owner.rotation_complex_dtype.itemsize
        )
        if budget_is_device:
            resource = "device"
            packed = bool(getattr(owner, "pack_pairs", False))
        else:
            resource = "host"
            packed = bool(getattr(owner, "pack_host_pairs", False))
        bytes_per_pair = PACKED_BYTES_PER_PAIR if packed else exact_bytes_per_pair

        def projected_gb(level_nside: np.ndarray) -> float:
            pairs = estimate_pairs_per_bin(
                n_pix, owner.binedges, level_nside, owner.nside, radius
            )
            return float(pairs.sum() * bytes_per_pair / 1e9)

        from .treecode import assign_levels, is_power_of_two

        need = projected_gb(owner.level_nside)
        report = {
            "projected_gb": need,
            "budget_gb": float(budget),
            "resource": resource,
            "bytes_per_pair": int(bytes_per_pair),
        }
        if need <= budget:
            return report

        suggestion = None
        if is_power_of_two(owner.nside):
            current = owner.resolution_factor or np.inf
            for k in (16.0, 11.6, 8.0, 5.8, 4.0, 2.9, 2.0):
                if k >= current:
                    continue
                gb = projected_gb(assign_levels(owner.binedges, owner.nside, k))
                if gb <= budget:
                    suggestion = (k, gb)
                    break
        hint = (
            f"resolution_factor={suggestion[0]:g} would need ~{suggestion[1]:.3g} GB."
            if suggestion
            else "No resolution_factor >= 2 fits; reduce the number of patches "
            "(load_pairs(start_ind, stop_ind) chunks) or the angular range."
        )
        mode = (
            "full resolution"
            if owner.resolution_factor is None
            else f"resolution_factor={owner.resolution_factor:g}"
        )
        raise MemoryError(
            f"Projected pair geometry for {owner.n_patches} patches at nside "
            f"{owner.nside} ({mode}): ~{need:.3g} GB of {resource} memory at "
            f"{bytes_per_pair} B/pair, budget {budget:.3g} GB. "
            f"{hint} (The static treecode is a different, windowed estimator: "
            "use the same resolution_factor for data and simulations. Set "
            "memory_budget_gb=float('inf') to skip this check.)"
        )

    @staticmethod
    def find_pairs(owner: "Integrated3PCF") -> None:
        PairGeometry.preflight_pair_memory(owner)

        coarse = PairGeometry.coarse_nsides(owner)
        want_moments = bool(coarse) and getattr(owner, "cell_moments", None) is not None
        pair_inds: List[Any] = []
        pair_exp2phi: List[Any] = []
        pair_phi: List[np.ndarray] = []
        pair_inv_d: List[np.ndarray] = []
        bins: List[np.ndarray] = []
        patch_cells: List[PatchCells] = []
        for i in trange(owner.n_patches, desc="2PCF pairs", unit=" patches"):
            result: Tuple[Any, ...]
            if coarse:
                result = PairGeometry.get_pairs_helper_levels(owner, i)
                patch_cells.append(result[3])
                if want_moments:
                    pair_phi.append(result[4])
                    pair_inv_d.append(result[5])
            else:
                # Full resolution: the single-level search, unchanged.
                result = PairGeometry.get_pairs_helper(owner, i)

            pair_inds.append(result[0])
            pair_exp2phi.append(result[1])
            bins.append(result[2])

        treecode = None
        if coarse:
            treecode = TreecodeGeometry.from_patches(owner.nside, coarse, patch_cells)
            npix = hp.nside2npix(owner.nside)
            if (
                npix + owner.n_aperture_cells + treecode.n_cells
                > np.iinfo(owner.index_dtype).max
            ):
                raise OverflowError(
                    "pixel + coarse-cell ids exceed the index dtype range"
                )
            # patch-local cell index -> global virtual-row id
            starts = treecode.level_starts(first=owner.n_aperture_cells)
            groups = level_groups(owner.level_nside)
            for i in range(owner.n_patches):
                edges = np.concatenate(([0], np.cumsum(bins[i], dtype=np.int64)))
                for nside_b, b0, b1 in groups:
                    if nside_b == owner.nside:
                        continue
                    level = coarse.index(nside_b)
                    shift = starts[level] + treecode.cell_offsets[level, i]
                    if shift:
                        pair_inds[i][
                            :, edges[b0] : edges[b1]
                        ] += owner.index_dtype.type(shift)

        owner.pair_inds = pair_inds
        owner.pair_exp2phi = pair_exp2phi
        owner.pair_phi = pair_phi if want_moments else None
        owner.pair_inv_d = pair_inv_d if want_moments else None
        owner.bins = bins
        owner._treecode = treecode
        owner.packed_pairs = None
        owner.packed_block_ids = None
        owner.packed_block_sizes = None
        owner.packed_inv_d = None
        if getattr(owner, "pack_host_pairs", False):
            PairGeometry.pack_host_pairs(owner)
        owner._invalidate_prepared_state()

    @staticmethod
    def pack_host_pairs(owner: "Integrated3PCF") -> None:
        """Replace the exact host pair geometry by its packed form (8 B/pair).

        Packing runs on the *global ids* rather than the device rows used in
        :meth:`Integrated3PCF.prepare`; both orderings agree (``map_inds`` is
        ascending and virtual rows are appended in id order), so the packed
        payload is identical and the row blocks stay mask-independent -- a
        packed pair file can still be loaded into any matching mask.  Each
        patch is released as soon as it is packed, so the exact and the
        packed geometry never coexist for the whole catalogue.
        """
        groups = level_groups(owner.level_nside)

        assert owner.pair_inds is not None and owner.pair_exp2phi is not None
        assert owner.bins is not None
        pair_inds, pair_exp2phi, bins = owner.pair_inds, owner.pair_exp2phi, owner.bins
        pair_phi, pair_inv_d = owner.pair_phi, owner.pair_inv_d
        moments = pair_phi is not None and pair_inv_d is not None
        b_c = owner._first_coarse_bin()
        edges = np.asarray(owner.binedges, dtype=np.float64)

        def pack_one(
            i: int,
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
            mom = None
            if moments:
                assert pair_phi is not None and pair_inv_d is not None
                mom = (pair_phi[i], pair_inv_d[i], b_c, edges)
            out = pack_host_patch(
                pair_inds[i],
                pair_exp2phi[i],
                bins[i],
                groups,
                owner.index_dtype,
                moments=mom,
            )
            # free the exact arrays of this patch as soon as it is packed
            pair_inds[i] = None
            pair_exp2phi[i] = None
            if moments:
                assert pair_phi is not None and pair_inv_d is not None
                pair_phi[i] = None
                pair_inv_d[i] = None
            return out

        out = map_patches(pack_one, owner.n_patches)
        owner.packed_pairs = [o[0] for o in out]
        owner.packed_block_ids = [o[1] for o in out]
        owner.packed_block_sizes = [o[2] for o in out]
        owner.packed_inv_d = [cast(np.ndarray, o[3]) for o in out] if moments else None
        owner.pair_inds = None
        owner.pair_exp2phi = None
        owner.pair_phi = None
        owner.pair_inv_d = None

    @staticmethod
    def get_pairs_patch_M_a(
        owner: "Integrated3PCF",
        pixels_RA_Q_patch: np.ndarray,
        pixels_dec_Q_patch: np.ndarray,
        Q_patch_center_RA: Union[float, np.ndarray],
        Q_patch_center_dec: Union[float, np.ndarray],
        aperture_filter: Optional[Callable[..., Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute the aperture geometry for pixels relative to a patch centre.

        For each pixel, calculates:
        - ϑ: angular distance to the patch centre (great-circle)
        - φ: position angle of the pixel relative to the centre
        - cos(2φ), sin(2φ): needed to project shear into tangential component
          γ_t = -γ₁·cos(2φ) - γ₂·sin(2φ)
        - Q(ϑ): the compensated aperture filter value

        A pixel at the centre (:data:`COINCIDENT`) has no tangential
        direction: its three values are zero.

        Returns (cos_2phi, sin_2phi, Q).
        """
        # Hoisted trig: each of these arrays was previously recomputed
        # two to three times below (bit-identical results).
        delta_ra = pixels_RA_Q_patch - Q_patch_center_RA
        cos_delta_ra = np.cos(delta_ra)
        sin_delta_ra = np.sin(delta_ra)
        cos_dec = np.cos(pixels_dec_Q_patch)
        sin_dec = np.sin(pixels_dec_Q_patch)
        cos_dec_c = np.cos(Q_patch_center_dec)
        sin_dec_c = np.sin(Q_patch_center_dec)

        # Great-circle angular distance ϑ via spherical law of cosines
        cos_vartheta = cos_delta_ra * cos_dec_c * cos_dec + sin_dec_c * sin_dec
        at_centre = _at_centre(
            np.asarray(pixels_RA_Q_patch),
            np.asarray(pixels_dec_Q_patch),
            Q_patch_center_RA,
            Q_patch_center_dec,
        )
        # a pixel at the centre: any regular value for the arithmetic below
        # (its results are set to zero at the end)
        cos_vartheta = np.where(at_centre, 0.0, cos_vartheta)
        vartheta = np.arccos(cos_vartheta)
        sin_vartheta = np.sqrt(1 - cos_vartheta**2)
        # Position angle φ of the great circle to the centre, at the pixel
        # (where the shear is defined): the bearing formula evaluated at the
        # pixel.  Both components carry cos(dec) of the *centre*; before 7.6.0
        # this one used the pixel's, so |e^{2iφ}| != 1 off the centre.
        cos_phi = sin_delta_ra * cos_dec_c / sin_vartheta
        sin_phi = (
            cos_dec * sin_dec_c - sin_dec * cos_dec_c * cos_delta_ra
        ) / sin_vartheta
        # Double-angle identities for the spin-2 shear projection
        cos_2phi = cos_phi * cos_phi - sin_phi * sin_phi
        sin_2phi = 2 * sin_phi * cos_phi

        # Evaluate the compensated aperture filter Q(ϑ)
        filter_fn = PairGeometry.resolve_aperture_filter(aperture_filter)
        Q = PairGeometry.evaluate_aperture_filter(owner, filter_fn, vartheta)

        if np.any(at_centre):
            cos_2phi = np.where(at_centre, 0.0, cos_2phi)
            sin_2phi = np.where(at_centre, 0.0, sin_2phi)
            Q = np.where(at_centre, 0.0, Q).astype(Q.dtype, copy=False)
        return cos_2phi, sin_2phi, Q

    @staticmethod
    def get_pairs_M_a_helper(
        owner: "Integrated3PCF",
        i: int,
        aperture_filter: Optional[Callable[..., Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        vec = hp.ang2vec(owner.theta_center[i], owner.phi_center[i])
        ap_cells = owner._aperture_cells()
        if ap_cells is not None:
            # Coarse aperture level: the statistic of the (weighted-mean)
            # degraded map at ``aperture_nside``.  A coarse pixel is observed
            # if any of its children is; indices are virtual-row ids.
            return PairGeometry._get_pairs_M_a_coarse(
                owner, i, vec, ap_cells[0], aperture_filter
            )
        patch_inds = hp.query_disc(
            owner.nside, vec=vec, radius=np.radians(owner.radius_filter / 60)
        )
        qpix_inds = patch_inds[owner.map_mask[patch_inds]]

        # filter and tangential direction about the patch centre itself, the
        # centre of the disc (a pixel at the centre stays in the disc: zero
        # for the shear, U(0) for a scalar filter)
        ra_center = np.float64(owner.phi_center[i])
        dec_center = np.pi / 2.0 - np.float64(owner.theta_center[i])
        q_ra, q_dec = pixel2RaDec(qpix_inds, owner.nside)
        q_cos, q_sin, q_val = PairGeometry.get_pairs_patch_M_a(
            owner,
            q_ra,
            q_dec,
            ra_center,
            dec_center,
            aperture_filter=aperture_filter,
        )

        q_patch_area = owner.rotation_dtype.type(
            qpix_inds.size * hp.nside2pixarea(owner.nside)
        )
        return (
            q_cos.astype(owner.rotation_dtype, copy=False),
            q_sin.astype(owner.rotation_dtype, copy=False),
            q_val.astype(owner.rotation_dtype, copy=False),
            qpix_inds.astype(owner.index_dtype, copy=False),
            q_patch_area,
        )

    @staticmethod
    def _get_pairs_M_a_coarse(
        owner: "Integrated3PCF",
        i: int,
        vec: np.ndarray,
        cell_pix: np.ndarray,
        aperture_filter: Optional[Callable[..., Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        assert owner.aperture_nside is not None  # coarse aperture only
        nside_ap = int(owner.aperture_nside)
        # the cells of the degraded map whose centre lies in the disc about
        # the patch centre; filter and tangential direction about that centre
        disc = hp.query_disc(
            nside_ap, vec=vec, radius=np.radians(owner.radius_filter / 60)
        )
        pos = np.searchsorted(cell_pix, disc)
        pos = np.minimum(pos, max(cell_pix.size - 1, 0))
        observed = (
            cell_pix[pos] == disc if cell_pix.size else np.zeros(disc.size, dtype=bool)
        )
        qpix = disc[observed]
        cell_index = pos[observed]

        ra_center = np.float64(owner.phi_center[i])
        dec_center = np.pi / 2.0 - np.float64(owner.theta_center[i])
        q_ra, q_dec = pixel2RaDec(qpix, nside_ap)
        q_cos, q_sin, q_val = PairGeometry.get_pairs_patch_M_a(
            owner, q_ra, q_dec, ra_center, dec_center, aperture_filter=aperture_filter
        )
        q_patch_area = owner.rotation_dtype.type(qpix.size * hp.nside2pixarea(nside_ap))
        npix = hp.nside2npix(owner.nside)
        return (
            q_cos.astype(owner.rotation_dtype, copy=False),
            q_sin.astype(owner.rotation_dtype, copy=False),
            q_val.astype(owner.rotation_dtype, copy=False),
            (cell_index + npix).astype(owner.index_dtype, copy=False),
            q_patch_area,
        )

    @staticmethod
    def find_aperture_pairs(
        owner: "Integrated3PCF",
        aperture_filter: Optional[Callable[..., Any]] = None,
        k_aperture_filter: Optional[Callable[..., Any]] = None,
    ) -> None:
        filter_fn = PairGeometry.resolve_aperture_filter(aperture_filter)
        owner._legacy_aperture_centre = False
        owner.Q_cos, owner.Q_sin, owner.Q_val, owner.Q_inds, owner.Q_patch_area = (
            [],
            [],
            [],
            [],
            [],
        )

        for i in trange(owner.n_patches, desc="M_a data", unit=" patches"):
            q_cos, q_sin, q_val, q_inds, q_patch_area = (
                PairGeometry.get_pairs_M_a_helper(owner, i, aperture_filter=filter_fn)
            )
            owner.Q_cos.append(q_cos)
            owner.Q_sin.append(q_sin)
            owner.Q_val.append(q_val)
            owner.Q_inds.append(q_inds)
            owner.Q_patch_area.append(q_patch_area)

        owner._prepare_aperture_flat()
        owner._aperture_filter_active_key = PairGeometry.aperture_filter_key(filter_fn)
        if k_aperture_filter is not None:
            PairGeometry.k_aperture_geometry(owner, k_aperture_filter)

    @staticmethod
    def prepare_aperture_flat(owner: "Integrated3PCF") -> None:
        if not owner.Q_inds:
            owner.Q_inds_flat = None
            owner.Q_cos_flat = None
            owner.Q_sin_flat = None
            owner.Q_val_flat = None
            owner.Q_offsets = None
            owner.Q_patch_area_flat = None
            owner._invalidate_aperture_device_buffers()
            return

        sizes = np.array([arr.size for arr in owner.Q_inds], dtype=np.int64)
        offsets = np.zeros(len(sizes) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(sizes)
        total = int(offsets[-1])

        Q_inds_flat = np.zeros(total, dtype=owner.index_dtype)
        Q_cos_flat = np.zeros(total, dtype=owner.rotation_dtype)
        Q_sin_flat = np.zeros(total, dtype=owner.rotation_dtype)
        Q_val_flat = np.zeros(total, dtype=owner.rotation_dtype)

        for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
            Q_inds_flat[start:end] = owner.Q_inds[i]
            Q_cos_flat[start:end] = owner.Q_cos[i]
            Q_sin_flat[start:end] = owner.Q_sin[i]
            Q_val_flat[start:end] = owner.Q_val[i]

        owner.Q_inds_flat = Q_inds_flat
        owner.Q_cos_flat = Q_cos_flat
        owner.Q_sin_flat = Q_sin_flat
        owner.Q_val_flat = Q_val_flat
        owner.Q_offsets = offsets
        owner.Q_patch_area_flat = np.asarray(
            owner.Q_patch_area, dtype=owner.rotation_dtype
        )
        owner._invalidate_aperture_device_buffers()
