import warnings
from typing import TYPE_CHECKING, Optional

import h5py
import healpy as hp
import numpy as np

from .pair_geometry import COINCIDENT
from .treecode import TreecodeGeometry, assign_levels

if TYPE_CHECKING:
    from .correlations import Integrated3PCF


class PairIOHandler:
    """HDF5 persistence for precomputed pair geometry.

    Format version 2 (written by :meth:`save_pairs`) stores consolidated
    flat datasets with per-patch offset arrays, so loading is a handful
    of bulk reads instead of ~8 small datasets per patch.  It is the
    oldest version this PixPoint reads; version 1 (one HDF5 group per
    patch) was dropped in 6.0.

    Format version 3 is written only when virtual rows exist (static
    treecode and/or a coarse aperture level).  Its index datasets use
    *different names* (``tc_pair_inds``, ``tc_Q_inds``): PixPoint <= 4.20
    accepts any ``format_version >= 2`` and would otherwise read virtual-row
    ids as pixel ids (out-of-bounds gathers on the GPU); with the new names
    old readers fail with a ``KeyError`` instead.  Full-resolution files are
    still written as version 2 and stay readable by old versions.

    Format version 4 is written only for ``pack_host_pairs=True``: the pair
    payload is the quantised 8 B/pair form (``packed_pairs`` plus the
    per-(patch, level) row blocks in ``packed_block_ids``) instead of the
    exact indices and rotation factors.  Such a file defines a slightly
    different estimator, so it gets its own version rather than sneaking
    past a reader that expects exact geometry.

    Format version 5 (8.0) is written when the pairs carry the moment
    geometry of ``cell_moments`` (a treecode with coarse levels): the full
    position angles ``pair_phi`` ``(2, n_coarse)`` and the inverse
    separation ``pair_inv_d`` of the coarse-level pairs (a contiguous tail
    of every patch's pair list; ``coarse_pair_offsets`` per patch) and the
    ``cell_moments`` attribute.  A reader asked for moments refuses a file
    without them instead of guessing.
    """

    FORMAT_VERSION = 5
    MIN_FORMAT_VERSION = 2
    MOMENT_FORMAT_VERSION = 5
    PACKED_FORMAT_VERSION = 4
    TREECODE_FORMAT_VERSION = 3
    FULL_RESOLUTION_FORMAT_VERSION = 2

    @staticmethod
    def save_pairs(owner: "Integrated3PCF", filepath: str) -> None:
        packed = getattr(owner, "packed_pairs", None) is not None
        if owner.bins is None or (
            not packed and (owner.pair_inds is None or owner.pair_exp2phi is None)
        ):
            # Not a warning: the job would otherwise exit 0 with no file,
            # after hours of pair finding, and the warning is invisible under
            # -W ignore or a filtered log.
            raise RuntimeError(
                "Cannot save pairs because host pair arrays were released "
                "(release_host_pairs=True). Recompute or reload the pairs "
                "before calling save_pairs(), or preprocess without "
                "release_host_pairs."
            )

        n_patches = owner.n_patches
        assert owner.bins is not None
        if packed:
            assert owner.packed_pairs is not None
            pair_counts = np.array(
                [owner.packed_pairs[i].shape[0] for i in range(n_patches)],
                dtype=np.int64,
            )
        else:
            assert owner.pair_inds is not None and owner.pair_exp2phi is not None
            pair_counts = np.array(
                [owner.pair_inds[i].shape[1] for i in range(n_patches)], dtype=np.int64
            )
        pair_offsets = np.zeros(n_patches + 1, dtype=np.int64)
        pair_offsets[1:] = np.cumsum(pair_counts)
        total_pairs = int(pair_offsets[-1])

        q_counts = np.array(
            [np.asarray(owner.Q_inds[i]).size for i in range(n_patches)],
            dtype=np.int64,
        )
        q_offsets = np.zeros(n_patches + 1, dtype=np.int64)
        q_offsets[1:] = np.cumsum(q_counts)
        total_q = int(q_offsets[-1])

        treecode = getattr(owner, "_treecode", None)
        virtual_rows = treecode is not None or owner.aperture_nside is not None
        # Written down rather than inferred twice: the reader used to derive
        # this from a different set of dataset names, which disagreed for a
        # packed file with aperture_nside but no treecode (it has tc_Q_inds
        # and no tc_pair_inds, so the reader looked for Q_inds and raised).
        pair_name = "tc_pair_inds" if virtual_rows else "pair_inds"
        q_name = "tc_Q_inds" if virtual_rows else "Q_inds"

        moments = treecode is not None and (
            (owner.packed_inv_d is not None)
            if packed
            else (owner.pair_phi is not None and owner.pair_inv_d is not None)
        )
        if moments:
            version = PairIOHandler.MOMENT_FORMAT_VERSION
        elif packed:
            version = PairIOHandler.PACKED_FORMAT_VERSION
        elif virtual_rows:
            version = PairIOHandler.TREECODE_FORMAT_VERSION
        else:
            version = PairIOHandler.FULL_RESOLUTION_FORMAT_VERSION

        with h5py.File(filepath, "w") as fp:
            fp.attrs["format_version"] = version
            fp.attrs["packed_pairs"] = bool(packed)
            fp.attrs["virtual_rows"] = bool(virtual_rows)
            # Provenance of the estimator (ignored by old readers).
            if owner.resolution_factor is not None:
                fp.attrs["resolution_factor"] = float(owner.resolution_factor)
            if moments:
                fp.attrs["cell_moments"] = str(owner.cell_moments)
            fp.attrs["aperture_nside"] = int(owner.aperture_nside or owner.nside)
            # 8.2.1: the aperture filter is evaluated about the patch centre
            # ("pixel": about the centre of the pixel that contains it, the
            # geometry of every file without this attribute).
            fp.attrs["aperture_centre"] = (
                "pixel" if getattr(owner, "_legacy_aperture_centre", False) else "exact"
            )
            fp.create_dataset(
                "level_nside", data=np.asarray(owner.level_nside, dtype=np.int64)
            )
            if treecode is not None:
                gp = fp.create_group("treecode")
                gp.attrs["base_nside"] = int(treecode.base_nside)
                gp.attrs["n_aperture_cells"] = int(owner.n_aperture_cells)
                gp.create_dataset(
                    "coarse_nsides",
                    data=np.asarray(treecode.coarse_nsides, dtype=np.int64),
                )
                gp.create_dataset("cell_offsets", data=treecode.cell_offsets)
                for level in range(treecode.n_levels):
                    gp.create_dataset(
                        f"child_indptr_{level}", data=treecode.child_indptr[level]
                    )
                    gp.create_dataset(
                        f"child_indices_{level}", data=treecode.child_indices[level]
                    )
                    gp.create_dataset(f"cell_ra_{level}", data=treecode.cell_ra[level])
                    gp.create_dataset(
                        f"cell_dec_{level}", data=treecode.cell_dec[level]
                    )
            fp.attrs["nside"] = owner.nside
            fp.attrs["nbins"] = owner.nbins
            fp.attrs["theta_min"] = owner.theta_min
            fp.attrs["theta_max"] = owner.theta_max
            fp.attrs["patch_size"] = owner.patch_size
            fp.attrs["theta_Q"] = owner.theta_Q
            fp.attrs["n_patches"] = n_patches
            fp.create_dataset("map_inds", data=owner.map_inds)
            fp.create_dataset("phi_center", data=owner.phi_center)
            fp.create_dataset("theta_center", data=owner.theta_center)

            fp.create_dataset("pair_offsets", data=pair_offsets)
            fp.create_dataset("q_offsets", data=q_offsets)

            bins_arr = np.zeros((n_patches, owner.nbins), dtype=owner.index_dtype)
            for i in range(n_patches):
                bins_arr[i] = owner.bins[i]
            fp.create_dataset("bins", data=bins_arr)

            if packed:
                PairIOHandler._save_packed_pairs(owner, fp, pair_offsets, total_pairs)
                if moments:
                    PairIOHandler._save_packed_moments(owner, fp)
            else:
                assert owner.pair_inds is not None and owner.pair_exp2phi is not None
                d_inds = fp.create_dataset(
                    pair_name, shape=(2, total_pairs), dtype=owner.pair_inds[0].dtype
                )
                d_exp = fp.create_dataset(
                    "pair_exp2phi",
                    shape=(2, total_pairs),
                    dtype=owner.pair_exp2phi[0].dtype,
                )
                for i in range(n_patches):
                    start, stop = pair_offsets[i], pair_offsets[i + 1]
                    if stop > start:
                        d_inds[:, start:stop] = owner.pair_inds[i]
                        d_exp[:, start:stop] = owner.pair_exp2phi[i]
                if moments:
                    PairIOHandler._save_moment_pairs(owner, fp)

            q_inds_dtype = (
                np.asarray(owner.Q_inds[0]).dtype if n_patches else owner.index_dtype
            )
            q_val_dtype = (
                np.asarray(owner.Q_val[0]).dtype if n_patches else owner.rotation_dtype
            )
            d_qi = fp.create_dataset(q_name, shape=(total_q,), dtype=q_inds_dtype)
            d_qc = fp.create_dataset("Q_cos", shape=(total_q,), dtype=q_val_dtype)
            d_qs = fp.create_dataset("Q_sin", shape=(total_q,), dtype=q_val_dtype)
            d_qv = fp.create_dataset("Q_val", shape=(total_q,), dtype=q_val_dtype)
            for i in range(n_patches):
                start, stop = q_offsets[i], q_offsets[i + 1]
                if stop > start:
                    d_qi[start:stop] = owner.Q_inds[i]
                    d_qc[start:stop] = owner.Q_cos[i]
                    d_qs[start:stop] = owner.Q_sin[i]
                    d_qv[start:stop] = owner.Q_val[i]

            fp.create_dataset(
                "Q_patch_area",
                data=np.asarray(owner.Q_patch_area, dtype=owner.rotation_dtype),
            )

    @staticmethod
    def _save_moment_pairs(owner: "Integrated3PCF", fp: "h5py.File") -> None:
        """The coarse-level pairs' angles and inverse separations (format 5)."""
        assert owner.pair_phi is not None and owner.pair_inv_d is not None
        counts = np.array([p.shape[1] for p in owner.pair_phi], dtype=np.int64)
        offsets = np.zeros(owner.n_patches + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(counts)
        total = int(offsets[-1])
        dtype = owner.rotation_dtype
        d_phi = fp.create_dataset("pair_phi", shape=(2, total), dtype=dtype)
        d_inv = fp.create_dataset("pair_inv_d", shape=(total,), dtype=dtype)
        for i in range(owner.n_patches):
            a, b = int(offsets[i]), int(offsets[i + 1])
            if b > a:
                d_phi[:, a:b] = owner.pair_phi[i]
                d_inv[a:b] = owner.pair_inv_d[i]
        fp.create_dataset("coarse_pair_offsets", data=offsets)

    @staticmethod
    def _save_packed_moments(owner: "Integrated3PCF", fp: "h5py.File") -> None:
        """The coarse pairs' separation codes of a packed payload (their angle
        codes are inside ``packed_pairs``)."""
        assert owner.packed_inv_d is not None
        counts = np.array([c.size for c in owner.packed_inv_d], dtype=np.int64)
        offsets = np.zeros(owner.n_patches + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(counts)
        d = fp.create_dataset(
            "packed_inv_d", shape=(int(offsets[-1]),), dtype=np.uint16
        )
        for i in range(owner.n_patches):
            a, b = int(offsets[i]), int(offsets[i + 1])
            if b > a:
                d[a:b] = owner.packed_inv_d[i]
        fp.create_dataset("coarse_pair_offsets", data=offsets)

    @staticmethod
    def _save_packed_pairs(
        owner: "Integrated3PCF",
        fp: "h5py.File",
        pair_offsets: np.ndarray,
        total_pairs: int,
    ) -> None:
        """Write the ``pack_host_pairs`` payload (format version 4).

        The row blocks hold *global* ids, exactly as in memory, so a packed
        file stays independent of the row space and can be sliced by patch
        like any other.
        """
        n_patches = owner.n_patches
        assert owner.packed_pairs is not None
        assert owner.packed_block_ids is not None
        assert owner.packed_block_sizes is not None
        if n_patches:
            block_sizes = np.stack(
                [np.asarray(s, dtype=np.int64) for s in owner.packed_block_sizes]
            )
        else:
            block_sizes = np.zeros((0, 0), dtype=np.int64)
        block_offsets = np.zeros(n_patches + 1, dtype=np.int64)
        block_offsets[1:] = np.cumsum(block_sizes.sum(axis=1))

        d_packed = fp.create_dataset(
            "packed_pairs", shape=(total_pairs, 4), dtype=np.uint16
        )
        d_blocks = fp.create_dataset(
            "packed_block_ids",
            shape=(int(block_offsets[-1]),),
            dtype=owner.index_dtype,
        )
        for i in range(n_patches):
            start, stop = int(pair_offsets[i]), int(pair_offsets[i + 1])
            if stop > start:
                d_packed[start:stop] = owner.packed_pairs[i]
            bstart, bstop = int(block_offsets[i]), int(block_offsets[i + 1])
            if bstop > bstart:
                d_blocks[bstart:bstop] = owner.packed_block_ids[i]
        fp.create_dataset("packed_block_sizes", data=block_sizes)
        fp.create_dataset("packed_block_offsets", data=block_offsets)

    @staticmethod
    def load_pairs(
        owner: "Integrated3PCF",
        filepath: str,
        start_ind: int = 0,
        stop_ind: Optional[int] = None,
        release_host_pairs: bool = False,
    ) -> None:
        owner._invalidate_prepared_state()
        # the file decides which representation the instance holds
        owner.packed_pairs = None
        owner.packed_block_ids = None
        owner.packed_block_sizes = None
        owner.packed_inv_d = None

        with h5py.File(filepath, "r") as fp:
            version = int(fp.attrs.get("format_version", 1))
            if version > PairIOHandler.FORMAT_VERSION:
                raise ValueError(
                    f"{filepath} has pair-file format version {version}; this "
                    f"PixPoint reads versions <= {PairIOHandler.FORMAT_VERSION}. "
                    "Update PixPoint."
                )
            if version < PairIOHandler.MIN_FORMAT_VERSION:
                raise ValueError(
                    f"{filepath} has pair-file format version {version} (one "
                    "HDF5 group per patch), which PixPoint dropped in 6.0. "
                    "Recompute the pairs, or convert the file with PixPoint "
                    "5.x (load_pairs followed by save_pairs)."
                )
            if stop_ind is None:
                stop_ind = fp.attrs["n_patches"]
            owner.nside = fp.attrs["nside"]
            owner.nbins = fp.attrs["nbins"]
            owner.theta_min = fp.attrs["theta_min"]
            owner.theta_max = fp.attrs["theta_max"]
            owner.binedges = np.geomspace(
                owner.theta_min, owner.theta_max, owner.nbins + 1
            )
            owner.bincenters = (
                np.sqrt(owner.binedges[1:] * owner.binedges[:-1]) * 60 * 180 / np.pi
            )
            owner.patch_size = fp.attrs["patch_size"]
            owner.theta_Q = fp.attrs["theta_Q"]
            owner.n_patches = stop_ind - start_ind
            owner.map_inds = fp["map_inds"][:].astype(owner.index_dtype, copy=False)
            owner.map_mask = np.zeros(hp.nside2npix(owner.nside), dtype=bool)
            owner.map_mask[owner.map_inds] = True
            owner.phi_center = fp["phi_center"][start_ind:stop_ind]
            owner.theta_center = fp["theta_center"][start_ind:stop_ind]
            aperture_centre = fp.attrs.get("aperture_centre", "pixel")
            if isinstance(aperture_centre, bytes):
                aperture_centre = aperture_centre.decode()
            owner._legacy_aperture_centre = str(aperture_centre) != "exact"

            PairIOHandler._load_resolution(owner, fp, filepath)
            PairIOHandler._load_pairs_v2(owner, fp, start_ind, stop_ind)
        PairIOHandler._warn_legacy_aperture_centre(owner, filepath)
        owner.prepare(release_host_pairs=release_host_pairs)

    @staticmethod
    def _warn_legacy_aperture_centre(owner: "Integrated3PCF", filepath: str) -> None:
        """Apertures of PixPoint <= 8.2.0 are centred on the pixel (at the
        aperture level) that contains the patch centre: say so when that is
        not the patch centre itself."""
        if not owner._legacy_aperture_centre or not owner.n_patches:
            return
        nside_ap = int(owner.aperture_nside or owner.nside)
        theta = np.asarray(owner.theta_center, dtype=np.float64)
        phi = np.asarray(owner.phi_center, dtype=np.float64)
        vec = np.asarray(hp.ang2vec(theta, phi)).reshape(-1, 3)
        pix = np.asarray(
            hp.pix2vec(nside_ap, hp.ang2pix(nside_ap, theta, phi))
        ).reshape(3, -1)
        offset = float(np.max(np.linalg.norm(vec - pix.T, axis=1)))
        if offset <= COINCIDENT:
            return
        warnings.warn(
            f"{filepath} was written by PixPoint <= 8.2.0: its aperture filter "
            f"is centred on the Nside-{nside_ap} pixel that contains each patch "
            f"centre, up to {np.degrees(offset) * 60:.2f} arcmin from the centre. "
            "The measurement keeps that geometry; find_aperture_pairs() rebuilds "
            "the apertures about the patch centres.",
            UserWarning,
            stacklevel=3,
        )

    @staticmethod
    def _load_resolution(
        owner: "Integrated3PCF", fp: "h5py.File", filepath: str
    ) -> None:
        """Adopt the estimator definition stored in the file.

        The file is authoritative for the geometry (as for nside, bins, ...).
        An *explicitly requested* resolution that contradicts the file is an
        error; silently measuring a different estimator than asked for is
        not acceptable.
        """
        file_k = fp.attrs.get("resolution_factor", None)
        file_k = None if file_k is None else float(file_k)
        file_ap_nside = int(fp.attrs.get("aperture_nside", owner.nside))
        file_ap = None if file_ap_nside == int(owner.nside) else file_ap_nside
        if "level_nside" in fp:
            file_levels = fp["level_nside"][:].astype(np.int64)
        else:
            file_levels = assign_levels(owner.binedges, owner.nside, None)

        asked_k, asked_ap = owner.resolution_factor, owner.aperture_nside
        asked_levels = assign_levels(owner.binedges, owner.nside, asked_k)
        if asked_k is not None and not np.array_equal(asked_levels, file_levels):
            raise ValueError(
                f"{filepath} was built with resolution_factor={file_k} "
                f"(nside per bin {file_levels.tolist()}), but this Integrated3PCF "
                f"asks for resolution_factor={asked_k} "
                f"(nside per bin {asked_levels.tolist()})."
            )
        if asked_ap is not None and asked_ap != file_ap:
            raise ValueError(
                f"{filepath} was built with aperture_nside="
                f"{file_ap or int(owner.nside)}, but this Integrated3PCF asks for "
                f"aperture_nside={asked_ap}."
            )
        if (asked_k is None and file_k is not None) or (
            asked_ap is None and file_ap is not None
        ):
            warnings.warn(
                f"{filepath} defines a static-treecode estimator "
                f"(resolution_factor={file_k}, aperture_nside="
                f"{file_ap or int(owner.nside)}); adopting it. Pass the same "
                "values to the constructor to silence this warning.",
                UserWarning,
                stacklevel=3,
            )
        owner.resolution_factor = file_k
        owner.aperture_nside = file_ap
        owner.level_nside = file_levels
        owner._treecode = None
        # bins / resolution may have changed: keep the pair finder in sync
        owner._pair_finder = owner._make_pair_finder()

    @staticmethod
    def _load_pairs_v2(
        owner: "Integrated3PCF", fp: "h5py.File", start_ind: int, stop_ind: int
    ) -> None:
        pair_offsets = fp["pair_offsets"][:]
        q_offsets = fp["q_offsets"][:]

        p0, p1 = int(pair_offsets[start_ind]), int(pair_offsets[stop_ind])
        q0, q1 = int(q_offsets[start_ind]), int(q_offsets[stop_ind])

        packed = "packed_pairs" in fp
        # The writer records this; the fallback is for files written before
        # it did, and now looks at the dataset the flag actually governs
        # (tc_Q_inds) instead of inferring it from a different one.
        if "virtual_rows" in fp.attrs:
            virtual_rows = bool(fp.attrs["virtual_rows"])
        else:
            virtual_rows = (
                "tc_pair_inds" in fp
                or "tc_Q_inds" in fp
                or (packed and "treecode" in fp)
            )
        pair_name = "tc_pair_inds" if "tc_pair_inds" in fp else "pair_inds"
        q_name = "tc_Q_inds" if virtual_rows else "Q_inds"

        # Bulk reads straight into the final flat arrays
        if packed:
            PairIOHandler._load_packed_pairs(owner, fp, start_ind, stop_ind)
        else:
            pair_inds_flat = fp[pair_name][:, p0:p1].astype(
                owner.index_dtype, copy=False
            )
            if "treecode" in fp:
                pair_inds_flat = PairIOHandler._load_treecode(
                    owner, fp["treecode"], pair_inds_flat, start_ind, stop_ind
                )
            pair_exp2phi_flat = fp["pair_exp2phi"][:, p0:p1].astype(
                owner.rotation_complex_dtype, copy=False
            )
        bins_arr = fp["bins"][start_ind:stop_ind].astype(owner.index_dtype, copy=False)

        q_inds_flat = fp[q_name][q0:q1].astype(owner.index_dtype, copy=False)
        q_cos_flat = fp["Q_cos"][q0:q1].astype(owner.rotation_dtype, copy=False)
        q_sin_flat = fp["Q_sin"][q0:q1].astype(owner.rotation_dtype, copy=False)
        q_val_flat = fp["Q_val"][q0:q1].astype(owner.rotation_dtype, copy=False)
        q_patch_area = fp["Q_patch_area"][start_ind:stop_ind].astype(
            owner.rotation_dtype, copy=False
        )

        # Moment geometry of the coarse pairs (format 5); an instance that
        # asks for moments refuses a file without them.
        owner.pair_phi = None
        owner.pair_inv_d = None
        owner.packed_inv_d = None
        has_moments = "pair_phi" in fp or "packed_inv_d" in fp
        if "packed_inv_d" in fp:
            c_off = fp["coarse_pair_offsets"][:]
            c0, c1 = int(c_off[start_ind]), int(c_off[stop_ind])
            codes_flat = fp["packed_inv_d"][c0:c1]
            owner.packed_inv_d = [
                codes_flat[int(c_off[i]) - c0 : int(c_off[i + 1]) - c0]
                for i in range(start_ind, stop_ind)
            ]
        elif has_moments:
            c_off = fp["coarse_pair_offsets"][:]
            c0, c1 = int(c_off[start_ind]), int(c_off[stop_ind])
            phi_flat = fp["pair_phi"][:, c0:c1].astype(owner.rotation_dtype, copy=False)
            inv_flat = fp["pair_inv_d"][c0:c1].astype(owner.rotation_dtype, copy=False)
            owner.pair_phi = []
            owner.pair_inv_d = []
            for i in range(start_ind, stop_ind):
                a, b = int(c_off[i]) - c0, int(c_off[i + 1]) - c0
                owner.pair_phi.append(phi_flat[:, a:b])
                owner.pair_inv_d.append(inv_flat[a:b])
        elif owner.cell_moments is not None and "treecode" in fp:
            raise ValueError(
                "this pair file carries no moment geometry (written without "
                "cell_moments, or packed); this Integrated3PCF asks for "
                f"cell_moments={owner.cell_moments!r}. Recompute the pairs, or "
                "construct with cell_moments=None."
            )

        # Per-patch host lists are zero-copy views into the flat arrays.
        if packed:
            owner.pair_inds = None
            owner.pair_exp2phi = None
        else:
            owner.pair_inds = []
            owner.pair_exp2phi = []
        owner.bins = []
        owner.Q_inds = []
        owner.Q_cos = []
        owner.Q_sin = []
        owner.Q_val = []
        owner.Q_patch_area = []
        for i in range(start_ind, stop_ind):
            ps, pe = int(pair_offsets[i]) - p0, int(pair_offsets[i + 1]) - p0
            qs, qe = int(q_offsets[i]) - q0, int(q_offsets[i + 1]) - q0
            if not packed:
                assert owner.pair_inds is not None and owner.pair_exp2phi is not None
                owner.pair_inds.append(pair_inds_flat[:, ps:pe])
                owner.pair_exp2phi.append(pair_exp2phi_flat[:, ps:pe])
            owner.bins.append(bins_arr[i - start_ind])
            owner.Q_inds.append(q_inds_flat[qs:qe])
            owner.Q_cos.append(q_cos_flat[qs:qe])
            owner.Q_sin.append(q_sin_flat[qs:qe])
            owner.Q_val.append(q_val_flat[qs:qe])
            owner.Q_patch_area.append(
                owner.rotation_dtype.type(q_patch_area[i - start_ind])
            )

        # The flat aperture arrays are already exactly what
        # _prepare_aperture_flat would build — set them directly instead of
        # re-copying from the per-patch views.
        local_q_offsets = (q_offsets[start_ind : stop_ind + 1] - q0).astype(np.int64)
        owner.Q_inds_flat = q_inds_flat
        owner.Q_cos_flat = q_cos_flat
        owner.Q_sin_flat = q_sin_flat
        owner.Q_val_flat = q_val_flat
        owner.Q_offsets = local_q_offsets
        owner.Q_patch_area_flat = np.asarray(q_patch_area, dtype=owner.rotation_dtype)
        owner._invalidate_aperture_device_buffers()

    @staticmethod
    def _load_packed_pairs(
        owner: "Integrated3PCF", fp: "h5py.File", start_ind: int, stop_ind: int
    ) -> None:
        """Read the packed payload of patches ``start_ind:stop_ind``.

        Only the row blocks carry global ids, so the treecode renumbering of
        a sliced load applies to them instead of to the pairs.
        """
        pair_offsets = fp["pair_offsets"][:]
        block_offsets = fp["packed_block_offsets"][:]
        p0, p1 = int(pair_offsets[start_ind]), int(pair_offsets[stop_ind])
        b0, b1 = int(block_offsets[start_ind]), int(block_offsets[stop_ind])

        packed_flat = fp["packed_pairs"][p0:p1]
        block_ids_flat = fp["packed_block_ids"][b0:b1].astype(
            owner.index_dtype, copy=False
        )
        block_sizes = fp["packed_block_sizes"][start_ind:stop_ind].astype(np.int64)
        if "treecode" in fp:
            block_ids_flat = PairIOHandler._load_treecode(
                owner, fp["treecode"], block_ids_flat, start_ind, stop_ind
            )

        # Deliberately not ``owner.pack_host_pairs = True``: the flag is the
        # user's request for how *future* pair finding should behave, not a
        # property of the file just read.  Setting it here made a later
        # preprocess() on the same object silently measure with uint16
        # rotations -- a different estimator.  ``owner.packed_pairs`` already
        # tells the rest of the code what this instance holds.
        owner.packed_pairs = []
        owner.packed_block_ids = []
        owner.packed_block_sizes = []
        for i in range(start_ind, stop_ind):
            ps, pe = int(pair_offsets[i]) - p0, int(pair_offsets[i + 1]) - p0
            bs, be = int(block_offsets[i]) - b0, int(block_offsets[i + 1]) - b0
            owner.packed_pairs.append(packed_flat[ps:pe])
            owner.packed_block_ids.append(block_ids_flat[bs:be])
            owner.packed_block_sizes.append(block_sizes[i - start_ind])

    @staticmethod
    def _load_treecode(
        owner: "Integrated3PCF",
        gp: "h5py.Group",
        pair_inds_flat: np.ndarray,
        start_ind: int,
        stop_ind: int,
    ) -> np.ndarray:
        """Read the coarse-cell geometry of patches ``start_ind:stop_ind`` and
        renumber the virtual-row pair ids of that slice."""
        n_levels = int(gp["coarse_nsides"].shape[0])
        full = TreecodeGeometry(
            base_nside=int(gp.attrs["base_nside"]),
            coarse_nsides=tuple(int(n) for n in gp["coarse_nsides"][:]),
            cell_offsets=gp["cell_offsets"][:].astype(np.int64),
            child_indptr=[gp[f"child_indptr_{lv}"][:] for lv in range(n_levels)],
            child_indices=[gp[f"child_indices_{lv}"][:] for lv in range(n_levels)],
            cell_ra=[gp[f"cell_ra_{lv}"][:] for lv in range(n_levels)],
            cell_dec=[gp[f"cell_dec_{lv}"][:] for lv in range(n_levels)],
        )
        n_ap = int(gp.attrs["n_aperture_cells"])
        if n_ap != owner.n_aperture_cells:
            raise ValueError(
                "The aperture level of the pair file does not match this mask "
                f"({n_ap} vs {owner.n_aperture_cells} coarse aperture pixels)."
            )
        sliced = full.slice_patches(start_ind, stop_ind)
        owner._treecode = sliced
        if start_ind == 0 and stop_ind == full.n_patches:
            return pair_inds_flat

        npix = hp.nside2npix(owner.nside)
        old_starts = full.level_starts(first=n_ap)
        new_starts = sliced.level_starts(first=n_ap)
        out = pair_inds_flat.astype(np.int64)
        virtual = out >= npix + n_ap
        a = out[virtual] - npix
        level = np.searchsorted(old_starts, a, side="right") - 1
        shift = (
            new_starts[level] - old_starts[level] - full.cell_offsets[level, start_ind]
        )
        out[virtual] = a + shift + npix
        return out.astype(owner.index_dtype, copy=False)
