"""Gates of the footprint-wide three-point estimator (Global3PCF).

G1  multipoles = brute-force triplet sums with independent geometry, every
    component (shear Gamma_0..3, scalar zeta, mixed spin-0/spin-2 with
    conjugated legs), numerators and normalisations, <= 1e-12.
G2  invariance under the tiling and the centre chunking.
G3  input forms: row space == full sky (bitwise); flip_g1 == negated g1.
G4  pair files round-trip bitwise and refuse a different estimator.
G5  opening-angle binning: the Fourier coefficients and the convergence of
    the binned estimate to brute-force angle-binned sums.
G6  the GPU launch wrapper + numpy twin of gpu_3pcf_multipoles == CPU.
G7  one shear convention for every estimator: a field that is purely
    tangential about one pixel in the two-point convention (Global2PCF.kg
    gamma_t = 1) projects to f~ = 1 at every outer vertex of the 3PCF.
"""

import os
import shutil
import tempfile
import unittest
import warnings

import h5py
import healpy as hp
import numpy as np
import pytest

from pixpoint import Component, Global2PCF, Global3PCF, ThreePointResult
from pixpoint.backend.threepoint import build_cupy_3pcf_multipoles_kernel

from .cuda_emulation import LAUNCH_LOG, EmulatedCupyModule
from .threepoint_reference import (
    _frame,
    brute_force,
    position_angle,
    position_angle_east,
)

NSIDE = 16
N_MAX = 3


def _setup():
    npix = hp.nside2npix(NSIDE)
    disc = hp.query_disc(
        NSIDE, hp.ang2vec(np.radians(70), np.radians(40)), np.radians(16)
    )
    mask = np.zeros(npix, bool)
    mask[disc] = True
    rng = np.random.default_rng(3)
    g = rng.normal(size=(2, 2, npix))
    w = rng.uniform(0.5, 1.5, size=(2, npix))
    d = rng.normal(size=(2, npix))
    return mask, g, w, d


def _estimator(mask, **kw):
    kw.setdefault("tile_nside", 2)
    kw.setdefault("n_max", N_MAX)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = Global3PCF(
            NSIDE, mask=mask, nbins=3, theta_min=240, theta_max=900, device="cpu", **kw
        )
    est.preprocess()
    return est


def _rel(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


class TestBruteForce(unittest.TestCase):
    """G1"""

    @classmethod
    def setUpClass(cls):
        cls.mask, cls.g, cls.w, cls.d = _setup()
        cls.pix = np.flatnonzero(cls.mask)
        cls.est = _estimator(cls.mask, centre_chunk=17)

    def _check(self, res, fields):
        comps = [(c.label, c.fields, c.conj) for c in res.components]
        num, norm = brute_force(
            NSIDE, self.pix, fields, comps, self.est.binedges, N_MAX
        )
        for c in res.components:
            with self.subTest(component=c.label):
                self.assertLess(_rel(res.num[c.label], num[c.label]), 1e-12)
                self.assertLess(_rel(res.norm[c.label], norm[c.label]), 1e-12)

    def test_shear(self):
        res = self.est.ggg(self.g, self.w)
        self.assertEqual(
            [c.label for c in res.components], ["gamma0", "gamma1", "gamma2", "gamma3"]
        )
        self.assertEqual(res.num["gamma0"].shape, (2 * N_MAX + 1, 2, 2, 2, 3, 3))
        self._check(res, {"g": (self.g[:, :, self.pix], self.w[:, self.pix], 2)})

    def test_density(self):
        res = self.est.kkk(self.d, self.w)
        self._check(res, {"k": (self.d[:, self.pix], self.w[:, self.pix], 0)})

    def test_mixed_fields(self):
        comps = [
            Component("dgg", ("d", "g", "g")),
            Component("g*dd", ("g", "d", "d"), (True, False, False)),
            Component("dgg*", ("d", "g", "g"), (False, False, True)),
            Component("gg*d", ("g", "g", "d"), (False, True, False)),
        ]
        w2 = self.w[::-1].copy()  # different weights per field
        res = self.est.measure({"d": (self.d, self.w, 0), "g": (self.g, w2, 2)}, comps)
        self._check(
            res,
            {
                "d": (self.d[:, self.pix], self.w[:, self.pix], 0),
                "g": (self.g[:, :, self.pix], w2[:, self.pix], 2),
            },
        )

    def test_leg_swap_twins(self):
        """Components that are each other's leg swap are relabelled, not
        computed (Gamma'_n = Gamma_{sigma1 - n} with legs exchanged): every
        centre type -- spin 0 (sigma1 = 0), shear (2), conjugated shear (-2)
        -- and mixed or conjugated legs, against the brute-force sums."""
        comps = [
            Component("d|gd", ("d", "g", "d")),
            Component("d|dg", ("d", "d", "g")),  # twin of d|gd
            Component("g|g*d", ("g", "g", "d"), (False, True, False)),
            Component("g|dg*", ("g", "d", "g"), (False, False, True)),  # twin
            Component("g*|gg*", ("g", "g", "g"), (True, False, True)),
            Component("g*|g*g", ("g", "g", "g"), (True, True, False)),  # twin
            Component("g*|dd", ("g", "d", "d"), (True, False, False)),  # self
        ]
        jobs = [
            (
                c.label,
                f"{c.fields[0]}|{int(c.conj[0])}",
                c.fields[1],
                c.fields[2],
                c.conj[1],
                c.conj[2],
                0,
            )
            for c in comps
        ]
        self.assertEqual(set(Global3PCF._swap_twins(jobs)), {"d|dg", "g|dg*", "g*|g*g"})
        w2 = self.w[::-1].copy()
        res = self.est.measure({"d": (self.d, self.w, 0), "g": (self.g, w2, 2)}, comps)
        self._check(
            res,
            {
                "d": (self.d[:, self.pix], self.w[:, self.pix], 0),
                "g": (self.g[:, :, self.pix], w2[:, self.pix], 2),
            },
        )

    def test_kgg_and_kkg(self):
        w2 = self.w[::-1].copy()
        fields = {
            "k": (self.d[:, self.pix], self.w[:, self.pix], 0),
            "g": (self.g[:, :, self.pix], w2[:, self.pix], 2),
        }
        self._check(self.est.kgg(self.d, self.g, self.w, w2), fields)
        self._check(self.est.kkg(self.d, self.g, self.w, w2), fields)

    def test_position_angle_convention(self):
        """The pair finder's full angles equal the tangent-frame angles."""
        est = self.est
        P, Ee, Nn = _frame(NSIDE, est.map_inds)
        for c in range(0, est.centre_rows.size, 7):
            i = int(est.centre_rows[c])
            lo, hi = (
                est.pair_offsets[c * est.nbins],
                est.pair_offsets[(c + 1) * est.nbins],
            )
            for p in range(lo, hi):
                j = int(est.nbr_rows[p])
                ref_c = position_angle(P[i], Ee[i], Nn[i], P[j])
                ref_n = position_angle(P[j], Ee[j], Nn[j], P[i])
                self.assertAlmostEqual(
                    np.angle(np.exp(1j * (est.phi_c[p] - ref_c))), 0.0, places=10
                )
                self.assertAlmostEqual(
                    np.angle(np.exp(1j * (est.phi_n[p] - ref_n))), 0.0, places=10
                )


class TestInvariance(unittest.TestCase):
    """G2 + G3"""

    @classmethod
    def setUpClass(cls):
        cls.mask, cls.g, cls.w, cls.d = _setup()
        cls.ref = _estimator(cls.mask, tile_nside=1, centre_chunk=4096).ggg(
            cls.g, cls.w
        )

    def test_tiles_and_chunks(self):
        for tile_nside, chunk in ((2, 5), (4, 1000), (8, 33)):
            with self.subTest(tile_nside=tile_nside, chunk=chunk):
                est = _estimator(self.mask, tile_nside=tile_nside, centre_chunk=chunk)
                res = est.ggg(self.g, self.w)
                for label in res.num:
                    self.assertLess(_rel(res.num[label], self.ref.num[label]), 1e-13)
                    self.assertLess(_rel(res.norm[label], self.ref.norm[label]), 1e-13)

    def test_row_space_input(self):
        est = _estimator(self.mask)
        full = est.ggg(self.g, self.w)
        rows = est.ggg(est.to_row_space(self.g), est.to_row_space(self.w))
        for label in full.num:
            np.testing.assert_array_equal(full.num[label], rows.num[label])

    def test_flip_g1(self):
        est = _estimator(self.mask)
        flipped = est.ggg(self.g, self.w, flip_g1=True)
        g = self.g.copy()
        g[:, 0] *= -1
        ref = est.ggg(g, self.w)
        for label in ref.num:
            np.testing.assert_array_equal(flipped.num[label], ref.num[label])

    def test_norm_cache_follows_weights(self):
        est = _estimator(self.mask)
        a = est.ggg(self.g, self.w)
        b = est.ggg(self.g, self.w * 2.0)
        np.testing.assert_allclose(b.norm["gamma0"], 8.0 * a.norm["gamma0"], rtol=1e-13)


class TestPairFiles(unittest.TestCase):
    """G4"""

    def test_round_trip(self):
        import os
        import tempfile

        mask, g, w, _ = _setup()
        est = _estimator(mask)
        ref = est.ggg(g, w)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "p3.h5")
            est.save_pairs(path)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                other = Global3PCF(
                    NSIDE,
                    mask=mask,
                    nbins=3,
                    theta_min=240,
                    theta_max=900,
                    n_max=N_MAX,
                    tile_nside=2,
                    device="cpu",
                )
            other.load_pairs(path)
            res = other.ggg(g, w)
            for label in ref.num:
                np.testing.assert_array_equal(res.num[label], ref.num[label])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                wrong = Global3PCF(
                    NSIDE,
                    mask=mask,
                    nbins=4,
                    theta_min=240,
                    theta_max=900,
                    tile_nside=2,
                    device="cpu",
                )
            with self.assertRaises(ValueError):
                wrong.load_pairs(path)

    def test_refuses_a_different_estimator(self):
        """The checks the round trip does not reach, each on its own."""
        mask, _, _, _ = _setup()
        est = _estimator(mask)

        def estimator(m=mask, theta_max=900):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return Global3PCF(
                    NSIDE,
                    mask=m,
                    nbins=3,
                    theta_min=240,
                    theta_max=theta_max,
                    n_max=N_MAX,
                    tile_nside=2,
                    device="cpu",
                )

        smaller = mask.copy()
        smaller[np.flatnonzero(mask)[0]] = False
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "p3.h5")
            est.save_pairs(path)
            with self.assertRaisesRegex(ValueError, "angular range differs"):
                estimator(theta_max=890).load_pairs(path)
            with self.assertRaisesRegex(ValueError, r"the mask \(row space\) differs"):
                estimator(m=smaller).load_pairs(path)
            newer = os.path.join(tmp, "newer.h5")
            shutil.copy(path, newer)
            with h5py.File(newer, "a") as fp:
                fp.attrs["format_version"] = int(fp.attrs["format_version"]) + 1
            with self.assertRaisesRegex(ValueError, "newer Global3PCF format"):
                estimator().load_pairs(newer)


class TestBinning(unittest.TestCase):
    """G5"""

    def test_coefficients(self):
        n = np.arange(-5, 6)
        edges = np.array([-2.0, 0.3, 1.7])
        c = ThreePointResult._phi_coefficients(n, edges)
        phi = np.linspace(edges[0], edges[1], 200001)
        for i, m in enumerate(n):
            ref = np.trapezoid(np.exp(-1j * m * phi), phi) / (2 * np.pi)
            self.assertAlmostEqual(c[0, i], ref, places=9)

    def test_converges_to_binned_sums(self):
        """Synthetic triangles: the binned series approaches the direct
        angle-binned ratio as n_max grows (away from the bin edges)."""
        rng = np.random.default_rng(0)
        edges = np.linspace(-np.pi, np.pi, 5)
        centres = 0.5 * (edges[:-1] + edges[1:])
        phi_t = centres[rng.integers(0, 4, 400)] + rng.uniform(-0.6, 0.6, 400)
        vals = rng.normal(size=400) + 1j * rng.normal(size=400)
        wts = rng.uniform(0.5, 1.5, size=400)
        k = np.digitize(phi_t, edges) - 1
        direct = np.array(
            [np.sum(vals[k == i]) / np.sum(wts[k == i]) for i in range(4)]
        )
        errs = []
        for n_max in (20, 80, 320):
            n = np.arange(-n_max, n_max + 1)
            num = np.sum(vals[None] * np.exp(-1j * n[:, None] * phi_t[None]), axis=1)
            den = np.sum(wts[None] * np.exp(-1j * n[:, None] * phi_t[None]), axis=1)
            shape = (n.size, 1, 1, 1, 1, 1)
            res = ThreePointResult(
                n_max,
                np.array([1.0, 2.0]),
                (Component("x", ("a", "a", "a")),),
                {"a": 0},
                {"x": num.reshape(shape)},
                {"x": den.reshape(shape)},
            )
            errs.append(np.abs(res.binned(edges)["x"].ravel() - direct).max())
        self.assertLess(errs[2], errs[0])
        self.assertLess(errs[2], 0.02 * np.abs(direct).max())

    def test_sum_of_results(self):
        mask, g, w, _ = _setup()
        est = _estimator(mask)
        a = est.ggg(g, w)
        s = a + a
        np.testing.assert_array_equal(s.num["gamma1"], 2 * a.num["gamma1"])


class TestEmulatedGPU(unittest.TestCase):
    """G6: the real launch wrapper against the numpy twin of the kernel."""

    def test_matches_cpu(self):
        mask, g, w, d = _setup()
        for acc in ("float64", "same"):
            with self.subTest(accumulation_precision=acc):
                est = _estimator(
                    mask,
                    map_precision="float32",
                    rotation_precision="float32",
                    accumulation_precision=acc,
                )
                cpu = est.ggg(g, w)
                cpu_d = est.kkk(d, w)
                be = est.backend
                saved = (be.name, be.kernel_3pcf_multipoles, be.to_device, be.to_numpy)
                be.name = "cupy"
                be.kernel_3pcf_multipoles = build_cupy_3pcf_multipoles_kernel(
                    EmulatedCupyModule
                )
                be.to_device = lambda a, stream=None: np.asarray(a)
                be.to_numpy = lambda a, stream=None: np.asarray(a)
                est._norm_cache.clear()
                LAUNCH_LOG.clear()
                try:
                    gpu = est.ggg(g, w)
                    gpu_d = est.kkk(d, w)
                finally:
                    be.name, be.kernel_3pcf_multipoles, be.to_device, be.to_numpy = (
                        saved
                    )
                self.assertIn("gpu_3pcf_multipoles", LAUNCH_LOG)
                tol = 1e-12 if acc == "float64" else 1e-5
                for label in cpu.num:
                    self.assertLess(_rel(gpu.num[label], cpu.num[label]), tol)
                    self.assertLess(_rel(gpu.norm[label], cpu.norm[label]), tol)
                self.assertLess(_rel(gpu_d.num["zeta"], cpu_d.num["zeta"]), tol)


@pytest.mark.gpu
class TestRealGPU(unittest.TestCase):
    def test_gpu_matches_cpu(self):
        mask, g, w, d = _setup()
        for mp, acc, tol in (
            ("float64", "float64", 1e-12),
            ("float32", "float64", 1e-5),
            ("float32", "same", 1e-4),
        ):
            with self.subTest(map_precision=mp, accumulation_precision=acc):
                kw = dict(
                    map_precision=mp, rotation_precision=mp, accumulation_precision=acc
                )
                cpu = _estimator(mask, **kw)
                gpu = Global3PCF(
                    NSIDE,
                    mask=mask,
                    nbins=3,
                    theta_min=240,
                    theta_max=900,
                    n_max=N_MAX,
                    tile_nside=2,
                    device="gpu",
                    **kw,
                )
                gpu.preprocess()
                for fn, args in (("ggg", (g, w)), ("kkk", (d, w))):
                    a = getattr(cpu, fn)(*args)
                    b = getattr(gpu, fn)(*args)
                    for label in a.num:
                        self.assertLess(_rel(b.num[label], a.num[label]), tol)
                        self.assertLess(_rel(b.norm[label], a.norm[label]), tol)


class TestInputs(unittest.TestCase):
    """Defaults and input checks of the constructor and of measure()."""

    def _ggg(self, est, g, w):
        return est.measure({"g": (g, w, 2)}, [Component("x", ("g", "g", "g"))])

    def test_full_sky_default_mask_and_tiles(self):
        nside = 8
        npix = hp.nside2npix(nside)
        rng = np.random.default_rng(5)
        g = rng.normal(size=(1, 2, npix))
        w = rng.uniform(0.5, 1.5, size=(1, npix))
        kw = dict(nbins=3, theta_min=240, theta_max=900, n_max=2, device="cpu")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            default = Global3PCF(nside, **kw)
        # The documented rule: the smallest tiles whose side is still at
        # least theta_max, i.e. one level finer would be too small.
        theta_max = np.radians(900 / 60)
        tile = default.tile_nside
        self.assertGreaterEqual(hp.nside2resol(tile), theta_max)
        self.assertTrue(tile * 2 > nside or hp.nside2resol(tile * 2) < theta_max)
        np.testing.assert_array_equal(default.map_inds, np.arange(npix))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            explicit = Global3PCF(
                nside, mask=np.ones(npix, bool), tile_nside=tile, **kw
            )
        default.preprocess()
        explicit.preprocess()
        a, b = self._ggg(default, g, w), self._ggg(explicit, g, w)
        np.testing.assert_array_equal(a.num["x"], b.num["x"])
        np.testing.assert_array_equal(a.norm["x"], b.norm["x"])
        self.assertTrue(np.any(a.norm["x"] != 0))

    def test_constructor_validation(self):
        npix = hp.nside2npix(NSIDE)
        base = dict(nbins=3, theta_min=240, theta_max=900, tile_nside=2, device="cpu")
        cases = [
            (dict(nbins=0), "nbins must be positive"),
            (dict(theta_min=900, theta_max=240), "theta_min must be less"),
            (dict(n_max=-1), "n_max must be >= 0"),
            (dict(accumulation_precision="float32"), "accumulation_precision"),
            (dict(pair_search_precision="float16"), "pair_search_precision"),
            (dict(mask=np.ones(npix - 1, bool)), "mask length must match nside"),
        ]
        for change, message in cases:
            with self.subTest(**{k: str(v)[:20] for k, v in change.items()}):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    with self.assertRaisesRegex(ValueError, message):
                        Global3PCF(NSIDE, **{**base, **change})

    def test_measure_input_validation(self):
        mask, g, w, d = _setup()
        est = _estimator(mask)
        x = [Component("x", ("g", "g", "g"))]
        cases = [
            ({"g": (g, w, 1)}, x, "spin must be 0 or 2"),
            ({"g": (g, w[:1], 2)}, x, "weights of 'g' must be"),
            ({"g": (g[:, 0], w, 2)}, x, "spin-2 field 'g' must be"),
            ({"d": (g, w, 0)}, [Component("x", ("d", "d", "d"))], "spin-0 field 'd'"),
            ({"g": (g[..., :-1], w, 2)}, x, "map arrays must have npix"),
            ({"g": (g, w, 2)}, [Component("x", ("g", "h", "g"))], "unknown field 'h'"),
        ]
        for fields, components, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    est.measure(fields, components)

    def test_pair_file_checks(self):
        mask, _g, _w, _d = _setup()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est = Global3PCF(
                NSIDE,
                mask=mask,
                nbins=3,
                theta_min=240,
                theta_max=900,
                tile_nside=2,
                device="cpu",
            )
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "no pair geometry"):
                est.save_pairs(os.path.join(tmp, "none.h5"))
            path = os.path.join(tmp, "two_point.h5")
            with h5py.File(path, "w") as fp:
                fp.attrs["kind"] = "pixpoint.Global2PCF"
                fp.attrs["format_version"] = 1
            with self.assertRaisesRegex(ValueError, "is not a Global3PCF pair file"):
                est.load_pairs(path)


class TestSameConventionAsTwoPoint(unittest.TestCase):
    """G7"""

    def test_tangential_field(self):
        mask, _, _, _ = _setup()
        pix = np.flatnonzero(mask)
        npix = mask.size
        c = int(hp.ang2pix(NSIDE, np.radians(70), np.radians(40)))
        P, Ee, Nn = _frame(NSIDE, pix)
        ic = int(np.flatnonzero(pix == c)[0])
        # gamma_t + i gamma_x = -gamma e^{2i varphi} (varphi from east, at the
        # pixel, towards the centre) = 1 for gamma = -e^{-2i varphi}
        vphi = np.array(
            [position_angle_east(P[j], Ee[j], Nn[j], P[ic]) for j in range(pix.size)]
        )
        gam = -np.exp(-2j * vphi)
        g = np.zeros((1, 2, npix))
        g[0, 0, pix], g[0, 1, pix] = gam.real, gam.imag
        w_g = mask[None].astype(float)
        delta = np.zeros((1, npix))
        delta[0, c] = 1.0
        w_k = np.zeros((1, npix))
        w_k[0, c] = 1.0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g2 = Global2PCF(
                NSIDE,
                mask=mask,
                nbins=3,
                theta_min=240,
                theta_max=900,
                device="cpu",
                map_precision="float64",
                rotation_precision="float64",
            )
        g2.preprocess()
        gt = np.asarray(g2.kg(delta, g, w_k, w_g, return_device=False).xi)[0]
        np.testing.assert_allclose(gt, 1.0, rtol=0, atol=1e-12)

        est = _estimator(mask)
        res = est.kgg(delta, g, w_k, w_g)
        for comp in res.components:
            num = np.asarray(res.num[comp.label])
            norm = np.asarray(res.norm[comp.label])
            self.assertGreater(np.abs(norm).max(), 0)
            # every outer shear projects to exactly 1: num == norm for all n
            self.assertLess(_rel(num, norm), 1e-12, comp.label)
