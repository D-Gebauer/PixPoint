"""Patch centres are used exactly as given.

The patch disc, the aperture disc, the aperture filter and the tangential
direction of ``M_a`` all refer to the patch centre itself, at full resolution
and on a coarse aperture level (``aperture_nside``).  Up to 8.1.0 the filter
sat on the centre of the pixel that contains the patch centre (half a pixel
diagonal off for the centres of a coarser HEALPix grid, which are pixel
vertices); 8.2.0 moved the centres to that pixel centre, which left the coarse
aperture level off centre and broke the symmetry of a symmetric centre set.
"""

import os
import tempfile
import unittest
import warnings

import h5py
import healpy as hp
import numpy as np

from pixpoint import Integrated3PCF, Q_crittenden, U_crittenden

NSIDE = 128
NPIX = hp.nside2npix(NSIDE)
NSIDE_CENTRES = 8
CENTRES = np.array([100, 200, 300, 400, 500])  # NSIDE_CENTRES pixels
THETA_Q = 90.0
KW = dict(
    nbins=3,
    theta_min=30,
    theta_max=170,
    patch_size=90,
    theta_Q=THETA_Q,
    device="cpu",
    fastmath=False,
    map_precision="float64",
    rotation_precision="float64",
)


def make(theta, phi, **kw):
    corr = Integrated3PCF(NSIDE, phi, theta, **{**KW, **kw})
    corr.preprocess()
    return corr


def maps(seed=1):
    rng = np.random.default_rng(seed)
    shear = rng.normal(size=(1, 2, NPIX)) * 0.02
    kappa = rng.normal(size=(1, NPIX))
    weights = rng.uniform(0.5, 2.0, size=(1, NPIX))
    return shear, kappa, weights


def direct_apertures(nside, theta_c, phi_c, shear, kappa, weights):
    """``M_a`` (healpy shear, i.e. ``flip_g1=True``) and ``M_g`` with
    ``U_crittenden`` from vector geometry: every pixel of the disc of radius
    ``5 theta_Q`` about the centre, the tangential shear from the direction
    of the great circle to the centre, nothing from a pixel at the centre."""
    apix = hp.nside2pixarea(nside)
    c = hp.ang2vec(theta_c, phi_c)
    disc = hp.query_disc(nside, c, np.radians(5 * THETA_Q / 60))
    v = np.stack(hp.pix2vec(nside, disc), axis=1)
    sep = 2 * np.arcsin(np.clip(0.5 * np.linalg.norm(v - c, axis=1), 0, 1))
    theta, phi = hp.pix2ang(nside, disc)
    east = np.stack([-np.sin(phi), np.cos(phi), 0 * phi], axis=1)
    north = np.stack(
        [-np.cos(theta) * np.cos(phi), -np.cos(theta) * np.sin(phi), np.sin(theta)],
        axis=1,
    )
    d = c[None, :] - (v @ c)[:, None] * v
    d_e, d_n = np.sum(d * east, axis=1), np.sum(d * north, axis=1)
    d2 = np.where(sep > 1e-9, d_e**2 + d_n**2, 1.0)
    cos_2phi = np.where(sep > 1e-9, (d_e**2 - d_n**2) / d2, 0.0)
    sin_2phi = np.where(sep > 1e-9, -2 * d_e * d_n / d2, 0.0)
    g1, g2, w = -shear[0][disc], shear[1][disc], weights[disc]
    gamma_t = -g1 * cos_2phi - g2 * sin_2phi
    area = apix * disc.size
    m_a = area * np.sum(w * gamma_t * Q_crittenden(sep, THETA_Q)) / np.sum(w)
    m_g = area * np.sum(w * kappa[disc] * U_crittenden(sep, THETA_Q)) / np.sum(w)
    return m_a, m_g, disc


class TestPatchCentres(unittest.TestCase):
    def measure(self, corr, shear, kappa, weights):
        m_a = corr.m_a(shear, weights, flip_g1=True, return_device=False)[0]
        m_g = corr.m_g(
            kappa, weights, aperture_filter=U_crittenden, return_device=False
        )[0]
        return m_a, m_g

    def check_direct(self, theta_c, phi_c):
        shear, kappa, weights = maps()
        corr = make(theta_c, phi_c)
        np.testing.assert_array_equal(corr.theta_center, theta_c)
        np.testing.assert_array_equal(corr.phi_center, phi_c)
        m_a, m_g = self.measure(corr, shear, kappa, weights)
        for i in range(theta_c.size):
            ref_a, ref_g, disc = direct_apertures(
                NSIDE, theta_c[i], phi_c[i], shear[0], kappa[0], weights[0]
            )
            np.testing.assert_array_equal(np.sort(corr.Q_inds[i]), disc)
            np.testing.assert_allclose(m_a[i], ref_a, rtol=1e-9)
            np.testing.assert_allclose(m_g[i], ref_g, rtol=1e-9)
        return corr

    def test_vertex_centres(self):
        """Centres of a coarser HEALPix grid (vertices of four pixels)."""
        self.check_direct(*hp.pix2ang(NSIDE_CENTRES, CENTRES))

    def test_arbitrary_centres(self):
        rng = np.random.default_rng(0)
        self.check_direct(
            np.arccos(rng.uniform(-0.9, 0.9, 5)), rng.uniform(0, 2 * np.pi, 5)
        )

    def test_pixel_centres(self):
        """On a pixel centre that pixel stays in the disc: nothing from it
        for the shear, U(0) for a scalar filter."""
        pix = np.array([1000, 50000, 120000])
        theta_c, phi_c = hp.pix2ang(NSIDE, pix)
        corr = self.check_direct(theta_c, phi_c)
        for i, p in enumerate(pix):
            at = np.flatnonzero(corr.Q_inds[i] == p)
            self.assertEqual(at.size, 1)
            for name in ("Q_cos", "Q_sin", "Q_val"):
                self.assertEqual(getattr(corr, name)[i][at[0]], 0.0, name)
        # float32 centres: 1e-7 rad from the pixel centre is still at it
        corr32 = make(theta_c.astype(np.float32), phi_c.astype(np.float32))
        shear, kappa, weights = maps()
        for a, b in zip(
            self.measure(corr32, shear, kappa, weights),
            self.measure(corr, shear, kappa, weights),
        ):
            self.assertTrue(np.all(np.isfinite(a)))
            np.testing.assert_allclose(a, b, rtol=1e-5)

    def test_singular_scalar_filter(self):
        """A scalar filter that diverges at the centre takes nothing from a
        pixel there (as before 8.2.1, when that pixel was left out)."""

        def u_singular(theta, theta_Q):
            return U_crittenden(theta, theta_Q) / np.asarray(theta)

        pix = np.array([1000, 50000])
        theta_c, phi_c = hp.pix2ang(NSIDE, pix)
        corr = make(theta_c, phi_c)
        _shear, kappa, weights = maps()
        m_g = corr.m_g(kappa, weights, aperture_filter=u_singular, return_device=False)
        self.assertTrue(np.all(np.isfinite(m_g)))

    def test_rotation_invariance(self):
        """A rotation by 90 deg about the pole maps the HEALPix grid onto
        itself: the map rotated by it, measured at the centres c, equals the
        map measured at the rotated centres R(c) -- pair statistics and
        apertures, at full resolution and on a coarse aperture level."""
        th_pix, ph_pix = hp.pix2ang(NSIDE, np.arange(NPIX))
        perm = hp.ang2pix(NSIDE, th_pix, ph_pix + np.pi / 2)  # pixel at R(p)
        shear, kappa, weights = maps()
        for centres_nside in (NSIDE_CENTRES, 32):
            pix = CENTRES if centres_nside == NSIDE_CENTRES else CENTRES * 16
            theta_c, phi_c = hp.pix2ang(centres_nside, pix)
            for ap in (None, 32):
                a = make(theta_c, phi_c, aperture_nside=ap)
                b = make(theta_c, phi_c + np.pi / 2, aperture_nside=ap)
                ra = a.gg(
                    shear[:, :, perm],
                    weights[:, perm],
                    flip_g1=True,
                    return_device=False,
                )
                rb = b.gg(shear, weights, flip_g1=True, return_device=False)
                for name in ("M_a", "xi_p", "xi_m"):
                    x, y = getattr(ra, name), getattr(rb, name)
                    np.testing.assert_allclose(
                        x, y, rtol=1e-9, atol=1e-12 * np.max(np.abs(y)), err_msg=name
                    )
                for filt in (None, U_crittenden):
                    x = a.m_g(
                        kappa[:, perm],
                        weights[:, perm],
                        aperture_filter=filt,
                        return_device=False,
                    )
                    y = b.m_g(kappa, weights, aperture_filter=filt, return_device=False)
                    np.testing.assert_allclose(x, y, rtol=1e-9)

    def test_coarse_aperture_is_about_the_patch_centre(self):
        """``aperture_nside``: the aperture statistics of the degraded map
        about the patch centre (plain cells; unit weights, so the degraded
        map is ``ud_grade``)."""
        shear, kappa, _weights = maps()
        ones = np.ones((1, NPIX))
        nside_ap = 32
        sh = np.array([[hp.ud_grade(shear[0, k], nside_ap) for k in range(2)]])
        ka = np.array([hp.ud_grade(kappa[0], nside_ap)])
        w_c = np.ones(hp.nside2npix(nside_ap))
        for theta_c, phi_c in (
            hp.pix2ang(NSIDE_CENTRES, CENTRES),  # vertices of the aperture level
            hp.pix2ang(nside_ap, CENTRES * 16),  # its pixel centres
        ):
            corr = make(theta_c, phi_c, aperture_nside=nside_ap, cell_moments=None)
            m_a, m_g = self.measure(corr, shear, kappa, ones)
            for i in range(theta_c.size):
                ref_a, ref_g, _ = direct_apertures(
                    nside_ap, theta_c[i], phi_c[i], sh[0], ka[0], w_c
                )
                np.testing.assert_allclose(m_a[i], ref_a, rtol=1e-9)
                np.testing.assert_allclose(m_g[i], ref_g, rtol=1e-9)


class TestLegacyPairFiles(unittest.TestCase):
    """A pair file of PixPoint <= 8.2.0 has no ``aperture_centre`` attribute:
    its aperture geometry is about the centre of the pixel that contains the
    patch centre, and a scalar filter is evaluated about the same point."""

    def test_load_keeps_the_stored_geometry(self):
        theta_c, phi_c = hp.pix2ang(NSIDE_CENTRES, CENTRES)
        _shear, kappa, weights = maps()
        corr = make(theta_c, phi_c)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pairs.h5")
            corr.save_pairs(path)
            with h5py.File(path, "r") as fp:
                self.assertEqual(fp.attrs["aperture_centre"], "exact")
            new = Integrated3PCF(NSIDE, phi_c, theta_c, **KW)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                new.load_pairs(path)
            self.assertFalse(new._legacy_aperture_centre)
            want = corr.m_g(
                kappa, weights, aperture_filter=U_crittenden, return_device=False
            )
            got = new.m_g(
                kappa, weights, aperture_filter=U_crittenden, return_device=False
            )
            np.testing.assert_array_equal(got, want)

            with h5py.File(path, "a") as fp:
                del fp.attrs["aperture_centre"]
            old = Integrated3PCF(NSIDE, phi_c, theta_c, **KW)
            with self.assertWarnsRegex(UserWarning, "8.2.0"):
                old.load_pairs(path)
            self.assertTrue(old._legacy_aperture_centre)
            # U about the pixel centre, on the stored discs
            values = old._k_aperture_values(U_crittenden)
            pc = hp.ang2pix(NSIDE, theta_c[0], phi_c[0])
            sep = hp.rotator.angdist(
                hp.pix2vec(NSIDE, pc), hp.pix2vec(NSIDE, old.Q_inds[0])
            )
            np.testing.assert_allclose(
                values[: old.Q_inds[0].size],
                U_crittenden(sep, THETA_Q),
                rtol=1e-9,
                atol=1e-12 * np.max(np.abs(values)),
            )
            # rebuilding the apertures drops the legacy geometry
            old.find_aperture_pairs()
            self.assertFalse(old._legacy_aperture_centre)
            got = old.m_g(
                kappa, weights, aperture_filter=U_crittenden, return_device=False
            )
            np.testing.assert_allclose(got, want, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
