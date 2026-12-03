"""Patch centres sit on pixel centres, so the aperture filter is concentric
with the patch discs.

The aperture filter Q and the tangential angles of ``M_a`` are evaluated about
the centre of the pixel that contains the patch centre (``hp.ang2pix``); the
aperture and pair discs are drawn around the patch centre itself.  The centres
of a coarser HEALPix grid are vertices of four pixels at ``nside``, where
``ang2pix`` breaks a tie: the filter then sat half a pixel diagonal off the
disc centre, in a direction that does not follow the symmetries of the HEALPix
grid.  ``Integrated3PCF`` moves every centre to its pixel centre
(:func:`pixpoint.utils.snap_to_pixel_centres`).
"""

import unittest

import healpy as hp
import numpy as np

from pixpoint.correlations import Integrated3PCF
from pixpoint.utils import snap_to_pixel_centres

NSIDE = 128
NSIDE_CENTRES = 8
CENTRES = np.array([100, 200, 300, 400, 500])  # NSIDE_CENTRES pixels


def make(theta, phi):
    corr = Integrated3PCF(
        NSIDE,
        phi,
        theta,
        nbins=3,
        theta_min=30,
        theta_max=170,
        patch_size=90,
        theta_Q=90,
        device="cpu",
        fastmath=False,
        map_precision="float64",
        rotation_precision="float64",
    )
    corr.preprocess()
    return corr


def shear_map(seed=1):
    rng = np.random.default_rng(seed)
    npix = hp.nside2npix(NSIDE)
    return rng.normal(size=(1, 2, npix)) * 0.02, np.ones((1, npix))


def assert_same(test, a, b):
    for name in ("M_a", "xi_p", "xi_m"):
        x, y = getattr(a, name), getattr(b, name)
        test.assertEqual(x.shape, y.shape, name)
        np.testing.assert_allclose(
            x, y, rtol=1e-9, atol=1e-12 * np.max(np.abs(y)), err_msg=name
        )


class TestCentreSnapping(unittest.TestCase):
    def test_centres_are_pixel_centres(self):
        rng = np.random.default_rng(0)
        theta = np.arccos(rng.uniform(-0.9, 0.9, 20))
        phi = rng.uniform(0, 2 * np.pi, 20)
        corr = Integrated3PCF(NSIDE, phi, theta, device="cpu")
        th, ph = hp.pix2ang(NSIDE, hp.ang2pix(NSIDE, theta, phi))
        np.testing.assert_array_equal(corr.theta_center, th)
        np.testing.assert_array_equal(corr.phi_center, ph)
        # idempotent
        th2, ph2, moved = snap_to_pixel_centres(
            NSIDE, corr.theta_center, corr.phi_center
        )
        self.assertEqual(moved, 0)
        np.testing.assert_array_equal(th2, th)
        np.testing.assert_array_equal(ph2, ph)

    def test_vertex_centre_measures_its_pixel_centre(self):
        """A centre on a vertex of four pixels gives the measurement at the
        centre of the pixel ang2pix assigns it: filter and discs both about
        that pixel centre."""
        th_v, ph_v = hp.pix2ang(NSIDE_CENTRES, CENTRES)  # vertices at NSIDE
        th_p, ph_p = hp.pix2ang(NSIDE, hp.ang2pix(NSIDE, th_v, ph_v))
        g, w = shear_map()
        a = make(th_v, ph_v).gg(g, w, flip_g1=True, return_device=False)
        b = make(th_p, ph_p).gg(g, w, flip_g1=True, return_device=False)
        assert_same(self, a, b)

    def test_coarse_grid_centres_rotation_invariant(self):
        """A rotation by 90 deg about the pole maps the HEALPix grid onto
        itself: the map rotated by it, measured at the (snapped) coarse-grid
        centres c, equals the map measured at the rotated centres R(c)."""
        npix = hp.nside2npix(NSIDE)
        th_pix, ph_pix = hp.pix2ang(NSIDE, np.arange(npix))
        perm = hp.ang2pix(NSIDE, th_pix, ph_pix + np.pi / 2)  # pixel at R(p)
        th, ph, moved = snap_to_pixel_centres(
            NSIDE, *hp.pix2ang(NSIDE_CENTRES, CENTRES)
        )
        self.assertEqual(moved, CENTRES.size)
        g, w = shear_map()
        a = make(th, ph).gg(g[:, :, perm], w, flip_g1=True, return_device=False)
        b = make(th, ph + np.pi / 2).gg(g, w, flip_g1=True, return_device=False)
        assert_same(self, a, b)


if __name__ == "__main__":
    unittest.main()
