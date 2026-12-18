#!/usr/bin/env python
#
#    Project: Azimuthal integration
#             https://github.com/silx-kit/pyFAI
#
#    Copyright (C) 2017-2026 European Synchrotron Radiation Facility, Grenoble, France
#
#    Principal author:       Jérôme Kieffer (Jerome.Kieffer@ESRF.eu)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Test suite for Goniometer class and associated
"""

__author__ = "Jérôme Kieffer"
__contact__ = "Jérôme.Kieffer@esrf.fr"
__license__ = "MIT"
__copyright__ = "European Synchrotron Radiation Facility, Grenoble, France"
__date__ = "18/12/2026"

import logging
import math
import os
import unittest
from unittest import mock

import fabio
import numpy

from .. import detectors, geometry
from ..calibrant import CALIBRANT_FACTORY
from ..goniometer import (
    ExtendedTransformation,
    GeometryTranslation,
    Goniometer,
    GoniometerRefinement,
    PoniParam,
    SingleGeometry,
    numexpr,
)
from ..control_points import ControlPoints
from ..integrator.azimuthal import AzimuthalIntegrator
from .utilstest import UtilsTest

logger = logging.getLogger(__name__)


@unittest.skipUnless(numexpr, "Numexpr package is missing")
class TestTranslation(unittest.TestCase):
    """
    Test the proper working of the translation class
    """

    def setUp(self):
        unittest.TestCase.setUp(self)
        self.gt = GeometryTranslation(pos_names=["pos_dist", "pos_angle"],
                                      param_names=["dist_scale", "dist_offset",
                                                   "poni1", "poni2", "rot1",
                                                   "rot2_scale", "rot2_offset"],
                                      dist_expr="pos_dist * dist_scale + dist_offset",
                                      poni1_expr="poni1",
                                      poni2_expr="poni2",
                                      rot1_expr="rot1",
                                      rot2_expr="pos_angle * rot2_scale + rot2_offset",
                                      rot3_expr="0.0",
                                      )

    def tearDown(self):
        unittest.TestCase.tearDown(self)
        self.gt = None

    @staticmethod
    def reference_function(gonio_params, motor_pos):
        """1-axis goniometer (vertical) with 1 translation on the distance

        :param gonio_params: 7 parameter model  dist_scale, dist_offset, poni1,
            poni2, rot1, rot2_scale, rot2_offset
        :param motor_pos: 2 parameters of the gonio: distance, angle
        :return 6-tuple representing pyFAI geometry
        """
        pos_dist, pos_angle = motor_pos
        dist_scale, dist_offset, poni1, poni2, rot1, rot2_scale, rot2_offset = gonio_params
        dist = pos_dist * dist_scale + dist_offset
        rot2 = pos_angle * rot2_scale + rot2_offset
        return dist, poni1, poni2, rot1, rot2, 0

    def test_serialize(self):
        # this is just to increase coverage
        str(self.gt)
        dico = self.gt.to_dict()
        new_gt = GeometryTranslation(**dico)
        self.assertEqual(str(self.gt), str(new_gt), "serialized have the same representation")

    def test_equivalent(self):
        rng = UtilsTest.get_rng()
        pos = rng.random(size=len(self.gt.pos_names))
        param = rng.random(size=len(self.gt.param_names))
        ref = numpy.array(self.reference_function(param, pos))
        obt = numpy.array(self.gt(param, pos))
        eps = abs(ref - obt).max()
        self.assertLess(eps, 1e-10, "Numexpr results looks OK.")

    def test_goniometer(self):
        g = Goniometer([1., 2., 3., 4., 5., 6., 7.], self.gt, "pilatus100k")
        fname = os.path.join(UtilsTest.tempdir, "gonio.json")
        g.save(fname)
        self.assertTrue(os.path.exists(fname), "json file written")
        g2 = Goniometer.sload(fname)
        self.assertEqual(str(g), str(g2), "goniometer description are the same")
        ai = g2.get_ai((1, 2))
        str(ai)
        mg = g.get_mg([(1, 2), (2, 3)])
        str(mg)
        if os.path.exists(fname):
            os.unlink(fname)

    def test_evaluate(self):
        param = self.gt([1, 2, 3, 4, 5, 6, 7], (0, 0))
        self.assertEqual(param, PoniParam(2, 3, 4, 5, 7, 0))

    def test_bug_3028(self):
        """#3028: shared/temporary variables (`definitions`), defined as
        expressions of the parameters and positions, re-used by the formulas"""
        scale, offset, alpha, p1, p2 = 2.0, 1.0, 0.5, 0.1, 0.2
        gt = GeometryTranslation(pos_names=["pos"],
                                 param_names=["scale", "offset", "alpha", "poni1_ref", "poni2_ref"],
                                 dist_expr="1.0",
                                 poni1_expr="poni1_ref + actual * cos(alpha)",
                                 poni2_expr="poni2_ref + actual * sin(alpha)",
                                 rot1_expr="0.0", rot2_expr="0.0", rot3_expr="0.0",
                                 # the second definition depends on the first one
                                 definitions={"actual": "pos * scale + offset",
                                              "twice": "2 * actual",
                                              "half_pi": math.pi / 2})
        res = gt([scale, offset, alpha, p1, p2], 3.0)
        actual = 3.0 * scale + offset
        self.assertAlmostEqual(res.poni1, p1 + actual * math.cos(alpha), 10)
        self.assertAlmostEqual(res.poni2, p2 + actual * math.sin(alpha), 10)
        # definitions are serialized and restored
        gt2 = GeometryTranslation(**gt.to_dict())
        self.assertEqual(gt2([scale, offset, alpha, p1, p2], 3.0), res)
        # definitions are shown by repr (`\s` also matches the Windows line separator)
        self.assertRegex(repr(gt), r"\* Definitions:\s+actual\s*= pos \* scale \+ offset\s+twice\s*= 2 \* actual")
        self.assertRegex(repr(gt), r"\* Finally:\s+dist\s*= 1.0\s+poni1\s*= poni1_ref \+ actual \* cos\(alpha\)")

    def test_file_version_3028(self):
        """#3028: the file format v3 is only written when needed, v2 otherwise"""
        kwargs = {"param_names": ["a"], "dist_expr": "k * a", "poni1_expr": "0", "poni2_expr": "0",
                  "rot1_expr": "0", "rot2_expr": "0", "rot3_expr": "0"}
        # numerical definitions only: v2, with the legacy key, readable by older pyFAI
        gt = GeometryTranslation(definitions={"k": 3.0}, **kwargs)
        dico = Goniometer([2.0], gt, "pilatus100k").to_dict()
        self.assertEqual(dico["content"], "Goniometer calibration v2")
        self.assertEqual(dico["trans_function"]["constants"], {"k": 3.0})
        self.assertNotIn("definitions", dico["trans_function"])
        self.assertEqual(Goniometer.sload_from_dict(dico).trans_function([2.0], 0).dist, 6.0)
        # no definition at all: v2 as well
        gt = GeometryTranslation(**kwargs | {"dist_expr": "a"})
        self.assertEqual(Goniometer([2.0], gt, "pilatus100k").to_dict()["content"],
                         "Goniometer calibration v2")
        # an expression: v3
        gt = GeometryTranslation(definitions={"k": "3 * a"}, **kwargs)
        dico = Goniometer([2.0], gt, "pilatus100k").to_dict()
        self.assertEqual(dico["content"], "Goniometer calibration v3")
        self.assertEqual(dico["trans_function"]["definitions"], {"k": "3 * a"})
        self.assertNotIn("constants", dico["trans_function"])
        self.assertEqual(Goniometer.sload_from_dict(dico).trans_function([2.0], 0).dist, 12.0)

    def test_definitions_errors_and_legacy(self):
        """#3028: `constants` is a deprecated alias of `definitions`"""
        kwargs = {"param_names": ["a"], "dist_expr": "k * a", "poni1_expr": "0", "poni2_expr": "0",
                  "rot1_expr": "0", "rot2_expr": "0", "rot3_expr": "0"}
        with mock.patch("pyFAI.goniometer.deprecated_warning") as warn:
            gt = GeometryTranslation(constants={"k": 3.0}, **kwargs)
        warn.assert_called_once()
        self.assertEqual(gt([2.0], 0).dist, 6.0)
        self.assertEqual(gt.to_dict()["definitions"], {"k": 3.0})
        self.assertNotIn("constants", gt.to_dict())
        with self.assertRaises(RuntimeError):  # both given
            GeometryTranslation(constants={"k": 3.0}, definitions={"k": 3.0}, **kwargs)
        with self.assertRaises(RuntimeError):  # name used by a parameter
            GeometryTranslation(definitions={"a": 3.0}, **kwargs)
        with self.assertRaises(RuntimeError):  # forward reference
            GeometryTranslation(definitions={"k": "later * 2", "later": 1.0}, **kwargs)
        # files written before #3028 hold the definitions under "constants"
        dico = gt.to_dict()
        dico["constants"] = dico.pop("definitions")
        with mock.patch("pyFAI.goniometer.deprecated_warning") as warn:
            funct = Goniometer.sload_from_dict({"content": Goniometer.file_version,
                                                "trans_function": dico,
                                                "param": [2.0],
                                                "detector": "Pilatus100k"}).trans_function
        warn.assert_not_called()
        self.assertEqual(funct([2.0], 0).dist, 6.0)


    def test_extended(self):
        jsons = """
{
  "content": "Goniometer calibration v2",
  "detector": "Imxpad S140",
  "detector_config": {},
  "wavelength": 6.888011024066681e-11,
  "param": [
    0.36741723973953894,
    0.02006383261980703,
    0.04928807714859762,
    0.32615779536127476,
    0.017464856972380878,
    -0.012690222849625982,
    17.8857568488636
  ],
  "param_names": [
    "dist",
    "poni1",
    "poni2",
    "rot1_offset",
    "rot1_scale",
    "rot2",
    "energy"
  ],
  "pos_names": [
    "pos"
  ],
  "trans_function": {
    "content": "ExtendedTransformation",
    "param_names": [
      "dist",
      "poni1",
      "poni2",
      "rot1_offset",
      "rot1_scale",
      "rot2",
      "energy"
    ],
    "pos_names": [
      "pos"
    ],
    "dist_expr": "dist",
    "poni1_expr": "poni1",
    "poni2_expr": "poni2",
    "rot1_expr": "-rot1_scale * pos - rot1_offset",
    "rot2_expr": "rot2",
    "rot3_expr": "pi/2",
    "wavelength_expr": "hc/energy*1e-10",
    "constants": {
      "pi": 3.141592653589793,
      "hc": 12.398419843320026,
      "q": 1.602176634e-19
    }
  }
}
        """

        fname = os.path.join(UtilsTest.tempdir, "extended.json")
        with open(fname, "w", encoding="utf-8") as of:
            of.write(jsons)
        gonio = Goniometer.sload(fname)
        self.assertTrue(isinstance(gonio.trans_function, ExtendedTransformation))
        gonio = GoniometerRefinement.sload(fname)
        self.assertTrue(isinstance(gonio.trans_function, ExtendedTransformation))
        param = gonio.trans_function([1,2,3,4,5,6,7], 0)
        self.assertAlmostEqual(param, gonio.trans_function.ParamNT(1, 2, 3, -4, 6, math.pi/2, 1.7712028347600038e-10))
        if os.path.exists(fname):
            os.unlink(fname)

    def test_extract_points_no_image(self):
        gonio = SingleGeometry(
          label="test_cps",
          detector="pilatus100k",
          image=None,
          geometry=None,
          calibrant=None,
        )
        with self.assertRaisesRegex(RuntimeError, "To perform control point extraction, a data image must be provided"):
          gonio.extract_cp()

    def test_extract_points_no_wavelength(self):
        gonio = SingleGeometry(
          label="test_cps",
          detector="pilatus100k",
          image=numpy.zeros((195, 487)),
          geometry=None,
          calibrant=None,
        )
        with self.assertRaisesRegex(RuntimeError, "To perform control point extraction, a wavelength must be provided"):
          gonio.extract_cp()


class TestExtractControlPoints(unittest.TestCase):
    """Quality of the control points extracted by `SingleGeometry.extract_cp`

    Reference values measured on the implementation of 2026.11 (20 runs, the extraction is
    randomized): they guard the quality of the result when `extract_cp` is optimized (#2999).
    """

    def test_extract_cp_pilatus1m(self):
        """Extraction on the first 5 rings of AgBh (the following one is not visible), then refinement"""
        with fabio.open(UtilsTest.getimage("Pilatus1M.edf")) as fimg:
            frame = fimg.data
        wl = 1e-10
        pilatus = detectors.detector_factory("Pilatus1M")
        behenate = CALIBRANT_FACTORY("AgBh")
        behenate.wavelength = wl
        initial = geometry.Geometry(detector=pilatus, wavelength=wl)
        initial.setFit2D(1600, 200, 300)  # distance in mm, beam center in pixels
        sg = SingleGeometry("pilatus1m", frame, calibrant=behenate, detector=pilatus, geometry=initial)
        cp = sg.extract_cp(max_rings=5)
        points = numpy.array(cp.getList())

        self.assertEqual(sorted(set(points[:, 2].astype(int))), [0, 1, 2, 3, 4], "5 rings extracted")
        # measured: 736 to 741 points
        self.assertTrue(725 <= len(points) <= 755, f"Number of control points: {len(points)}")

        # Rotations and wavelength are kept fixed: good practice for such a refinement
        sg.geometry_refinement.refine2(fix=["rot1", "rot2", "rot3", "wavelength"])
        # measured: chi2 between 1.1e-6 and 1.6e-6
        chi2 = sg.geometry_refinement.chi2()
        self.assertLess(chi2, 3e-6, f"chi2 after refinement: {chi2}")
        ai = sg.get_ai()
        for name, ref in (("dist", 1.63463), ("poni1", 0.0454399), ("poni2", 0.0309507)):
            self.assertAlmostEqual(getattr(ai, name), ref, delta=1e-3 * ref, msg=f"{name} after refinement")

    def test_extract_cp_synthetic(self):
        """Extraction on a noise-free simulated image (Pilatus300k): the exact geometry is known.
        No rotation, so that a refinement with fixed rotations can find it back."""
        wl = 1e-10
        pilatus = detectors.detector_factory("Pilatus300k")
        behenate = CALIBRANT_FACTORY("AgBh")
        behenate.wavelength = wl
        truth = AzimuthalIntegrator(dist=0.25,
                                    poni1=pilatus.shape[0] * pilatus.pixel1 * 0.4,
                                    poni2=pilatus.shape[1] * pilatus.pixel2 * 0.4,
                                    detector=pilatus, wavelength=wl)
        image = behenate.fake_calibration_image(truth)

        # Wrong guess: 2% on the distance, a few pixels on the beam center
        fit2d = truth.getFit2D()
        initial = geometry.Geometry(detector=pilatus, wavelength=wl)
        initial.setFit2D(truth.dist * 1000 * 1.02, fit2d["centerX"] + 4, fit2d["centerY"] - 3)
        sg = SingleGeometry("synthetic", image, calibrant=behenate, detector=pilatus, geometry=initial)
        cp = sg.extract_cp(max_rings=5)
        points = numpy.array(cp.getList())

        self.assertEqual(sorted(set(points[:, 2].astype(int))), [0, 1, 2, 3, 4], "5 rings extracted")
        # measured: 431 or 432 points
        self.assertTrue(400 <= len(points) <= 460, f"Number of control points: {len(points)}")
        # Every point lies on its ring of the exact geometry; measured: 0.13 mrad (a pixel is about 0.7 mrad)
        tth_rings = numpy.array([i for i in behenate.get_2th() if i is not None])
        error = numpy.abs(truth.tth(points[:, 0], points[:, 1]) - tth_rings[points[:, 2].astype(int)]).max()
        self.assertLess(error, 0.25e-3, f"Control points are off their ring by {error * 1e3:.3f} mrad")

        sg.geometry_refinement.refine2(fix=["rot1", "rot2", "rot3", "wavelength"])
        # measured: chi2 = 8.3e-8
        chi2 = sg.geometry_refinement.chi2()
        self.assertLess(chi2, 3e-7, f"chi2 after refinement: {chi2}")
        ai = sg.get_ai()
        # measured: 2e-5 m on the distance, 3e-7 m on the PONI
        self.assertAlmostEqual(ai.dist, truth.dist, delta=1e-3 * truth.dist, msg="dist after refinement")
        self.assertAlmostEqual(ai.poni1, truth.poni1, delta=2e-6, msg="poni1 after refinement")
        self.assertAlmostEqual(ai.poni2, truth.poni2, delta=2e-6, msg="poni2 after refinement")

    @staticmethod
    def _broad_rings():
        """Simulated AgBh on a Pilatus300k, broad noisy rings over a sloping background (#3021)

        :return: image, exact geometry, calibrant, wrong geometry (+5% on the distance)
        """
        wl = 1e-10
        pilatus = detectors.detector_factory("Pilatus300k")
        behenate = CALIBRANT_FACTORY("AgBh")
        behenate.wavelength = wl
        truth = AzimuthalIntegrator(dist=0.25,
                                    poni1=pilatus.shape[0] * pilatus.pixel1 * 0.4,
                                    poni2=pilatus.shape[1] * pilatus.pixel2 * 0.4,
                                    detector=pilatus, wavelength=wl)
        tth = truth.center_array(unit="2th_rad", scale=False)
        # Broad rings (about 12 mrad, i.e. 17 pixels) with a flat top, over a background decreasing with the angle
        signal = 20.0 / (0.05 + tth)
        for ring in [i for i in behenate.get_2th() if i is not None][:6]:
            signal += 150.0 * numpy.exp(-numpy.abs((tth - ring) / 0.006) ** 6)
        image = numpy.random.default_rng(3021).poisson(signal).astype(numpy.float32)
        # Wrong guess: 5% on the distance, so that the predicted rings are 1 to 3 mrad off
        fit2d = truth.getFit2D()
        initial = geometry.Geometry(detector=pilatus, wavelength=wl)
        initial.setFit2D(truth.dist * 1000 * 1.05, fit2d["centerX"], fit2d["centerY"])
        return image, truth, behenate, initial

    def _check_broad_rings(self, points, truth, calibrant):
        """Every ring must be centered on its true position, whatever the starting geometry"""
        self.assertEqual(sorted(set(points[:, 2].astype(int))), [0, 1, 2], "3 rings extracted")
        tth_rings = numpy.array([i for i in calibrant.get_2th() if i is not None])
        offset = truth.tth(points[:, 0], points[:, 1]) - tth_rings[points[:, 2].astype(int)]
        for ring in range(3):
            mean = offset[points[:, 2] == ring].mean()
            self.assertLess(abs(mean), 0.15e-3, f"Ring {ring} is shifted by {mean * 1e3:.3f} mrad from its true position")

    def test_extract_cp_profile_broad_rings(self):
        """#3021: on broad noisy rings over a sloping background, the control points must not
        follow the (wrong) starting geometry: `method="profile"` fits the radial profile instead
        of climbing to the nearest local maximum."""
        image, truth, behenate, initial = self._broad_rings()
        sg = SingleGeometry("broad", image, calibrant=behenate, detector=initial.detector, geometry=initial)
        cp = sg.extract_cp(max_rings=3, pts_per_deg=0.1, method="profile")
        self._check_broad_rings(numpy.array(cp.getList()), truth, behenate)

    def test_ring_profile_centroid_in_hole(self):
        """#3021: the centroid is calculated on the peak (above half of the maximum): holes (gap, mask)
        elsewhere do not matter, a hole in the peak makes the measure rejected"""
        from ..ring_profile import _centroid  # noqa: PLC0415

        radial = numpy.linspace(0, 1, 101)
        intensity = 100.0 * numpy.exp(-0.5 * ((radial - 0.5) / 0.1) ** 2)
        sigma = numpy.ones_like(radial)
        valley = (numpy.array([0.0, 1.0]), numpy.zeros(2), numpy.ones(2, dtype=bool))

        def centroid(valid):
            return _centroid(radial, intensity, sigma, valid, *valley, 0, 1, 5.0)

        valid = numpy.ones(radial.size, dtype=bool)
        self.assertAlmostEqual(centroid(valid), 0.5, delta=1e-3)
        # a hole of 7 bins centered on the ring
        valid[47:54] = False
        self.assertIsNone(centroid(valid), "centroid in a hole")
        # a hole on the flank of the peak (above half of the maximum)
        valid[:] = True
        valid[40:44] = False
        self.assertIsNone(centroid(valid), "peak truncated by a hole")
        # a large hole far from the peak (a quarter of the window) does not disturb the centroid
        valid[:] = True
        valid[2:27] = False
        valid[80:98] = False
        self.assertAlmostEqual(centroid(valid), 0.5, delta=1e-3)
        # a maximum on the border of the window is not a peak
        valid[:] = True
        self.assertIsNone(_centroid(radial, 100.0 - 50 * radial, sigma, valid, *valley, 0, 1, 5.0))

    def test_extract_ring_profiles(self):
        """#3021: the stand-alone function `pyFAI.ring_profile.extract_ring_profiles`, usable
        without `SingleGeometry` (calib2, calib...), with its progress and abort callbacks."""
        from ..ring_profile import extract_ring_profiles  # noqa: PLC0415

        image, truth, behenate, initial = self._broad_rings()
        seen = []
        cp = extract_ring_profiles(image, initial, behenate, max_rings=3, pts_per_deg=0.1,
                                   progress=lambda ring, mask: seen.append(ring))
        self.assertIsInstance(cp, ControlPoints)
        self.assertEqual(seen, [0, 1, 2], "progress called once per ring")
        self._check_broad_rings(numpy.array(cp.getList()), truth, behenate)

        # selection of the rings and abort
        cp = extract_ring_profiles(image, initial, behenate, ring_numbers=[1], pts_per_deg=0.1)
        self.assertEqual(sorted(set(numpy.array(cp.getList())[:, 2].astype(int))), [1])
        cp = extract_ring_profiles(image, initial, behenate, max_rings=3, should_abort=lambda: True)
        self.assertEqual(len(cp.getList()), 0, "aborted before the first ring")


@unittest.skipUnless(numexpr, "Numexpr package is missing")
class TestLeastSquaresRefinement(unittest.TestCase):
    """Levenberg-Marquardt refinement of `GoniometerRefinement` (#3022)"""
    TRUTH = (0.25, 0.03, 0.04, 0.02, 1.0, 0.1)
    START = (0.26, 0.028, 0.042, 0.0, 0.95, 0.12)

    _points = None  # cache of the noise-free control points

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.exact_points()

    def setUp(self):
        super().setUp()
        # The garbage collector runs at each change of geometry: 1 s for the 5 geometries
        patcher = mock.patch.object(geometry.Geometry, "collect_garbage")
        patcher.start()
        self.addCleanup(patcher.stop)

    @classmethod
    def exact_points(cls):
        """Noise-free control points of LaB6 rings at 3 positions of a 1-rotation stage

        :return: list of (angle, [(ring index, (N, 2) array of points), ...])
        """
        if cls._points is None:
            wl = 1e-10
            det = detectors.detector_factory("Pilatus300k")
            calibrant = CALIBRANT_FACTORY("LaB6")
            calibrant.wavelength = wl
            rings = [i for i in calibrant.get_2th() if i is not None][:6]
            trans = cls.make_translation()
            cls._points = []
            for angle in numpy.deg2rad([-6, 0, 6]):
                q = trans(cls.TRUTH, (angle,))
                ai = AzimuthalIntegrator(dist=q.dist, poni1=q.poni1, poni2=q.poni2,
                                         rot1=q.rot1, rot2=q.rot2, rot3=q.rot3,
                                         detector=det, wavelength=wl)
                tth = ai.center_array(unit="2th_rad")
                groups = []
                for idx, ring in enumerate(rings):
                    # sub-pixel crossing of the ring along every 10th row of the detector
                    delta = tth[::10] - ring
                    row, col = numpy.nonzero(delta[:, :-1] * delta[:, 1:] < 0)
                    frac = delta[row, col] / (delta[row, col] - delta[row, col + 1])
                    groups.append((idx, numpy.column_stack([row * 10.0, col + frac])))
                cls._points.append((angle, groups))
        return cls._points

    @staticmethod
    def make_translation():
        return GeometryTranslation(pos_names=["pos_angle"],
                                   param_names=["dist", "poni1", "poni2", "rot1", "rot2_scale", "rot2_offset"],
                                   dist_expr="dist", poni1_expr="poni1", poni2_expr="poni2",
                                   rot1_expr="rot1", rot2_expr="pos_angle*rot2_scale+rot2_offset",
                                   rot3_expr="0.0")

    @classmethod
    def make_gonio(cls, start):
        """Goniometer with the control points of `exact_points`

        :param start: starting values of the parameters
        """
        wl = 1e-10
        calibrant = CALIBRANT_FACTORY("LaB6")
        calibrant.wavelength = wl
        gonio = GoniometerRefinement(list(start), lambda a: (a,), cls.make_translation(),
                                     detector="Pilatus300k", wavelength=wl)
        for angle, groups in cls.exact_points():
            cp = ControlPoints(calibrant=calibrant)
            for idx, points in groups:
                cp.append(points, ring=idx)
            gonio.new_geometry(f"pos{angle:.3f}", metadata=angle, control_points=cp, calibrant=calibrant)
        return gonio

    def test_bug_3022(self):
        """`refine3(method="lm")` finds the exact geometry, with uncertainties (#3022)"""
        gonio = self.make_gonio(self.START)
        self.assertGreater(gonio.residu2(self.START), 1e-4, "starting point is far from the truth")
        self.assertLess(gonio.residu2(self.TRUTH), 1e-12, "control points are exact")
        gonio.refine3(method="lm", verbose=False)
        self.assertLess(gonio.residu2(gonio.param), 1e-12, "chi2 after LM refinement")
        for name, value, ref in zip(gonio.nt_param._fields, gonio.param, self.TRUTH):
            self.assertAlmostEqual(value, ref, delta=1e-4 * max(abs(ref), 1), msg=name)
        residuals = gonio.residuals(gonio.param)
        self.assertEqual(residuals.ndim, 1, "residuals is a vector")
        self.assertAlmostEqual(numpy.mean(residuals ** 2), gonio.residu2(gonio.param), delta=1e-15)
        self.assertEqual(gonio.covariance.shape, (6, 6), "covariance of the free parameters")
        self.assertEqual(gonio.param_errors._fields, gonio.nt_param._fields)

    def test_fix_and_bounds(self):
        """Fixed parameters stay put and `trf` honours the bounds, `lm` falls back on it (#3022)"""
        start = list(self.START)
        start[3] = self.TRUTH[3]  # rot1 is right and fixed
        gonio = self.make_gonio(start)
        gonio.refine3(fix=["rot1"], method="lm", verbose=False)
        self.assertEqual(gonio.param[3], self.TRUTH[3], "rot1 is fixed")
        self.assertLess(gonio.residu2(gonio.param), 1e-12, "chi2 with a fixed parameter")
        self.assertEqual(gonio.covariance.shape, (5, 5), "covariance of the free parameters")
        self.assertTrue(numpy.isnan(gonio.param_errors.rot1), "no uncertainty on a fixed parameter")

        for method in ("trf", "lm"):
            gonio = self.make_gonio(self.START)
            gonio.set_bounds("dist", 0.2, 0.3)
            gonio.refine3(method=method, verbose=False)
            self.assertLess(gonio.residu2(gonio.param), 1e-12, f"chi2 with bounds, {method}")
            self.assertAlmostEqual(gonio.param[0], self.TRUTH[0], delta=1e-5, msg=f"dist with bounds, {method}")
        gonio = self.make_gonio(self.START)
        gonio.set_bounds("dist", 0.255, 0.27)  # the truth is out of bounds
        gonio.refine3(method="trf", verbose=False)
        self.assertGreaterEqual(gonio.param[0], 0.255 - 1e-12, "lower bound is respected")

    def test_failed_refinement_keeps_errors(self):
        """A refinement which does not improve keeps param, covariance and errors; slsqp invalidates them (#3022)"""
        gonio = self.make_gonio(self.START)
        gonio.refine3(method="lm", verbose=False)
        param, covariance, errors = list(gonio.param), gonio.covariance.copy(), gonio.param_errors
        gonio.refine3(method="lm", verbose=False)  # already at the minimum: no improvement
        self.assertEqual(list(gonio.param), param, "param unchanged")
        numpy.testing.assert_array_equal(gonio.covariance, covariance)
        self.assertEqual(gonio.param_errors, errors)
        gonio.param = list(self.START)
        gonio.refine3(method="slsqp", verbose=False, maxiter=3)
        self.assertIsNone(gonio.covariance, "covariance is stale after slsqp")
        self.assertIsNone(gonio.param_errors, "errors are stale after slsqp")

    def test_param_errors(self):
        """Uncertainties agree with the scatter over 12 noise realisations: a factor 2 error would show (#3022)"""
        rng = UtilsTest.get_rng()
        gonio = self.make_gonio(self.TRUTH)
        exact = [numpy.array(sg.geometry_refinement.data) for sg in gonio.single_geometries.values()]
        results, errors = [], []
        for _ in range(12):
            for sg, data in zip(gonio.single_geometries.values(), exact):
                noisy = data.copy()
                noisy[:, :2] += rng.normal(0, 0.2, (len(data), 2))
                sg.geometry_refinement.data = noisy
            gonio.param = list(self.TRUTH)
            gonio.refine3(method="lm", verbose=False)
            results.append(gonio.param)
            errors.append(gonio.param_errors)
        scatter = numpy.std(results, axis=0, ddof=1)
        ratio = numpy.mean(errors, axis=0) / scatter
        self.assertTrue(0.6 < numpy.median(ratio) < 1.5, f"median of error/scatter: {ratio}")
        self.assertTrue(numpy.all((ratio > 0.3) & (ratio < 2.5)), f"error/scatter: {ratio}")


def suite():
    loader = unittest.defaultTestLoader.loadTestsFromTestCase
    testsuite = unittest.TestSuite()
    testsuite.addTest(loader(TestTranslation))
    testsuite.addTest(loader(TestExtractControlPoints))
    testsuite.addTest(loader(TestLeastSquaresRefinement))
    return testsuite


if __name__ == '__main__':
    runner = unittest.TextTestRunner()
    runner.run(suite())
