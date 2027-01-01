#!/usr/bin/env python
#
#    Project: Azimuthal integration
#             https://github.com/silx-kit/pyFAI
#
#    Copyright (C) 2015-2026 European Synchrotron Radiation Facility, Grenoble, France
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

"""test suite for non regression on some bugs.

Please refer to their respective bug number
https://github.com/silx-kit/pyFAI/issues
"""

__author__ = "Jérôme Kieffer"
__contact__ = "Jerome.Kieffer@esrf.fr"
__license__ = "MIT"
__copyright__ = "2015-2025 European Synchrotron Radiation Facility, Grenoble, France"
__date__ = "26/12/2026"

import copy
import json
import logging
import os
import subprocess
import sys
import tempfile
import unittest
from io import StringIO
from math import pi
from types import SimpleNamespace

import fabio
import numpy

from .. import detectors, load, units
from ..detectors import detector_factory, sensors
from ..diffmap import DiffMap
from ..ext import histogram, splitPixel
from ..integrator.azimuthal import AzimuthalIntegrator
from ..integrator.fiber import FiberIntegrator
from ..io.integration_config import WorkerConfig, WorkerFiberConfig
from ..io.ponifile import PoniFile
from ..multi_geometry import MultiGeometry, MultiGeometryFiber
from ..opencl import ocl
from ..utils import crc32, mathutil
from ..worker import Worker, WorkerFiber
from .utilstest import UtilsTest

logger = logging.getLogger(__name__)

try:
    import importlib.util
    if "module_from_spec" not in dir(importlib.util):
        raise ImportError
except ImportError:
    import importlib

    def load_source(module_name, file_path):
        """Plugin loader which does not pollute sys.module,

        Not as powerful as the v3.5+
        """
        return importlib.import_module(module_name, module_name.split(".")[0])

else:

    def load_source(module_name, file_path):
        """Plugin loader which does not pollute sys.module,

        Python Version >=3.5"""
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


class TestBug170(unittest.TestCase):
    """
    Test a mar345 image with 2300 pixels size
    """

    def setUp(self):
        ponitxt = """
Detector: Mar345
PixelSize1: 0.00015
PixelSize2: 0.00015
Distance: 0.446642915189
Poni1: 0.228413453499
Poni2: 0.272291324302
Rot1: 0.0233130647508
Rot2: 0.0011735285628
Rot3: -7.22446379865e-08
SplineFile: None
Wavelength: 7e-11
"""
        self.ponifile = os.path.join(UtilsTest.tempdir, "bug170.poni")
        with open(self.ponifile, "w", encoding="utf-8") as poni:
            poni.write(ponitxt)
        rng = UtilsTest.get_rng()
        self.data = rng.random((2300, 2300))

    def tearDown(self):
        if os.path.exists(self.ponifile):
            os.unlink(self.ponifile)
        self.data = None

    @unittest.skipIf(UtilsTest.low_mem, "test using >100Mb")
    def test_bug170(self):
        ai = load(self.ponifile)
        logger.debug(ai.mask.shape)
        logger.debug(ai.detector.pixel1)
        logger.debug(ai.detector.pixel2)
        ai.integrate1d_ng(self.data, 2000)


class TestBug211(unittest.TestCase):
    """
    Check the quantile filter in pyFAI-average
    """

    def setUp(self):
        shape = (100, 100)
        dtype = numpy.float32
        self.image_files = []
        self.outfile = os.path.join(UtilsTest.tempdir, "out.edf")
        res = numpy.zeros(shape, dtype=dtype)
        rng = UtilsTest.get_rng()
        for i in range(5):
            fn = os.path.join(UtilsTest.tempdir, f"img_{i}.edf")
            if i == 3:
                data = numpy.zeros(shape, dtype=dtype)
            elif i == 4:
                data = numpy.ones(shape, dtype=dtype)
            else:
                data = rng.random(shape).astype(dtype)
                res += data
            e = fabio.edfimage.edfimage(data=data)
            e.write(fn)
            self.image_files.append(fn)
        self.res = res / 3.0
        # It is not anymore a script, but a module
        from ..app import average
        self.exe = average.__name__
        self.env = UtilsTest.get_test_env()

    def tearDown(self):
        for fn in self.image_files:
            os.unlink(fn)
        if os.path.exists(self.outfile):
            os.unlink(self.outfile)
        self.image_files = None
        self.res = None
        self.exe = self.env = None

    def test_quantile(self):
        args = ["--quiet", "-q", "0.2-0.8", "-o", self.outfile] + self.image_files
        command_line = [sys.executable, "-c" ,f"""import {self.exe}; {self.exe}.main({args})"""]

        p = subprocess.Popen(command_line,
                             shell=False, env=self.env,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        rc = p.wait()
        if rc:
            logger.info(p.stdout.read())
            logger.error(p.stderr.read())
            logger.error(os.linesep + (" ".join(command_line)))
            env = "Environment:"
            for k, v in self.env.items():
                env += f"{os.linesep}    {k}: {v}"
            logger.error(env)
            self.fail()

        if fabio.hexversion < 262147:
            logger.error("Error: the version of the FabIO library is too old: %s, please upgrade to 0.4+. Skipping test for now", fabio.version)
            return

        self.assertEqual(rc, 0, msg=f"pyFAI-average return code {rc} != 0")
        with fabio.open(self.outfile) as fimg:
            self.assertTrue(numpy.allclose(fimg.data, self.res),
                        "pyFAI-average with quantiles gives good results")


class TestBugRegression(unittest.TestCase):
    "just a bunch of simple tests"

    def test_bug_232(self):
        """
        Check the copy and deepcopy methods of Azimuthal integrator
        """
        det = detectors.ImXPadS10()
        ai = AzimuthalIntegrator(dist=1, detector=det)
        data = UtilsTest.get_rng().random(det.shape)
        _result = ai.integrate1d_ng(data, 100, unit="r_mm")

        ai2 = copy.copy(ai)
        self.assertNotEqual(id(ai), id(ai2), "copy instances are different")
        self.assertEqual(id(ai.ra), id(ai2.ra), "copy arrays are the same after copy")
        self.assertEqual(id(ai.detector), id(ai2.detector), "copy detector are the same after copy")
        ai3 = copy.deepcopy(ai)
        self.assertNotEqual(id(ai), id(ai3), "deepcopy instances are different")
        self.assertNotEqual(id(ai.ra), id(ai3.ra), "deepcopy arrays are different after copy")
        self.assertNotEqual(id(ai.detector), id(ai3.detector), "deepcopy arrays are different after copy")

    def test_bug_174(self):
        """
        wavelength change not taken into account (memoization error)
        """
        ai = load(UtilsTest.getimage("Pilatus1M.poni"))
        with fabio.open(UtilsTest.getimage("Pilatus1M.edf")) as fimg:
            data = fimg.data
        wl1 = 1e-10
        wl2 = 2e-10
        ai.wavelength = wl1
        q1, i1 = ai.integrate1d_ng(data, 1000)
        # ai.reset()
        ai.wavelength = wl2
        q2, i2 = ai.integrate1d_ng(data, 1000)
        dq = (abs(q1 - q2).max())
        _di = (abs(i1 - i2).max())
        # print(dq)
        self.assertAlmostEqual(dq, 3.79, 2, f"Q-scale difference should be around 3.8, got {dq}")

    def test_bug_758(self):
        """check the stored "h*c" constant is almost 12.4"""
        hc = 12.398419292004204  # Old reference value from pyFAI
        hc = 12.398419739640717  # calculated from scipy 1.3
        self.assertAlmostEqual(hc, units.hc, 6, f"hc is correct, got {units.hc}")

    def test_import_all_modules(self):
        """Try to import every single module in the package
        """
        import pyFAI
        pyFAI_root = os.path.split(pyFAI.__file__)[0]

        def must_be_skipped(path):
            path = os.path.relpath(path, pyFAI_root)
            path = path.replace("\\", "/")
            elements = path.split("/")
            if "test" in elements:
                # Always skip test modules
                logger.warning("Skip test module %s", path)
                return True
            if not UtilsTest.WITH_OPENCL_TEST and "opencl" in elements:
                logger.warning("Skip %s. OpenCL tests disabled", path)
                return True
            if not UtilsTest.WITH_QT_TEST and "gui" in elements:
                logger.warning("Skip %s. Qt tests disabled", path)
                return True
            return False

        for root, dirs, files in os.walk(pyFAI_root, topdown=True):
            for adir in dirs:
                subpackage_path = os.path.join(root, adir, "__init__.py")
                if must_be_skipped(subpackage_path):
                    continue
                subpackage = "pyFAI" + subpackage_path[len(pyFAI_root):-12].replace(os.sep, ".")
                if os.path.isdir(subpackage_path):
                    logger.info("Loading subpackage: %s from %s", subpackage, subpackage_path)
                    sys.modules[subpackage] = load_source(subpackage, subpackage_path)
            for name in files:
                if not name.endswith(".py"):
                    continue
                path = os.path.join(root, name)
                if must_be_skipped(path):
                    continue
                fqn = "pyFAI" + path[len(pyFAI_root):-3].replace(os.sep, ".")
                logger.info("Importing %s from %s", fqn, path)
                try:
                    load_source(fqn, path)
                except Exception as err:
                    if ((isinstance(err, ImportError) and
                            "No Qt wrapper found" in err.__str__() or
                            "pyopencl is not installed" in err.__str__() or
                            "PySide" in err.__str__()) or
                        (isinstance(err, SystemError) and
                            "Parent module" in err.__str__())):

                        logger.info("Expected failure importing %s from %s with error: %s",
                                    fqn, path, err)
                    else:
                        logger.exception("Failed importing %s from %s with error: %s%s: %s",
                                     fqn, path, os.linesep,
                                     err.__class__.__name__, err)
                        raise

    def test_bug_816(self):
        "Ensure the chi-disontinuity is properly set"
        detector = detectors.detector_factory("Pilatus 300k")
        positions = detector.get_pixel_corners()
        # y_min = positions[..., 1].min()
        y_max = positions[..., 1].max()
        # x_min = positions[..., 0].min()
        x_max = positions[..., 2].max()

        expected = {  # poni -> azimuthal range in both convention
                    (0, 0): [(0, pi / 2), (0, pi / 2)],
                    (y_max / 2, x_max / 2): [(-pi, pi), (0, 2 * pi)],
                    (y_max, 0): [(-pi / 2, 0), (3 * pi / 2, 2 * pi)],
                    (0, x_max): [(pi / 2, pi), (pi / 2, pi)],
                    (y_max, x_max): [(-pi, -pi / 2), (pi, 3 * pi / 2)],
                   }

        for poni, chi_range in expected.items():
            logger.debug("%s, %s", poni, chi_range)
            ai = AzimuthalIntegrator(0.1, *poni, detector=detector)
            chi_pi_center = ai.chiArray()
            logger.debug("disc @pi center: poni: %s; expected: %s; got: %.2f, %.2f", poni, chi_range, chi_pi_center.min(), chi_pi_center.max())
            chi_pi_corner = ai.array_from_unit(typ="corner", unit="r_m", scale=False)[1:-1, 1:-1,:, 1]
            logger.debug("disc @pi corner: poni: %s; expected: %s; got: %.2f, %.2f", poni, chi_range, chi_pi_corner.min(), chi_pi_corner.max())

            self.assertAlmostEqual(chi_pi_center.min(), chi_range[0][0], msg="chi_pi_center.min", delta=0.1)
            self.assertAlmostEqual(chi_pi_corner.min(), chi_range[0][0], msg="chi_pi_corner.min", delta=0.1)
            self.assertAlmostEqual(chi_pi_center.max(), chi_range[0][1], msg="chi_pi_center.max", delta=0.1)
            self.assertAlmostEqual(chi_pi_corner.max(), chi_range[0][1], msg="chi_pi_corner.max", delta=0.1)

            ai.reset()
            ai.setChiDiscAtZero()

            logger.debug("Updated range %s %s %s %s", chi_range[0], chi_range[1], ai.chiDiscAtPi, list(ai._cached_array.keys()))
            chi_0_center = ai.chiArray()
            logger.debug("disc @0 center: poni: %s; expected: %s; got: %.2f, %.2f", poni, chi_range[1], chi_0_center.min(), chi_0_center.max())
            chi_0_corner = ai.array_from_unit(typ="corner", unit="r_m", scale=False)[1:-1, 1:-1,:, 1]  # Discard pixel from border...
            logger.debug("disc @0 corner: poni: %s; expected: %s; got: %.2f, %.2f", poni, chi_range[1], chi_0_corner.min(), chi_0_corner.max())

            def dmin(v):
                return v - chi_range[1][0]
            def dmax(v):
                return v - chi_range[1][1]
            self.assertAlmostEqual(dmin(chi_0_center.min()), 0, msg="chi_0_center.min", delta=0.1)
            self.assertAlmostEqual(dmin(chi_0_corner.min()), 0, msg="chi_0_corner.min", delta=0.1)
            self.assertAlmostEqual(dmax(chi_0_center.max()), 0, msg="chi_0_center.max", delta=0.1)
            self.assertAlmostEqual(dmax(chi_0_corner.max()), 0, msg="chi_0_corner.max", delta=0.1)

    def test_bug_924(self):
        "Regression on spline calculation for single pixel coordinate"
        dp = detectors.detector_factory("Imxpad S10")
        aip = AzimuthalIntegrator(detector=dp)
        aip.chi(numpy.array([1, 2]), numpy.array([3, 4]))
        aip.chi(numpy.array([1]), numpy.array([3]))
        # so far, so good
        df = detectors.detector_factory("Frelon",
                                        {"splineFile": UtilsTest.getimage("frelon.spline")})
        # print(df.spline.splineFuncX(numpy.array([1, 2]), numpy.array([3, 4]), True))
        aif = AzimuthalIntegrator(detector=df)
        aif.chi(numpy.array([1, 2]), numpy.array([3, 4]))
        aif.chi(numpy.array([1]), numpy.array([3]))

    def test_bug_1275(self):
        "This bug about major sectors not taken into account when performing intgrate1d on small azimuthal sectors"
        shape = (128, 128)
        detector = detectors.Detector(100e-4, 100e-4, max_shape=shape)
        ai = AzimuthalIntegrator(detector=detector, wavelength=1e-10)
        # ai_logger.setLevel(logging.ERROR)
        ai.setFit2D(1000, shape[1] / 2, shape[0] / 2)
        data = numpy.ones(shape)
        nb_pix = ai.integrate1d_ng(data, 100).count.sum()
        self.assertAlmostEqual(nb_pix, numpy.prod(shape), msg="All pixels are counted", delta=0.01)

        delta = 45
        target = numpy.prod(shape) / 180 * delta
        ai.setChiDiscAtPi()
        angles = numpy.arange(-180, 400, 90)
        # print(angles)
        for method in [("no", "histogram", "python"),
                       ("no", "histogram", "cython"),
                       ("no", "csr", "cython"),
                       ("no", "lut", "cython"),
                       ]:
            for angle in angles:
                res0 = ai.integrate1d_ng(data, 100, azimuth_range=(angle - delta, angle + delta), method=method)
                # try:
                #     print(ai.engines[res0.method].engine.pos1_range, ai.engines[res0.method].engine.pos1_min, ai.engines[res0.method].engine.pos1_maxin, ai.engines[res0.method].engine.pos1_max)
                # except:
                #     pass
                res = res0.count.sum()
                # print("disc at π",  method, angle, res)
                if angle in (-180, 180):
                    # We expect only half of the pixel
                    self.assertLess(abs(res / target - 0.5), 0.1, f"ChiDiscAtPi with {method} at {angle} expect half of the pixels ({target}/2), got {res}")
                else:
                    self.assertLess(abs(res / target - 1), 0.1, f"ChiDiscAtPi with {method} at {angle} expect all pixels ({target}) and got {res}")

        # Now with the azimuthal integrator set with the chi discontinuity at 0
        ai.setChiDiscAtZero()
        for method in [("no", "histogram", "python"),
                       ("no", "histogram", "cython"),
                       ("no", "csr", "cython"),
                       ("no", "lut", "cython")]:
            for angle in angles:
                res0 = ai.integrate1d_ng(data, 100, azimuth_range=(angle - delta, angle + delta), method=method)
                # try:
                #     print(ai.engines[res0.method].engine.pos1_range, ai.engines[res0.method].engine.pos1_min, ai.engines[res0.method].engine.pos1_maxin, ai.engines[res0.method].engine.pos1_max)
                # except: pass
                res = res0.count.sum()
                # print("disc at 0",  method, angle, res)
                if angle in (0, 360):
                    # We expect only half of the pixel
                    self.assertLess(abs(res / target - 0.5), 0.1, f"ChiDiscAtZero with {method} at {angle} expect half of the pixels ({target}/2), got {res}")
                else:
                    self.assertLess(abs(res / target - 1), 0.1, f"ChiDiscAtZero with {method} at {angle} expect all pixel ({target}), got {res}")

    def test_bug_1421(self):
        """This bug is about geometry refinement not working with SAXS-constrains in certain conditions
        Inspired by the Recalib tutorial
        """
        from .. import geometry
        from ..calibrant import CALIBRANT_FACTORY
        from ..goniometer import SingleGeometry
        filename = UtilsTest.getimage("Pilatus1M.edf")
        with fabio.open(filename) as fimg:
            frame = fimg.data

        # Approximately the position of the beam center ...
        x = 200  # x-coordinate of the beam-center in pixels
        y = 300  # y-coordinate of the beam-center in pixels
        d = 1600  # This is the distance in mm (unit used by Fit2d)
        wl = 1e-10  # The wavelength is 1 Å

        # Definition of the detector and of the calibrant:
        pilatus = detectors.detector_factory("Pilatus1M")
        behenate = CALIBRANT_FACTORY("AgBh")
        behenate.wavelength = wl

        # Set the guessed geometry
        initial = geometry.Geometry(detector=pilatus, wavelength=wl)
        initial.setFit2D(d, x, y)
#         print(initial)
        # The SingleGeometry object (from goniometer) allows to extract automatically ring and calibrate
        sg = SingleGeometry("demo", frame, calibrant=behenate, detector=pilatus, geometry=initial)
        sg.extract_cp(max_rings=5)

        # Refine the geometry ... here in SAXS geometry, the rotation is fixed in orthogonal setup
        sg.geometry_refinement.refine2(fix=["rot1", "rot2", "rot3", "wavelength"])
        refined = sg.get_ai()

        self.assertNotEqual(initial.dist, refined.dist, "Distance got refined")
        self.assertNotEqual(initial.poni1, refined.poni1, "Poni1 got refined")
        self.assertNotEqual(initial.poni2, refined.poni2, "Poni2 got refined")
        self.assertEqual(initial.rot1, refined.rot1, "Rot1 is unchanged")
        self.assertEqual(initial.rot2, refined.rot2, "Rot2 is unchanged")
        self.assertEqual(initial.rot3, refined.rot3, "Rot3 is unchanged")
        self.assertEqual(initial.wavelength, refined.wavelength, "Wavelength is unchanged")

        sg.geometry_refinement.refine2(fix=[])
#         print(refined)
        refined2 = sg.get_ai()

        self.assertNotEqual(refined2.dist, refined.dist, "Distance got refined")
        self.assertNotEqual(refined2.poni1, refined.poni1, "Poni1 got refined")
        self.assertNotEqual(refined2.poni2, refined.poni2, "Poni2 got refined")
        self.assertNotEqual(refined2.rot1, refined.rot1, "Rot1 got refined")
        self.assertNotEqual(refined2.rot2, refined.rot2, "Rot2 got refined")
        # self.assertNotEqual(refined2.rot3, refined.rot3, "Rot3 got refined") #Rot can change or not ...
        self.assertEqual(refined2.wavelength, refined.wavelength, "Wavelength is unchanged (refine2)")
#         print(refined2)
#         raise
        sg.geometry_refinement.refine3(fix=[])
#         print(refined)
        refined2 = sg.get_ai()

        self.assertNotEqual(refined2.dist, refined.dist, "Distance got refined")
        self.assertNotEqual(refined2.poni1, refined.poni1, "Poni1 got refined")
        self.assertNotEqual(refined2.poni2, refined.poni2, "Poni2 got refined")
        self.assertNotEqual(refined2.rot1, refined.rot1, "Rot1 got refined")
        self.assertNotEqual(refined2.rot2, refined.rot2, "Rot2 got refined")
#         self.assertNotEqual(refined2.rot3, refined.rot3, "Rot3 got refined")
        self.assertNotEqual(refined2.wavelength, refined.wavelength, "Wavelength got refined (refine3)")

    def test_bug_1487(self):
        """
        Reported by Marco @ID15:
        Apparently the azimuthal range limitation is honored with CSR implementation and full-pixel splitting in pyFAI 0.20.
        at lease for integrate1d legacy.
        """
        wl = 1e-10
        ai = AzimuthalIntegrator(0.1, 0.03, 0.00, detector="Pilatus_200k", wavelength=wl)

        tth = ai.twoThetaArray()
        iso = -tth * (tth - 0.8)
        chi = ai.chiArray()
        ani = numpy.sin(4 * chi) + 1
        img = iso * ani

        npt = 10
        sector_size = 20
        out = numpy.empty((180 // sector_size, npt))
        for method in [("full", "histogram", "cython"),
                       ("full", "lut", "cython"),
                       ("full", "csr", "cython"),
                       ]:
            for idx, start in enumerate(range(-90, 90, sector_size)):
                end = start + sector_size
                res = ai.integrate1d(img, npt, method=method, azimuth_range=[start, end])
                out[idx] = res.intensity
            # print(out)
            std = out.std(axis=0)
            self.assertGreater(std.min(), 0, f"output are not all the same with {method}")

    def test_bug_1510(self):
        """
        CSR engine got systematically discarded when radial range is provided
        """
        method = ("no", "csr", "cython")
        detector = detectors.ImXPadS10()
        ai = AzimuthalIntegrator(detector=detector)
        rm = max(detector.shape) * detector.pixel1 * 1000
        img = UtilsTest.get_rng().random(detector.shape)
        ai.integrate1d(img, 5, unit="r_mm", radial_range=[0, rm], method=method)
        id_before = None
        for v in ai.engines.values():
            csre = v.engine
            id_before = id(csre)

        ai.integrate1d(img, 5, unit="r_mm", radial_range=[0, rm], method=method)
        id_after = None
        for v in ai.engines.values():
            id_after = id(v.engine)

        self.assertEqual(id_before, id_after, "The CSR engine got reset")

    def test_bug_1536(self):
        """Ensure setPyFAI accepts the output of getPyFAI()
        and that the detector description matches !
        """
        detector = detectors.Detector(5e-4, 5e-4, max_shape=(1100, 1000))
        ref = AzimuthalIntegrator(detector=detector)
        geo = ref.getPyFAI()
        obt = AzimuthalIntegrator()
        obt.setPyFAI(**geo)
        self.assertEqual(ref.detector.max_shape, obt.detector.max_shape, "max_shape matches")

        # same with get/set_config
        geo = ref.get_config()
        obt = AzimuthalIntegrator()
        obt.set_config(geo)
        self.assertEqual(ref.detector.max_shape, obt.detector.max_shape, "max_shape matches")


    def test_bug_1810(self):
        "impossible to deepcopy goniometer calibration"
        import pyFAI.control_points
        cp = pyFAI.control_points.ControlPoints(calibrant="LaB6", wavelength=1e-10)
        self.assertNotEqual(id(cp), id(copy.deepcopy(cp)), "control_points copy works and id differs")

        import pyFAI.geometryRefinement
        gr = pyFAI.geometryRefinement.GeometryRefinement([[1, 2, 3]], detector="Imxpad S10", wavelength=1e-10, calibrant="LaB6")
        self.assertNotEqual(id(gr), id(copy.deepcopy(gr)), "geometryRefinement copy works and id differs")

        import pyFAI.massif
        ary = numpy.arange(100).reshape(10, 10)
        massif = pyFAI.massif.Massif(ary)
        self.assertNotEqual(id(massif), id(copy.deepcopy(massif)), "Massif copy works and id differs")

        import pyFAI.gui.peak_picker
        pp = pyFAI.gui.peak_picker.PeakPicker(ary)
        self.assertNotEqual(id(pp), id(copy.deepcopy(pp)), "PeakPicker copy works and id differs")

        import pyFAI.calibrant
        from pyFAI.goniometer import SingleGeometry
        lab6 = pyFAI.calibrant.get_calibrant("LaB6", 1e-10)
        cp.append([[1, 2], [3, 4]], 0)
        sg = SingleGeometry("frame", ary, "frame", lambda x:x, cp, lab6, "Imxpad S10")
        self.assertNotEqual(id(sg), id(copy.deepcopy(sg)), "SingleGeometry copy works and id differs")

    def test_bug_1889(self):
        "reset cached arrays"
        ai = load({"detector": "Imxpad S10", "wavelength": 1.54e-10})
        ai.polarization(factor=0.9)
        img = numpy.empty(ai.detector.shape, "float32")
        ai.integrate2d(img, 10, 9, method=("no", "histogram", "cython"))
        ai.integrate2d(img, 10, 9, method=("bbox", "histogram", "cython"))
        ai.setChiDiscAtZero()
        ai.integrate2d(img, 10, 9, method=("no", "histogram", "cython"))
        ai.integrate2d(img, 10, 9, method=("bbox", "histogram", "cython"))
        ai.setChiDiscAtPi()

    def test_bug_1946(self):
        """
        method ("full", "CSC", "python):
        """
        from ..method_registry import IntegrationMethod
        res = IntegrationMethod.select_method(dim=1, split="full", algo="csc", impl="python", degradable=False)
        self.assertGreater(len(res), 0, "method actually exists")

    def test_bug_2072(self):
        from ..diffmap import DiffMap
        d = DiffMap()
        d.use_gpu # used to raise AttributeError
        d.use_gpu = True # used to raise AttributeError
        d.use_gpu = False
        self.assertFalse(d.use_gpu, "the implementation is actually switched")
        self.assertEqual(d.worker._method.method.dim, 1,
                         "the implementation is not assigned to the dimensionality")

    def test_bug_2151(self):
        """Some detector fail to integrate in 2D, the CSC matrix produced by cython has wrong shape.
        Faulty detectors: S10
        """
        ai = load({"detector": "imxpad_s10"})
        img = numpy.ones(ai.detector.shape)
        ai.integrate2d(img, 10, method=("full","csc","python"), unit="r_mm")
        #used to raise AssertionError assert self.size == len(indptr) - 1

    def test_bug_2525(self):
        """
        res1d_cp = copy.copy(res1d)
        used to raise TypeError: missing required positional argument
        """
        ai = load({"detector": "imxpad_s10"})
        img = numpy.ones(ai.detector.shape)
        res1d = ai.integrate1d(img, 10, unit="r_mm")

        res1d_cp = copy.copy(res1d)
        self.assertTrue(numpy.allclose(res1d.radial, res1d_cp.radial))
        self.assertTrue(numpy.allclose(res1d.intensity, res1d_cp.intensity))
        self.assertTrue(numpy.allclose(res1d.sum_signal, res1d_cp._sum_signal))
        self.assertTrue(numpy.allclose(res1d.sum_normalization, res1d_cp._sum_normalization))
        res1d_dp = copy.deepcopy(res1d)
        self.assertTrue(numpy.allclose(res1d.radial, res1d_dp.radial))
        self.assertTrue(numpy.allclose(res1d.intensity, res1d_dp.intensity))
        self.assertTrue(numpy.allclose(res1d.sum_signal, res1d_dp.sum_signal))
        self.assertTrue(numpy.allclose(res1d.sum_normalization, res1d_dp.sum_normalization))

        res2d = ai.integrate2d(img, 10, unit="r_mm")
        res2d_cp = copy.copy(res2d)
        self.assertTrue(numpy.allclose(res2d.radial, res2d_cp.radial))
        self.assertTrue(numpy.allclose(res2d.intensity, res2d_cp.intensity))
        self.assertTrue(numpy.allclose(res2d.sum_signal, res2d_cp.sum_signal))
        self.assertTrue(numpy.allclose(res2d.sum_normalization, res2d_cp.sum_normalization))
        res2d_dp = copy.deepcopy(res2d)
        self.assertTrue(numpy.allclose(res2d.radial, res2d_dp.radial))
        self.assertTrue(numpy.allclose(res2d.intensity, res2d_dp.intensity))
        self.assertTrue(numpy.allclose(res2d.sum_signal, res2d_dp.sum_signal))
        self.assertTrue(numpy.allclose(res2d.sum_normalization, res2d_dp.sum_normalization))

        ressp = ai.separate(img, 10, unit="r_mm")
        ressp_cp = copy.copy(ressp)
        self.assertTrue(numpy.allclose(ressp.bragg, ressp_cp.bragg))
        self.assertTrue(numpy.allclose(ressp.amorphous, ressp_cp.amorphous))
        self.assertTrue(numpy.allclose(ressp.sum_signal, ressp_cp.sum_signal))
        self.assertTrue(numpy.allclose(ressp.sum_normalization, ressp_cp.sum_normalization))

        ressp_dp = copy.deepcopy(ressp)
        self.assertTrue(numpy.allclose(ressp.bragg, ressp_dp.bragg))
        self.assertTrue(numpy.allclose(ressp.amorphous, ressp_dp.amorphous))
        self.assertTrue(numpy.allclose(ressp.sum_signal, ressp_dp.sum_signal))
        self.assertTrue(numpy.allclose(ressp.sum_normalization, ressp_dp.sum_normalization))

        from pyFAI.containers import SparseFrame
        sp = SparseFrame(numpy.arange(1,5),numpy.arange(4,9))
        sp._shape = (23,45)
        sp_cp = copy.copy(sp)
        self.assertTrue(numpy.allclose(sp.index, sp_cp.index))
        self.assertTrue(numpy.allclose(sp.intensity, sp_cp.intensity))
        self.assertEqual(sp.shape, sp_cp.shape)

        sp_dp = copy.deepcopy(sp)
        self.assertTrue(numpy.allclose(sp.index, sp_dp.index))
        self.assertTrue(numpy.allclose(sp.intensity, sp_dp.intensity))
        self.assertEqual(sp.shape, sp_dp.shape)

    @unittest.skipIf(UtilsTest.opencl is False, "User request to skip OpenCL tests")
    @unittest.skipUnless(ocl, "PyOpenCl is missing")
    def test_bug_2538(self):
        """ This bug is creating an infinite loop when some bins have no contributing pixels"""
        ai1 = load({"detector":"pilatus100k"})
        r = ai1.array_from_unit(unit="r_mm")
        ai1.detector.mask = r>60
        ai1.detector.mask[-1,-1] = 0 # this exposes the pixel in the corner !
        img = numpy.ones(ai1.detector.shape)
        ref = ai1.medfilt1d_ng(img, 100, unit="r_mm", method=("no","csr","cython"))
        res = ai1.medfilt1d_ng(img, 100, unit="r_mm", method=("no","csr","opencl"))
        # raise RuntimeError("infinite loop")
        self.assertTrue(numpy.allclose(ref[0], res[0]))
        self.assertTrue(numpy.allclose(ref[1], res[1]))

    def test_bug_2697(self):
        """ This hunts NaNs appearing in sum_variance in Python/Cython (OpenCL is clean)"""
        fimg = fabio.open(UtilsTest.getimage("Pilatus1M.edf"))
        ai = load(UtilsTest.getimage("Pilatus1M.poni"))
        res = numpy.isnan(ai.integrate1d(fimg.data, 300, method=("no","csr", "python"), error_model="azimuth").sum_variance).sum()
        self.assertEqual(res, 0, "No NaNs found in Python")
        res = numpy.isnan(ai.integrate1d(fimg.data, 300, method=("no","csr", "cython"), error_model="azimuth").sum_variance).sum()
        self.assertEqual(res, 0, "No NaNs found in Cython")

    def test_bug_2736(self):
        """Checks the pixel splitting with boundaries, see tutorial entitled PixelSplitting"""
        ai = load({"dist":1,
                 "poni1":2.2e-3,
                 "poni2":2.8e-3,
                 "rot3":-0.3,
                 "detector":"Detector",
                 "detector_config":{"pixel1":1e-3,
                                    "pixel2":1e-3,
                                    "max_shape":(5,5)}
                })
        ai.setChiDiscAtPi()
        pos = numpy.array(ai.array_from_unit(typ="corner", unit="r_mm", scale=True), dtype="float64")
        self.assertEqual((pos[..., 1]< -pi).sum(), 0, "No pixels below pi azim angle")
        self.assertEqual((pos[..., 1]> +pi).sum(), 0, "No pixels above pi azim angle")
        for i0 in range(pos.shape[0]):
            for i1 in range(pos.shape[1]):
                p = pos[i0, i1]
                splitPixel.recenter(p, chiDiscAtPi=True)
        self.assertEqual((pos[..., 1]< -pi).sum(), 5, "5 pixels below pi azim angle")
        self.assertEqual((pos[..., 1]> +pi).sum(), 1, "1 pixels above pi azim angle")

        # Change origin to zero
        ai.setChiDiscAtZero()
        pos = numpy.array(ai.array_from_unit(typ="corner", unit="r_mm", scale=True), dtype="float64")
        self.assertEqual((pos[..., 1]< 0).sum(), 0, "No pixels below 0 azim angle")
        self.assertEqual((pos[..., 1]> 2*pi).sum(), 0, "No pixels above 2pi azim angle")
        for i0 in range(pos.shape[0]):
            for i1 in range(pos.shape[1]):
                p = pos[i0, i1]
                splitPixel.recenter(p, chiDiscAtPi=False)
        self.assertEqual((pos[..., 1]< 0).sum(), 1, "1 pixels below pi azim angle")
        self.assertEqual((pos[..., 1]> 2*pi).sum(), 3, "3 pixels above pi azim angle")

    def test_bug_2750(self):
        """Checks a detector with a sensor config can be deep-copied"""
        ai = load({"detector":"Pilatus100k","detector_config":{"sensor":{"material":"Si","thickness":450e-6}}})
        cpy = copy.deepcopy(ai)
        self.assertEqual(ai.detector, cpy.detector)
        self.assertEqual(ai.detector.sensor, cpy.detector.sensor)

    def test_bug_2765(self):
        """Check that loading a config file with approximate sensor thickness does not emit a warning"""
        config_almost_good = {'poni_version': 2.1,
                            'dist': 1.0,
                            'poni1': 2.0,
                            'poni2': 3.0,
                            'rot1': 0.0,
                            'rot2': 0.0,
                            'rot3': 0.0,
                            'detector': 'Pilatus1M',
                            'detector_config': {'pixel1': 0.000172,
                            'pixel2': 0.000172,
                            'orientation': 3,
                            'sensor': {'material': 'Si', 'thickness': 0.00031999999999999997}}}
        config_not_good = {'poni_version': 2.1,
                            'dist': 1.0,
                            'poni1': 2.0,
                            'poni2': 3.0,
                            'rot1': 0.0,
                            'rot2': 0.0,
                            'rot3': 0.0,
                            'detector': 'Pilatus1M',
                            'detector_config': {'pixel1': 0.000172,
                            'pixel2': 0.000172,
                            'orientation': 3,
                            'sensor': {'material': 'Si', 'thickness': 0.0003}}}
        with self.assertLogs("pyFAI.detectors._common", level="WARNING") as cm:
            _ = load(config_almost_good)
            print(cm.output)
            self.assertEqual(len(cm.output), 0, "No warning when almost good")

            _ = load(config_not_good)
            print(cm.output)
            self.assertEqual(len(cm.output), 1, "Warning when not good")

    def test_bug_2904(self):
        """sensor description is not JSON serializable"""
        detector = detector_factory("RayonixMx225",
                    {
                    "pixel1": 73.242e-6,
                    "pixel2": 73.242e-6,
                    "orientation": 3,
                    "sensor": {
                        "material": "Gd2O2S",
                        "thickness": 40e-6,
                        },
                    })

        geometry = SimpleNamespace(
            dist=0.1,
            poni1=0.1,
            poni2=0.1,
            rot1=0.0,
            rot2=0.0,
            rot3=0.0,
            wavelength=1e-10,
            detector=detector,
            parallax=False,
        )
        poni = PoniFile(geometry)
        # print(poni.detector)
        poni.write(StringIO())

    def test_bug_2915(self):
        """Saving a poni file used to fail with `'dict' object has no attribute
        'as_dict'` when the detector came from a file and a sensor was added on
        top of it, which is what pyFAI-calib2 does.

        `PoniFile` rebuilds the detector from `detector_config`, where the
        sensor is a serialized dict; `NexusDetector` then kept that dict as is,
        so the next call to `get_config()` blew up while writing the file.
        """
        from ..detectors import sensors
        from ..io import ponifile
        filename = UtilsTest.getimage("WOS.h5")
        detector = detectors.NexusDetector(filename=filename)
        sensor = sensors.SensorConfig.from_dict({"material": "CdTe",
                                                 "thickness": 1000e-6})
        detector.sensor = sensor
        config = detector.get_config()
        self.assertIsInstance(config["sensor"], dict, "the sensor is serialized")

        # the dict pyFAI-calib2 builds before writing the file
        dico = {"dist": 0.1, "poni1": 0.1, "poni2": 0.1,
                "rot1": 0.0, "rot2": 0.0, "rot3": 0.0,
                "wavelength": 1e-10,
                "detector": detector.__class__.__name__,
                "detector_config": config}
        poni = ponifile.PoniFile(dico)
        self.assertIsInstance(poni.detector.sensor, sensors.SensorConfig,
                              "the rebuilt detector holds a SensorConfig")
        self.assertEqual(poni.detector.sensor, sensor, "sensor preserved")

        destination = os.path.join(UtilsTest.tempdir, "bug_2915.poni")
        with open(destination, "w") as fd:
            poni.write(fd)  # used to raise AttributeError
        with open(destination) as fd:
            content = fd.read()
        self.assertIn("CdTe", content, "the sensor is saved in the poni file")

    def test_bug_2757(self):
        """`WorkerConfig.method` has to stay immutable.

        Instances are usually built from a de-serialized JSON dictionary, where
        the method is a plain list: it was stored as such, hence mutable and
        not even hashable, which broke the lookup in the registry.
        """
        from ..io.integration_config import WorkerConfig
        from ..method_registry import Method

        wc = WorkerConfig(nbpt_rad=100, method=["full", "csr", "cython"])
        self.assertIsInstance(wc.method, Method, "a list is converted")
        self.assertEqual(hash(wc.method), hash(Method(None, "full", "csr", "cython")),
                         "hashable, hence usable as key in the registry")
        with self.assertRaises(AttributeError):
            wc.method.algo = "lut"  # used to be a plain, mutable list

        # assignment after the construction goes through the same path
        wc.method = "csr_ocl"
        self.assertEqual(wc.method, Method(None, None, "csr", "opencl"))

        # the OpenCL device belongs to `opencl_device`, not to the method
        wc = WorkerConfig(nbpt_rad=100, method=Method(1, "full", "csr", "opencl", (0, 1)))
        self.assertIsNone(wc.method.target, "the target is moved out of the method")
        self.assertEqual(wc.opencl_device, (0, 1), "and stored in its own field")

        # round-trip through a JSON-like dictionary
        dico = wc.as_dict()
        self.assertEqual(dico["method"], ("full", "csr", "opencl"),
                         "the serialized format is unchanged")
        self.assertEqual(WorkerConfig.from_dict(dico).method, wc.method)

    def test_bug_3023(self):
        """`ControlPoints.append` has to accept numpy arrays (#3023) and not alias its input"""
        from ..control_points import ControlPoints

        pts = numpy.array([[1., 2.], [3., 4.]])
        cp = ControlPoints()
        cp.append(pts, ring=0)
        cp.append(pts[:1], ring=1)
        cp.append(numpy.zeros((0, 2)), ring=2)
        self.assertEqual(cp.getList(), [[1., 2., 0], [3., 4., 0], [1., 2., 1]])
        pts[0, 0] = 99  # no aliasing
        self.assertEqual(cp.getList()[0][0], 1.)

        lst = [[5., 6.]]
        cp.append(lst, ring=3)
        lst[0][0] = 99
        self.assertEqual(cp.getList()[-1][0], 5., "no aliasing of lists either")

    def test_bug_2958(self):
        """Pixels just below the lower bound of a range must not end in the first bin (#2958)"""
        shape = (200, 200)
        ai = AzimuthalIntegrator(dist=0.1, poni1=0.05, poni2=0.05, wavelength=1e-10,
                                 detector=detectors.Detector(5e-4, 5e-4, max_shape=shape))
        img = numpy.ones(shape, dtype=numpy.float32)
        tth = ai.center_array(shape, unit="2th_deg")
        chi = ai.center_array(shape, unit="chi_deg")
        azimuth_range = (70, 110)
        radial_range = (10, 20)
        sector = numpy.count_nonzero((tth < 30) & (chi >= azimuth_range[0]) & (chi <= azimuth_range[1]))
        ring = numpy.histogram(tth, 2, range=radial_range)[0]

        for split in ("no", "bbox"):
            for algo, impl in (("histogram", "python"), ("histogram", "cython"),
                               ("csr", "cython"), ("csr", "python"),
                               ("csc", "cython"), ("lut", "cython")):
                if (split, impl, algo) == ("bbox", "python", "histogram"):
                    continue  # does not exist
                method = (split, algo, impl)
                # bounding boxes overlapping with the border of the range are counted as well
                rtol = 1e-6 if split == "no" else 0.05
                with self.subTest(method=method, axis="azimuthal"):
                    kwargs = {"radial_range": (0, 30), "azimuth_range": azimuth_range, "unit": "2th_deg",
                              "polarization_factor": 1.0, "method": method}
                    res1d = ai.integrate1d(img, 50, **kwargs)
                    res2d = ai.integrate2d(img, 50, 1, **kwargs)
                    numpy.testing.assert_allclose(res2d.count.sum(), sector, rtol=rtol)
                    numpy.testing.assert_allclose(res2d.intensity[0], res1d.intensity, rtol=5e-3)
                with self.subTest(method=method, axis="radial"):
                    kwargs = {"radial_range": radial_range, "unit": "2th_deg", "method": method}
                    numpy.testing.assert_allclose(ai.integrate1d(img, 2, **kwargs).count, ring, rtol=rtol)
                    numpy.testing.assert_allclose(ai.integrate2d(img, 2, 1, **kwargs).count[0], ring, rtol=rtol)

        # low-level histograms: no value belongs to [-0.5, 0[
        pos = numpy.array([-0.5, 0.5, 1.5])
        weights = numpy.ones_like(pos)
        for function in (histogram._histogram_omp, histogram._histogram_nomp):
            with self.subTest(function=function.__name__):
                self.assertEqual(list(function(pos, weights, 2, bin_range=(0, 2))[2]), [1, 1])

class TestBug1703(unittest.TestCase):
    """
    Check the normalization affect properly the propagated errors/intensity
    """

    @classmethod
    def setUpClass(cls):
        pix = 100e-6
        shape = (1024, 1024)
        npt = 1000
        wl = 1e-10
        I0 = 1e2
        unit = "q_nm^-1"
        cls.kwargs = {"npt":npt,
         "correctSolidAngle":False,
         "polarization_factor":None,
         "safe":False,
         "unit": unit
         }
        cls.methods = [("no", "csr", "python"),  # Those methods should be passing this test
                       # ("no", "csr", "cython"),  # Known broken
                       # ("no", "csr", "opencl"),  # Known broken
                       ]
        detector = detectors.Detector(pix, pix)
        detector.shape = detector.max_shape = shape

        ai_init = {"dist":1.0,
           "poni1":0.0,
           "poni2":0.0,
           "rot1":-0.05,
           "rot2":+0.05,
           "rot3":0.0,
           "detector":detector,
           "wavelength":wl}
        cls.ai = AzimuthalIntegrator(**ai_init)

        cls.q = numpy.linspace(0, cls.ai.array_from_unit(unit=unit).max(), npt)
        cls.I = I0 / (1 + cls.q ** 2)
        img_theo = cls.ai.calcfrom1d(cls.q, cls.I, dim1_unit=unit,
                         correctSolidAngle=True,
                         polarization_factor=None)
        cls.img = UtilsTest.get_rng().poisson(img_theo)

    @classmethod
    def tearDownClass(cls):
        cls.kwargs = cls.img = cls.methods = None
        cls.q = cls.I = None

    def test_integration(self):
        factor = 1e-4
        for method in self.methods:
            k = self.kwargs.copy()
            k["method"] = method
            ka = k.copy()
            ka["error_model"] = "azimuthal"
            kp = k.copy()
            kp["error_model"] = "poisson"
            res_azim_1 = self.ai.integrate1d(self.img, **ka)
            res_azim_f = self.ai.integrate1d(self.img, normalization_factor=factor, **ka)
            res_pois_f = self.ai.integrate1d(self.img, normalization_factor=factor, **kp)
            res_pois_1 = self.ai.integrate1d(self.img, **kp)
            # Check the intensity
            self.assertLess(mathutil.rwp(res_pois_1, (self.q, self.I), scale=1), 5, f"intensity Poisson, unscaled, {method}")
            self.assertLess(mathutil.rwp(res_pois_f, (self.q, self.I), scale=factor), 5, f"intensity Poisson, scaled, {method}")
            self.assertLess(mathutil.rwp(res_azim_1, (self.q, self.I), scale=1), 5, f"intensity Azimuthal, unscaled, {method}")
            self.assertLess(mathutil.rwp(res_azim_f, (self.q, self.I), scale=factor), 5, f"intensity Azimuthal, unscaled, {method}")

            self.assertLess(mathutil.rwp((res_pois_1[0], res_pois_1[2]), (res_pois_1[0], res_pois_1[2]), scale=1), 5, f"sigma Poisson, unscaled, {method}")
            self.assertLess(mathutil.rwp((res_pois_f[0], res_pois_f[2]), (res_pois_1[0], res_pois_1[2]), scale=factor), 5, f"sigma Poisson, scaled, {method}")
            self.assertLess(mathutil.rwp((res_azim_1[0], res_azim_1[2]), (res_pois_1[0], res_pois_1[2]), scale=1), 5, f"sigma Azimuthal, unscaled, {method}")
            self.assertLess(mathutil.rwp((res_azim_f[0], res_azim_f[2]), (res_pois_1[0], res_pois_1[2]), scale=factor), 5, f"sigma Azimuthal, unscaled, {method}")


class TestBug2953(unittest.TestCase):
    """#2953: the sensor efficiency (`absorption`) is never computed from `Detector.sensor`"""
    SHAPE = (200, 200)
    THICKNESS = 450e-6  # m
    WAVELENGTH = 1e-10  # m, i.e. 12.398 keV
    ENERGY = 12.398419843320026  # keV

    @classmethod
    def setUpClass(cls):
        cls.sensor = sensors.SensorConfig("Si", cls.THICKNESS)
        cls.detector = detectors.Detector(500e-6, 500e-6, max_shape=cls.SHAPE, sensor=cls.sensor)
        cls.ai = AzimuthalIntegrator(dist=0.030, poni1=0.050, poni2=0.050,
                                     detector=cls.detector, wavelength=cls.WAVELENGTH)
        tth = cls.ai.center_array(cls.SHAPE, unit="2th_rad")
        mu = sensors.Si_MATERIAL.mu(cls.ENERGY, unit="m^-1")
        cls.eta = (1 - numpy.exp(-mu * cls.THICKNESS / numpy.cos(tth))).astype("float32")
        # noise-free image, as the sensor would record it
        cls.img = (1e5 * cls.ai.solidAngleArray(cls.SHAPE)
                   * cls.ai.polarization(cls.SHAPE, factor=1.0) * cls.eta).astype("float32")
        cls.ai.enable_parallax()  # the sensor efficiency comes with the parallax correction
        cls.kw = {"method": ("no", "csr", "cython"), "correctSolidAngle": True,
                  "polarization_factor": 1.0, "unit": "2th_deg"}

    @classmethod
    def tearDownClass(cls):
        cls.sensor = cls.detector = cls.ai = cls.eta = cls.img = cls.kw = None

    @staticmethod
    def spread(values):
        "relative peak-to-peak spread of a profile"
        values = values[numpy.isfinite(values) & (values > 0)]
        return (values.max() - values.min()) / values.mean()

    @classmethod
    def profile2d(cls, res):
        "azimuthal mean of the radial columns which are fully populated"
        full = (res.intensity > 0).all(axis=0)
        return res.intensity[:, full].mean(axis=0)

    def test_builtin_sensor(self):
        "point 1: built-in detectors know their sensor"
        det = detectors.Pilatus1M()
        self.assertIsNotNone(det.sensor, "Pilatus1M.sensor is defined")
        self.assertEqual(det.sensor.material.name, "Si")
        self.assertEqual(det.sensor.thickness, 320e-6)
        self.assertEqual(detectors.Eiger2_4M().sensor, sensors.SensorConfig("Si", 450e-6))
        self.assertEqual(detectors.PilatusCdTe1M().sensor, sensors.SensorConfig("CdTe", 1000e-6))
        self.assertIsNone(detectors.Detector(75e-6, 75e-6).sensor, "unknown detector has no sensor")
        # explicit sensor wins, instances do not share their sensor
        thick = sensors.SensorConfig("Si", 1000e-6)
        self.assertEqual(detectors.Pilatus1M(sensor=thick).sensor, thick)
        self.assertIsNot(detectors.Pilatus1M().sensor, detectors.Pilatus1M().sensor)
        # configuration saved without sensor (old PONI file) gets the default
        det = detector_factory("Pilatus1M", {"pixel1": 172e-6, "pixel2": 172e-6})
        self.assertEqual(det.sensor, sensors.SensorConfig("Si", 320e-6))

    def test_efficiency_array(self):
        "point 2: with parallax, the integrator computes the per-pixel efficiency, cached and with checksum"
        eff = self.ai.sensor_efficiency(self.SHAPE)
        self.assertEqual(eff.shape, self.SHAPE)
        self.assertTrue(numpy.allclose(eff, self.eta, rtol=1e-3), "matches 1-exp(-mu.t/cos(2theta))")
        self.assertIs(self.ai.sensor_efficiency(self.SHAPE), eff, "array is cached")
        arr, crc = self.ai.sensor_efficiency(self.SHAPE, with_checksum=True)
        self.assertIs(arr, eff)
        self.assertEqual(crc, crc32(eff), "checksum provided")

    def test_efficiency_needs_parallax(self):
        "point 2: the efficiency is only available when the parallax is activated"
        ai = AzimuthalIntegrator(dist=0.030, wavelength=self.WAVELENGTH, detector=self.detector)
        self.assertIsNone(ai.sensor_efficiency(self.SHAPE), "sensor known but no parallax")
        ai.enable_parallax()
        self.assertIsNotNone(ai.sensor_efficiency(self.SHAPE))
        ai.enable_parallax(False)
        self.assertIsNone(ai.sensor_efficiency(self.SHAPE), "parallax disabled again")

    def test_integrate1d(self):
        "point 3: `correct_absorption` is None by default: follows the parallax; can be forced"
        res = self.ai.integrate1d_ng(self.img, 100, **self.kw)
        self.assertLess(self.spread(res.intensity), 0.02, "parallax enabled: corrected by default")
        res = self.ai.integrate1d_ng(self.img, 100, correct_absorption=False, **self.kw)
        self.assertGreater(self.spread(res.intensity), 0.05, "correction disabled")
        ai = AzimuthalIntegrator(dist=0.030, poni1=0.050, poni2=0.050,
                                 detector=self.detector, wavelength=self.WAVELENGTH)
        res = ai.integrate1d_ng(self.img, 100, **self.kw)
        self.assertGreater(self.spread(res.intensity), 0.05, "no parallax: not corrected by default")

    def test_medfilt1d(self):
        "point 3: `medfilt1d_ng` follows the same rule for `correct_absorption`"
        kw = {k: v for k, v in self.kw.items() if k != "method"}
        res = self.ai.medfilt1d_ng(self.img, 100, **kw)
        self.assertLess(self.spread(res.intensity), 0.02, "parallax enabled: corrected by default")
        res = self.ai.medfilt1d_ng(self.img, 100, correct_absorption=False, **kw)
        self.assertGreater(self.spread(res.intensity), 0.05, "correction disabled")

    def test_integrate_radial(self):
        "point 3: `integrate_radial` follows the same rule; I(chi) is flat here, so the level is checked"
        kw = {"correctSolidAngle": True, "polarization_factor": 1.0, "radial_unit": "2th_deg",
              "unit": "chi_deg", "method": ("no", "csr", "cython")}
        res = self.ai.integrate_radial(self.img, 36, 100, **kw)
        self.assertAlmostEqual(res.intensity.mean() / 1e5, 1.0, delta=0.01, msg="parallax enabled: corrected by default")
        res = self.ai.integrate_radial(self.img, 36, 100, correct_absorption=False, **kw)
        self.assertLess(res.intensity.mean() / 1e5, 0.97, "correction disabled")
        res = self.ai.integrate_radial(self.img, 36, 100, absorption=self.eta, correct_absorption=False, **kw)
        self.assertAlmostEqual(res.intensity.mean() / 1e5, 1.0, delta=0.01, msg="explicit array")

    def test_multi_geometry(self):
        "point 3: `MultiGeometry` follows the same rule, and lets `correct_absorption` be forced"
        ais = []
        for poni1 in (0.050, 0.052):
            ai = AzimuthalIntegrator(dist=0.030, poni1=poni1, poni2=0.050,
                                     detector=self.detector, wavelength=self.WAVELENGTH)
            ai.enable_parallax()
            ais.append(ai)
        mg = MultiGeometry(ais, unit="2th_deg", radial_range=(5, 50), azimuth_range=(-180, 180), threadpoolsize=0)
        imgs = [self.img, self.img]  # the 2nd geometry is shifted by 2mm, the efficiency stays close
        res = mg.integrate1d(imgs, 100, polarization_factor=1.0)
        self.assertLess(self.spread(res.intensity), 0.02, "parallax enabled: corrected by default")
        res = mg.integrate1d(imgs, 100, polarization_factor=1.0, correct_absorption=False)
        self.assertGreater(self.spread(res.intensity), 0.05, "correction disabled")
        res = mg.integrate2d(imgs, 100, 36, polarization_factor=1.0)
        self.assertLess(self.spread(self.profile2d(res)), 0.02, "2D: corrected by default")
        res = mg.integrate2d(imgs, 100, 36, polarization_factor=1.0, correct_absorption=False)
        self.assertGreater(self.spread(self.profile2d(res)), 0.05, "2D: correction disabled")

    def test_worker_config(self):
        "point 3: `Worker` follows the parallax, and `correct_absorption` is persisted in `WorkerConfig`"
        worker = Worker(self.ai, shapeIn=self.SHAPE, shapeOut=(1, 100), unit="2th_deg",
                        method=("no", "csr", "cython"))
        worker.polarization_factor = 1.0
        self.assertIsNone(worker.correct_absorption)
        self.assertLess(self.spread(worker.process(self.img)[:, 1]), 0.02, "parallax enabled: corrected by default")
        config = worker.get_worker_config()
        self.assertIsNone(config.correct_absorption)

        def reload(config):
            "save and reload the configuration, like a JSON file would"
            with tempfile.TemporaryDirectory() as tmp:
                filename = os.path.join(tmp, "worker.json")
                config.save(filename)
                with open(filename) as fd:
                    saved = json.load(fd)
                return saved, WorkerConfig.from_file(filename)

        saved, config = reload(config)
        self.assertTrue(saved["poni"]["parallax"], "parallax and its sensor are in the poni")
        new = Worker()
        new.set_config(config)
        self.assertIsNotNone(new.ai.parallax, "parallax restored")
        self.assertLess(self.spread(new.process(self.img)[:, 1]), 0.02, "restored worker corrects")

        worker.correct_absorption = False
        self.assertGreater(self.spread(worker.process(self.img)[:, 1]), 0.05, "correction disabled")
        saved, config = reload(worker.get_worker_config())
        self.assertIs(saved["correct_absorption"], False)
        new = Worker()
        new.set_config(config)
        self.assertIs(new.correct_absorption, False)
        self.assertGreater(self.spread(new.process(self.img)[:, 1]), 0.05, "disabled correction survives the persistence")

        saved.pop("correct_absorption")  # configuration written before the option existed
        old = Worker()
        old.set_config(WorkerConfig.from_dict(saved))
        self.assertIsNone(old.correct_absorption)

    def test_diffmap_options(self):
        "point 3: diff_map has --correct-absorption/--no-correct-absorption, stored in the configuration"
        for flag, expected in (([], None), (["--correct-absorption"], True), (["--no-correct-absorption"], False)):
            options, config = DiffMap().parse(flag, with_config=True)
            self.assertIs(options.correct_absorption, expected, flag)
            self.assertIs(config.ai.correct_absorption, expected, flag)

    def test_fiber(self):
        "point 3: fiber integration (same preprocessing): default follows the parallax, can be forced, explicit array"
        fi = FiberIntegrator(dist=0.030, poni1=0.050, poni2=0.050,
                             detector=self.detector, wavelength=self.WAVELENGTH)
        fi.enable_parallax()
        kw = {"npt_ip": 60, "npt_oop": 60, "method": ("no", "histogram", "cython"),
              "correctSolidAngle": True, "polarization_factor": 1.0}

        def flat(result):
            intensity = result.intensity
            return self.spread(intensity[numpy.isfinite(intensity)])

        self.assertLess(flat(fi.integrate2d_fiber(self.img, **kw)), 0.02, "2D: corrected by default")
        self.assertLess(flat(fi.integrate2d_fiber(self.img, correct_absorption=True, **kw)), 0.02, "2D: forced")
        self.assertGreater(flat(fi.integrate2d_fiber(self.img, correct_absorption=False, **kw)), 0.05, "2D: disabled")
        res = fi.integrate2d_fiber(self.img, absorption=self.eta, correct_absorption=False, **kw)
        self.assertLess(flat(res), 0.02, "2D: explicit array")
        kw1d = {"vertical_integration": True, **kw}
        self.assertLess(flat(fi.integrate_fiber(self.img, **kw1d)), 0.02, "1D: corrected by default")
        self.assertGreater(flat(fi.integrate_fiber(self.img, correct_absorption=False, **kw1d)), 0.05, "1D: disabled")
        # without parallax: no correction by default
        fi.enable_parallax(False)
        self.assertGreater(flat(fi.integrate2d_fiber(self.img, **kw)), 0.05, "no parallax")

    def test_multi_geometry_fiber(self):
        "point 3: `MultiGeometryFiber` follows the same rule"
        fis = []
        imgs = []
        for poni1 in (0.050, 0.052):
            fi = FiberIntegrator(dist=0.030, poni1=poni1, poni2=0.050,
                                 detector=self.detector, wavelength=self.WAVELENGTH)
            fi.enable_parallax()
            fis.append(fi)
            # each image is simulated with the efficiency of its own geometry
            imgs.append((1e5 * fi.solidAngleArray(self.SHAPE) * fi.polarization(self.SHAPE, factor=1.0)
                         * fi.sensor_efficiency(self.SHAPE)).astype("float32"))
        mg = MultiGeometryFiber(fis, unit=("qip_nm^-1", "qoop_nm^-1"), threadpoolsize=0)
        kw = {"npt_ip": 60, "npt_oop": 60, "polarization_factor": 1.0}

        def flat(result):
            intensity = result.intensity
            return self.spread(intensity[numpy.isfinite(intensity)])

        self.assertLess(flat(mg.integrate2d_fiber(imgs, **kw)), 0.02, "corrected by default")
        self.assertGreater(flat(mg.integrate2d_fiber(imgs, correct_absorption=False, **kw)), 0.05, "disabled")

    def test_worker_fiber_config(self):
        "point 3: `WorkerFiber` follows the parallax, and `correct_absorption` is persisted in `WorkerFiberConfig`"
        fi = FiberIntegrator(dist=0.030, poni1=0.050, poni2=0.050,
                             detector=self.detector, wavelength=self.WAVELENGTH)
        fi.enable_parallax()
        worker = WorkerFiber(fi, shapeIn=self.SHAPE, npt_oop=60, npt_ip=60, method=("no", "histogram", "cython"))
        worker.polarization_factor = 1.0

        def flat(worker):
            intensity = worker.process(self.img)
            return self.spread(intensity[numpy.isfinite(intensity)])

        self.assertIsNone(worker.correct_absorption)
        self.assertLess(flat(worker), 0.02, "parallax enabled: corrected by default")
        worker.correct_absorption = False
        self.assertGreater(flat(worker), 0.05, "correction disabled")
        with tempfile.TemporaryDirectory() as tmp:
            filename = os.path.join(tmp, "worker_fiber.json")
            worker.get_worker_config().save(filename)
            with open(filename) as fd:
                self.assertIs(json.load(fd)["correct_absorption"], False)
            config = WorkerFiberConfig.from_file(filename)
        new = WorkerFiber()
        new.set_config(config)
        self.assertIs(new.correct_absorption, False)
        self.assertGreater(flat(new), 0.05, "disabled correction survives the persistence")
        new.correct_absorption = None
        self.assertLess(flat(new), 0.02, "automatic: parallax restored from the poni")

    def test_sigma_clip(self):
        "point 3: `sigma_clip` follows the same rule for `correct_absorption`"
        # sigma_clip needs an error model to get a meaningful result
        res = self.ai.sigma_clip(self.img, 100, error_model="poisson", **self.kw)
        self.assertLess(self.spread(res.intensity), 0.02, "parallax enabled: corrected by default")
        res = self.ai.sigma_clip(self.img, 100, error_model="poisson", correct_absorption=False, **self.kw)
        self.assertGreater(self.spread(res.intensity), 0.05, "correction disabled")

    def test_sigma_clip_without_variance(self):
        "sigma_clip needs the variance: without it, falls back on a poissonian model and warns loudly"
        with self.assertLogs(level="WARNING") as logs:
            res = self.ai.sigma_clip(self.img, 100, **self.kw)
        self.assertIn("POISSONIAN", "\n".join(logs.output))
        ref = self.ai.sigma_clip(self.img, 100, error_model="poisson", **self.kw)
        self.assertTrue(numpy.allclose(res.intensity, ref.intensity), "same as the explicit poissonian model")
        self.assertLess(self.spread(res.intensity), 0.02)

    def test_injected_efficiency(self):
        "point 3: without parallax, the efficiency can be injected (and cached) and used with correct_absorption=True"
        ai = AzimuthalIntegrator(dist=0.030, poni1=0.050, poni2=0.050,
                                 detector=detectors.Detector(500e-6, 500e-6, max_shape=self.SHAPE),
                                 wavelength=self.WAVELENGTH)
        self.assertIsNone(ai.sensor_efficiency(self.SHAPE))
        ai.set_sensor_efficiency(self.eta)
        self.assertTrue(numpy.array_equal(ai.sensor_efficiency(self.SHAPE), self.eta))
        eff, crc = ai.sensor_efficiency(self.SHAPE, with_checksum=True)
        self.assertEqual(crc, crc32(eff))
        self.assertIs(ai.__copy__().sensor_efficiency(self.SHAPE), eff, "copied with the geometry")
        res = ai.integrate1d_ng(self.img, 100, **self.kw)
        self.assertGreater(self.spread(res.intensity), 0.05, "no parallax: not corrected by default")
        res = ai.integrate1d_ng(self.img, 100, correct_absorption=True, **self.kw)
        self.assertLess(self.spread(res.intensity), 0.02, "forced correction with the injected array")
        with self.assertRaises(RuntimeError):
            ai.sensor_efficiency((10, 10))
        ai.set_sensor_efficiency(None)
        self.assertIsNone(ai.sensor_efficiency(self.SHAPE))

    def test_efficiency_dropped_on_reset(self):
        "point 2: the efficiency is cached, so it is dropped when the geometry changes (better absent than wrong)"
        ai = AzimuthalIntegrator(dist=0.030, poni1=0.050, poni2=0.050,
                                 detector=self.detector, wavelength=self.WAVELENGTH)
        ai.set_sensor_efficiency(self.eta)
        self.assertIsNotNone(ai.sensor_efficiency(self.SHAPE))
        ai.dist = 0.05
        self.assertIsNone(ai.sensor_efficiency(self.SHAPE), "injected array dropped with the geometry")
        ai.enable_parallax()
        eff = ai.sensor_efficiency(self.SHAPE)
        ai.dist = 0.03
        self.assertIsNot(ai.sensor_efficiency(self.SHAPE), eff, "calculated array regenerated")
        ai.set_sensor_efficiency(self.eta)
        self.assertIs(ai.sensor_efficiency(self.SHAPE), ai.sensor_efficiency(self.SHAPE))
        self.assertTrue(numpy.array_equal(ai.sensor_efficiency(self.SHAPE), self.eta), "injected wins over parallax")

    def test_warning_without_parallax(self):
        "point 3: warn when the correction is requested but the efficiency is unknown"
        ai = AzimuthalIntegrator(dist=0.030, wavelength=self.WAVELENGTH, detector=self.detector)
        with self.assertLogs(level="WARNING"):
            ai.integrate1d_ng(self.img, 100, correct_absorption=True, **self.kw)

    def test_integrate2d(self):
        "point 4: integrate2d_ng accepts `absorption` and `correct_absorption`"
        res = self.ai.integrate2d_ng(self.img, 100, 36, absorption=self.eta, **self.kw)
        self.assertLess(self.spread(self.profile2d(res)), 0.02, "absorption=")
        res = self.ai.integrate2d_ng(self.img, 100, 36, **self.kw)
        self.assertLess(self.spread(self.profile2d(res)), 0.02, "parallax enabled: corrected by default")
        res = self.ai.integrate2d_ng(self.img, 100, 36, correct_absorption=False, **self.kw)
        self.assertGreater(self.spread(self.profile2d(res)), 0.05, "correction disabled")


def suite():
    loader = unittest.defaultTestLoader.loadTestsFromTestCase
    testsuite = unittest.TestSuite()
    testsuite.addTest(loader(TestBug170))
    testsuite.addTest(loader(TestBug211))
    testsuite.addTest(loader(TestBugRegression))
    testsuite.addTest(loader(TestBug1703))
    testsuite.addTest(loader(TestBug2953))
    return testsuite


if __name__ == '__main__':
    runner = unittest.TextTestRunner()
    runner.run(suite())
