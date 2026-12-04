#!/usr/bin/env python
#
#    Project: Azimuthal integration
#             https://github.com/silx-kit/pyFAI
#
#    Copyright (C) 2015-2025 European Synchrotron Radiation Facility, Grenoble, France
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

"""
tests units, used to generate geometries
"""

__author__ = "Jérôme Kieffer"
__contact__ = "Jerome.Kieffer@ESRF.eu"
__license__ = "MIT"
__copyright__ = "European Synchrotron Radiation Facility, Grenoble, France"
__date__ = "24/11/2026"

import copy
import logging
import subprocess
import sys
import textwrap
import unittest

import numpy

from .. import load, units
from .utilstest import UtilsTest

logger = logging.getLogger(__name__)


class TestUnits(unittest.TestCase):
    def test_corner(self):
        ai = load({"detector": "Imxpad S10"})
        res = ai.array_from_unit(typ="corner", unit=("chi_rad"))
        # no fast path, just checks numexpr gives correct values.
        self.assertTrue(numpy.allclose(res[..., 0], res[..., 1]), "numexpr formula OK")

    def test_all(self):
        rng = UtilsTest.get_rng()
        shape = (9, 11)
        x = rng.uniform(-2, 2, shape)
        y = rng.uniform(-2, 2, shape)
        z = rng.uniform(0.1, 2, shape)
        λ = rng.uniform(1e-11, 1e-9, shape)
        for k, u in units.ANY_UNITS.items():
            if (callable(u._equation_np)
                and callable(u._equation_ne)):
                ref = u._equation_np(x, y, z, λ)
                obt = u._equation_ne(x, y, z, λ)
                delta = abs(ref - obt).max()
                self.assertTrue(
                    numpy.allclose(ref, obt),
                    f"Equation and formula do NOT match for {k}: Δ_max={delta:.2g}",
                )
                if delta:
                    logger.warning(
                        f"Equation and formula almost match but not perfectly for {k}: Δ_max={delta:.2g}"
                    )
    def test_regression_2621(self):
        """units which are copied are not the same as before."""
        q0 = units.to_unit("q_nm^-1")
        q1 = copy.copy(q0)
        q2 = copy.deepcopy(q0)
        self.assertEqual(q0,q1)
        self.assertEqual(q1,q2)
        self.assertEqual(q0,q2)

    def test_bug_3003(self):
        """#3003: units are shared singletons, their numexpr formula must be usable from several threads.

        Each thread has its own geometry, only the unit is shared. Runs in a subprocess since a
        heap corruption kills the interpreter.
        """
        script = textwrap.dedent("""
            import threading
            from pyFAI.detectors import Detector
            from pyFAI.geometry import Geometry

            def worker():
                for _ in range(300):
                    geo = Geometry(dist=0.1, wavelength=1e-10,
                                   detector=Detector(1e-4, 1e-4, max_shape=(30, 30)))
                    geo.center_array(unit="q_nm^-1")

            threads = [threading.Thread(target=worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            """)
        proc = subprocess.run([sys.executable, "-c", script], env=UtilsTest.get_test_env(),
                              capture_output=True, text=True, timeout=600)
        self.assertEqual(proc.returncode, 0, msg=f"#3003: return code {proc.returncode}\n{proc.stderr[-2000:]}")

    def test_linearize_units(self):
        """#3010: non-linear radial units expose the metadata needed to re-linearize them"""
        import numexpr
        from ..geometry import Geometry
        from ..detectors import Detector
        geo = Geometry(dist=0.1, wavelength=1e-10,
                       detector=Detector(1e-4, 1e-4, max_shape=(30, 30)))
        for name in ('log10(q.m)_None', 'log(q.nm)_None', 'log(1+q.nm)_None', 'log(1+q.A)_None',
                     'arcsinh(q.nm)_None', 'arcsinh(q.A)_None'):
            with self.subTest(unit=name):
                unit = units.to_unit(name)
                extra = dict(unit.extra_parameters)
                self.assertIn("linear_unit", extra, f"{name} exposes its linear unit")
                self.assertIn("linearize_formula", extra, f"{name} exposes its linearization formula")
                lin_unit = units.to_unit(extra["linear_unit"])
                ldict = {"radial": geo.center_array(unit=unit)}
                ldict.update(extra)
                linear = numexpr.evaluate(extra["linearize_formula"], local_dict=ldict)
                ref = geo.center_array(unit=lin_unit)
                self.assertTrue(numpy.allclose(linear, ref, rtol=1e-6), f"{name} re-linearizes to {lin_unit}")


def suite():
    loader = unittest.defaultTestLoader.loadTestsFromTestCase
    testsuite = unittest.TestSuite()
    testsuite.addTest(loader(TestUnits))
    return testsuite


if __name__ == "__main__":
    runner = unittest.TextTestRunner()
    runner.run(suite())
