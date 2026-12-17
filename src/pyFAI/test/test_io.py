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

"test suite for input/output stuff"

__author__ = "Jérôme Kieffer"
__contact__ = "Jerome.Kieffer@ESRF.eu"
__license__ = "MIT"
__copyright__ = "European Synchrotron Radiation Facility, Grenoble, France"
__date__ = "02/12/2026"

import logging
import os
import pathlib
import shutil
import sys
import threading
import time
import unittest

import fabio
import h5py
import numpy

try:
    import hdf5plugin
except ImportError:
    hdf5plugin = None

from .. import io
from ..integrator import azimuthal as azimuthalIntegrator
from ..containers import SolidAngleCorrection
from ..io import spots
from ..io.ponifile import PoniFile
from .utilstest import UtilsTest

logger = logging.getLogger(__name__)
pyFAI = sys.modules["pyFAI"]


class TestPoniFileCopyWith(unittest.TestCase):
    """A PoniFile is immutable: `with_*` derives a new object from an existing one"""

    def build(self):
        return PoniFile({"poni_version": 2.1, "dist": 0.1,
                         "poni1": 0.01, "poni2": 0.02,
                         "rot1": 0.0, "rot2": 0.0, "rot3": 0.0,
                         "wavelength": 1e-10,
                         "detector": "Detector",
                         "detector_config": {"pixel1": 1e-4, "pixel2": 1e-4,
                                             "orientation": 3}})

    def test_with_params(self):
        """Several parameters at once, the original object being left untouched"""
        poni = self.build()
        new = poni.with_params(dist=0.5, rot1=1e-3)
        self.assertIsNot(new, poni, "a new object is returned")
        self.assertEqual(new.dist, 0.5, "dist is replaced")
        self.assertEqual(new.rot1, 1e-3, "rot1 is replaced")
        self.assertEqual(new.poni1, poni.poni1, "the other parameters are kept")
        self.assertEqual(poni.dist, 0.1, "the original object is unchanged")
        self.assertIs(new.detector, poni.detector, "the detector is shared")

    def test_with_single(self):
        """One method per geometry parameter"""
        poni = self.build()
        for name, value in (("dist", 0.42), ("poni1", 0.11), ("poni2", 0.12),
                            ("rot1", 0.01), ("rot2", 0.02), ("rot3", 0.03),
                            ("wavelength", 2e-10)):
            new = getattr(poni, f"with_{name}")(value)
            self.assertEqual(getattr(new, name), value, f"{name} is replaced")
            self.assertNotEqual(getattr(poni, name), value, f"{name} unchanged in the original")

    def test_unknown_param(self):
        """A keyword which is not a geometry parameter is refused"""
        poni = self.build()
        self.assertRaises(KeyError, poni.with_params, detector="Pilatus1M")
        self.assertRaises(KeyError, poni.with_params, dist=0.5, unknown=1)


class TestPoniFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls)->None:
        super().setUpClass()
        cls.ponifile = UtilsTest.getimage("Pilatus1M.poni")


    @classmethod
    def tearDownClass(cls)->None:
        super().tearDownClass()
        cls.ponifile = None

    def test_filename(self):
        poni = PoniFile(self.ponifile)
        self.assertAlmostEqual(poni.wavelength, 1e-10, msg="wavelength matches")
        self.assertAlmostEqual(poni.dist, 1.6, places=1, msg="dist matches")

    def test_path(self):
        poni = PoniFile(pathlib.Path(self.ponifile))
        self.assertAlmostEqual(poni.wavelength, 1e-10, msg="wavelength matches")
        self.assertAlmostEqual(poni.dist, 1.6, places=1, msg="dist matches")

    def test_write(self):
        poni = PoniFile(self.ponifile)
        test_file1 = os.path.join(UtilsTest.tempdir, "test1.poni")
        test_file2 = os.path.join(UtilsTest.tempdir, "test2.poni")
        with open(test_file1, "w", encoding="utf-8") as fd:
            poni.write(fd, comments="lorem ipsus")
        with open(test_file1, "r") as fd:
            content1 = fd.readlines()
        self.assertTrue("# lorem ipsus\n" in content1, 'Write comment as string')
        with open(test_file2, "w", encoding="utf-8") as fd:
            poni.write(fd, comments=("lorem","ipsus"))
        with open(test_file2, "r") as fd:
            content2 = fd.readlines()
        self.assertTrue("# lorem\n" in content2, 'Write comment as list')
        self.assertTrue("# ipsus\n" in content2, 'Write comment as list')

    def test_extra(self):
        poni = PoniFile(UtilsTest.getimage("Eiger4M_v2.poni"))
        self.assertEqual(list(poni.extra.keys()), ["Calibrant", "Image"])
        self.assertEqual(poni.extra["Calibrant"], "alpha_Al2O3")
        dst = os.path.join(UtilsTest.tempdir, "test_extra.poni")
        with open(dst, "w") as w:
            poni.write(w)
        poni2 = PoniFile(dst)
        self.assertEqual(poni.extra, poni2.extra)


class TestIsoTime(unittest.TestCase):

    def test_get(self):
        self.assertTrue(len(io.get_isotime()), 25)

    def test_from(self):
        t0 = time.perf_counter()
        isotime = io.get_isotime(t0)
        self.assertTrue(abs(t0 - io.from_isotime(isotime)) < 1, "timing are precise to the second")


class TestNexus(unittest.TestCase):

    @classmethod
    def setUpClass(cls)->None:
        super().setUpClass()
        cls.tmpdir = os.path.join(UtilsTest.tempdir, "io_nexus")
        if not os.path.isdir(cls.tmpdir):
            os.mkdir(cls.tmpdir)
        with fabio.open(UtilsTest.getimage("Pilatus1M.edf")) as fimg:
            cls.img = fimg.data
        cls.ai = pyFAI.load(UtilsTest.getimage("Pilatus1M.poni"))

    @classmethod
    def tearDownClass(cls)->None:
        super().tearDownClass()
        # shutil.rmtree(cls.tmpdir)
        cls.tmpdir = None
        cls.ai = None
        cls.img = None

    def test_new_detector(self):
        if io.h5py is None:
            logger.warning("H5py not present, skipping test_io.TestNexus")
            return
        fname = os.path.join(self.tmpdir, "nxs.h5")
        nxs = io.Nexus(fname, "a")
        nxs.new_detector()
        nxs.close()

        self.assertTrue(io.is_hdf5(fname), "nexus file is an HDF5")
        # os.system("h5ls -r -a %s" % fname)

    @unittest.skipIf(h5py.version.version_tuple < (2, 9), "h5py too old")
    def test_NXmonopd(self):
        ai = self.ai
        img = self.img
        ref = ai.integrate1d(img, 1000, unit="2th_deg", error_model="poisson")
        fname = os.path.join(self.tmpdir, "NXmonopd.h5")
        io.nexus.save_NXmonpd(fname, ref, sample="AgBh", instrument="Dubble")
        res = io.nexus.load_nexus(fname)
        for i, j in zip(res, ref):
            self.assertTrue(numpy.allclose(i, j))
        for k in dir(ref):
            if k.startswith("__") or k in ["_sem", "std", "_std", "sem", "_sem"]:
                continue
            a = getattr(ref, k, None)
            b = getattr(res, k, None)
            if callable(a):
                continue
            elif isinstance(a, numpy.ndarray):
                self.assertTrue(numpy.allclose(a, b), msg=f"check {k}")
            elif isinstance(a, (int, float, str, tuple, type(None))):
                self.assertEqual(a, b, k)
            elif isinstance(a, PoniFile):
                self.assertEqual(a.as_dict(), b.as_dict(), "Poni matches")
            elif isinstance(a, pyFAI.method_registry.IntegrationMethod):
                self.assertEqual(a.method, b.method, "method matches")
            elif isinstance(a, pyFAI.units.Unit):
                self.assertEqual(str(a), str(b), "unit matches")

            elif isinstance(a, dict):
                for key in a:
                    self.assertEqual(a[key], b[key], f"{k}[{key}]")
            else:
                logger.warning("unchecked: %s vs %s", a, b)
        # clean up
        os.unlink(fname)

    @unittest.skipIf(h5py.version.version_tuple < (2, 9), "h5py too old")
    def test_NXcansas(self):
        ai = self.ai
        img = self.img
        ref = ai.integrate1d(img, 1000, unit="q_nm^-1", error_model="poisson")
        fname = os.path.join(self.tmpdir, "NXcansas.h5")
        io.nexus.save_NXcansas(fname, ref, sample="AgBh", instrument="Dubble")
        res = io.nexus.load_nexus(fname)
        # shutil.copy(fname, "/tmp")
        for i, j in zip(res, ref):
            self.assertTrue(numpy.allclose(i, j))
        for k in dir(ref):
            if k.startswith("__") or k in ["_sem", "std", "_std", "sem", "_sem"]:
                continue
            a = getattr(ref, k, None)
            b = getattr(res, k, None)
            if callable(a):
                continue

            elif isinstance(a, numpy.ndarray):
                # print(k)
                # print(a[:10], "\n", b[:10])
                self.assertTrue(numpy.allclose(a, b), msg=f"check {k}")
            elif isinstance(a, (int, float, str, tuple, type(None))):
                self.assertEqual(a, b, k)
            elif isinstance(a, PoniFile):
                self.assertEqual(a.as_dict(), b.as_dict(), "Poni matches")
            elif isinstance(a, pyFAI.method_registry.IntegrationMethod):
                self.assertEqual(a.method, b.method, "method matches")
            elif isinstance(a, pyFAI.units.Unit):
                self.assertEqual(str(a), str(b), "unit matches")

            elif isinstance(a, dict):
                for key in a:
                    self.assertEqual(a[key], b[key], f"{k}[{key}]")
            else:
                logger.warning("unchecked: %s vs %s", a, b)
        # clean up
        os.unlink(fname)

    @unittest.skipIf(h5py.version.version_tuple < (2, 9), "h5py too old")
    def test_NXazint1d(self):
        ai = self.ai
        img = self.img
        ref = ai.integrate1d(img, 1000, unit="2th_deg", error_model="poisson")
        fname = os.path.join(self.tmpdir, "NXazint1d.h5")
        io.nexus.save_NXazint1d(fname, ref)
        # Check if it looks like a Nexus file ... one shoud implement a complete reader.
        with io.nexus.Nexus(fname) as nxs:
            self.assertEqual(len(nxs.get_entries()), 1)
        # clean up
        os.unlink(fname)

    @unittest.skipIf(h5py.version.version_tuple < (2, 9), "h5py too old")
    def test_solidangle_interpretation(self):
        """The kind of solid-angle correction is saved as text in the `interpretation` attribute (#3005)"""
        ai = azimuthalIntegrator.AzimuthalIntegrator(dist=0.1, wavelength=1e-10, detector="Pilatus100k")
        img = numpy.ones(ai.detector.shape)
        for mode, expected in ((False, "OFF"), (True, "RELATIVE"),
                               (SolidAngleCorrection.RELATIVE, "RELATIVE"),
                               (SolidAngleCorrection.ABSOLUTE, "ABSOLUTE")):
            res = ai.integrate1d(img, 100, unit="2th_deg", error_model="poisson", correctSolidAngle=mode)
            for writer, name in ((io.nexus.save_NXmonpd, "has_solidangle_correction"),
                                 (io.nexus.save_NXazint1d, "solid_angle_applied")):
                fname = os.path.join(self.tmpdir, f"{writer.__name__}_{expected}.h5")
                writer(fname, res)
                found = []
                with h5py.File(fname, "r") as h5:
                    h5.visititems(lambda path, obj: found.append(obj) if path.split("/")[-1] == name else None)
                    self.assertEqual(len(found), 1, f"{writer.__name__} saves one `{name}`")
                    self.assertEqual(found[0].attrs["interpretation"], expected, f"{writer.__name__}, {mode!r}")
                os.unlink(fname)

    @unittest.skipIf(h5py.version.version_tuple < (2, 9), "h5py too old")
    def test_solidangle_read_back(self):
        """`load_nexus` gives back the enum, also for files without `interpretation` (#3005)"""
        ai = azimuthalIntegrator.AzimuthalIntegrator(dist=0.1, wavelength=1e-10, detector="Pilatus100k")
        img = numpy.ones(ai.detector.shape)
        fname = os.path.join(self.tmpdir, "solidangle_read_back.h5")
        for mode in SolidAngleCorrection:
            res = ai.integrate1d(img, 100, unit="2th_deg", error_model="poisson", correctSolidAngle=mode)
            io.nexus.save_NXmonpd(fname, res)
            back = io.nexus.load_nexus(fname).has_solidangle_correction
            self.assertIsInstance(back, SolidAngleCorrection)
            self.assertIs(back, mode)
            if mode != SolidAngleCorrection.ABSOLUTE:  # a file only holding the boolean cannot tell
                with h5py.File(fname, "a") as h5:
                    del self._find(h5, "has_solidangle_correction")[0].attrs["interpretation"]
                legacy = io.nexus.load_nexus(fname).has_solidangle_correction
                self.assertIs(legacy, mode)
            os.unlink(fname)

    @staticmethod
    def _find(h5, name):
        found = []
        h5.visititems(lambda path, obj: found.append(obj) if path.split("/")[-1] == name else None)
        return found


class TestHDF5Writer(unittest.TestCase):
    def setUp(self):
        unittest.TestCase.setUp(self)
        self.tmpdir = os.path.join(UtilsTest.tempdir, "io_HDF5Writer")
        if not os.path.isdir(self.tmpdir):
            os.mkdir(self.tmpdir)

    def tearDown(self):
        unittest.TestCase.tearDown(self)
        shutil.rmtree(self.tmpdir)
        self.tmpdir = None

    def test_writer(self):
        if io.h5py is None:
            logger.warning("H5py is absent on the system, skip HDF5 writing test")
            return
        h5file = os.path.join(self.tmpdir, "junk.h5")
        shape = 1024, 1024
        n = 100
        m = 10  # number of frames in memory
        data = UtilsTest.get_rng().random((m, shape[0], shape[1])).astype(numpy.float32)
        nmbytes = data.nbytes / 1e6 * n / m
        t0 = time.perf_counter()
        writer = io.HDF5Writer(filename=h5file, hpath="data")
        writer.init({"nbpt_azim": shape[0], "nbpt_rad": shape[1]})
        for i in range(n):
            writer.write(data[i % m], i)
        writer.close()
        t = time.perf_counter() - t0
        logger.info("Writing of HDF5 of %ix%s (%.3fMB) took %.3f (%.3fMByte/s)", n, shape, nmbytes, t, nmbytes / t)
        statinfo = os.stat(h5file)
        self.assertTrue(statinfo.st_size / 1e6 > nmbytes, f"file size ({statinfo.st_size}) is larger than dataset")

    def test_chunksize(self):
        "Stacks grow by whole chunks and are trimmed at close (#2982)"
        h5file = os.path.join(self.tmpdir, "chunked.h5")
        npt = 100
        radial = numpy.linspace(1, 10, npt)
        frames = UtilsTest.get_rng().random((10, npt)).astype(numpy.float32)
        writer = io.HDF5Writer(filename=h5file, chunksize=4, append_frames=True)
        writer.init({"nbpt_rad": npt})
        dataset = writer.intensity_ds
        self.assertEqual(dataset.chunks, (4, npt))
        for i, frame in enumerate(frames):
            if i < 5:
                writer.write((radial, frame))
            else:  # errors appear on the 6th frame
                writer.write((radial, frame, numpy.sqrt(frame)))
            self.assertEqual(dataset.shape[0] % 4, 0, f"multiple of the chunksize after frame {i}")
            self.assertEqual(writer.error_ds is None or writer.error_ds.shape[0] == dataset.shape[0], True)
        self.assertEqual(dataset.shape, (12, npt))
        writer.close()
        with h5py.File(h5file, "r") as h5:
            nxdata = h5["entry_0000/integrate/results"]
            self.assertEqual(nxdata["data"].shape, (10, npt))
            self.assertEqual(nxdata["data_errors"].shape, (10, npt))
            self.assertTrue(numpy.allclose(nxdata["data"][()], frames))
            self.assertTrue(numpy.allclose(nxdata["data_errors"][5:], numpy.sqrt(frames[5:])))

    def test_default_chunksize(self):
        "By default a chunk holds as many frames as fit in 1 MiB"
        h5file = os.path.join(self.tmpdir, "default_chunk.h5")
        writer = io.HDF5Writer(filename=h5file)
        writer.init({"nbpt_rad": 1000})
        self.assertEqual(writer.intensity_ds.chunks, ((1 << 20) // 4000, 1000))
        writer.close()
        with self.assertRaises(ValueError):
            io.HDF5Writer(filename=h5file, chunksize=0)

    def test_chunksize_mapping(self):
        "In mapping mode, the chunksize counts rows of `fast_scan_width` frames"
        h5file = os.path.join(self.tmpdir, "mapping.h5")
        npt, width = 30, 5
        frames = UtilsTest.get_rng().random((12, npt)).astype(numpy.float32)
        writer = io.HDF5Writer(filename=h5file, fast_scan_width=width, chunksize=2, append_frames=True)
        writer.init({"nbpt_rad": npt})
        self.assertEqual(writer.intensity_ds.chunks, (2, width, npt))
        for frame in frames:
            writer.write(frame)
        self.assertEqual(writer.intensity_ds.shape, (4, width, npt))
        writer.close()
        with h5py.File(h5file, "r") as h5:
            data = h5["entry_0000/integrate/results/data"][()]
        self.assertEqual(data.shape, (3, width, npt))
        self.assertTrue(numpy.array_equal(data.reshape(-1, npt)[:12], frames))

    def test_accumulators(self):
        "Accumulators stored as float32 ZFP-compressed stacks in an NXcollection (#2982)"
        ai = azimuthalIntegrator.AzimuthalIntegrator(detector="Pilatus100k", dist=0.1, poni1=0.02, poni2=0.04,
                                                     wavelength=1e-10)
        frames = UtilsTest.get_rng().poisson(100, (3,) + ai.detector.shape).astype(numpy.float32)
        # sum_variance only appears with the second frame
        results = [ai.integrate1d(frames[0], 100)] + [ai.integrate1d(f, 100, error_model="poisson") for f in frames[1:]]
        # sum_crossed is not computed yet by the integrators (#2980): provided by hand on the last frame
        results[-1].sum_crossed = numpy.linspace(0, 1, 100)
        h5file = os.path.join(self.tmpdir, "accumulators.h5")
        writer = io.HDF5Writer(filename=h5file, chunksize=2, append_frames=True, accumulators=True)
        writer.init({"nbpt_rad": 100})
        for res in results:
            writer.write(res)
        writer.close()
        with h5py.File(h5file, "r") as h5:
            nxdata = h5["entry_0000/integrate/results"]
            grp = nxdata["accumulators"]
            self.assertEqual(grp.attrs["NX_class"], "NXcollection")
            self.assertEqual(sorted(grp), sorted(io.integration_writer.hdf5.ACCUMULATORS))
            for name, ds in grp.items():
                self.assertEqual(ds.dtype, numpy.float32, name)
                self.assertEqual(ds.shape, (3, 100), name)
                self.assertEqual(ds.chunks, (2, 100), name)
                if hdf5plugin is not None:
                    self.assertEqual(ds.id.get_create_plist().get_filter(0)[0], hdf5plugin.ZFP_ID, name)
            for name in ("sum_signal", "sum_normalization", "sum_normalization2"):
                for i, res in enumerate(results):
                    self.assertTrue(numpy.array_equal(grp[name][i], getattr(res, name).astype(numpy.float32)),
                                    f"{name} of frame {i} is lossless in float32")
            self.assertTrue(numpy.all(grp["sum_variance"][0] == 0), "frame without variance")
            self.assertTrue(numpy.allclose(grp["sum_variance"][1:], [res.sum_variance for res in results[1:]]))
            self.assertTrue(numpy.allclose(grp["sum_crossed"][2], results[-1].sum_crossed))
            self.assertTrue(numpy.allclose(grp["sum_signal"][()] / grp["sum_normalization"][()],
                                           nxdata["data"][()], equal_nan=True))

    def test_no_accumulators(self):
        "By default, accumulators are not stored"
        ai = azimuthalIntegrator.AzimuthalIntegrator(detector="Pilatus100k", dist=0.1, poni1=0.02, poni2=0.04,
                                                     wavelength=1e-10)
        h5file = os.path.join(self.tmpdir, "no_accumulators.h5")
        writer = io.HDF5Writer(filename=h5file)
        writer.init({"nbpt_rad": 100})
        writer.write(ai.integrate1d(numpy.ones(ai.detector.shape), 100))
        writer.close()
        with h5py.File(h5file, "r") as h5:
            self.assertNotIn("accumulators", h5["entry_0000/integrate/results"])

    def test_concurrent_writes(self):
        "Several threads writing frames at given indices while the stack grows"
        h5file = os.path.join(self.tmpdir, "concurrent.h5")
        npt, nthreads, nframes = 50, 4, 25
        frames = UtilsTest.get_rng().random((nthreads * nframes, npt)).astype(numpy.float32)
        writer = io.HDF5Writer(filename=h5file, chunksize=8)
        writer.init({"nbpt_rad": npt})
        radial = numpy.arange(npt)

        def work(start):
            for i in range(start, len(frames), nthreads):
                writer.write((radial, frames[i]), i)

        threads = [threading.Thread(target=work, args=(i,)) for i in range(nthreads)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        writer.close()
        with h5py.File(h5file, "r") as h5:
            self.assertTrue(numpy.array_equal(h5["entry_0000/integrate/results/data"][()], frames))


class TestAzintWriter(unittest.TestCase):
    """Writer following the NXazint1d/NXazint2d application definitions (#2982)"""

    @classmethod
    def setUpClass(cls):
        cls.ai = azimuthalIntegrator.AzimuthalIntegrator(detector="Pilatus100k", dist=0.1,
                                                         poni1=0.02, poni2=0.04, wavelength=1e-10)
        rng = UtilsTest.get_rng()
        cls.frames = rng.poisson(100, (3,) + cls.ai.detector.shape).astype(numpy.float32)

    def setUp(self):
        self.tmpdir = os.path.join(UtilsTest.tempdir, "io_AzintWriter")
        os.makedirs(self.tmpdir, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.tmpdir)
        self.tmpdir = None

    def check_common(self, entry, definition, results):
        "Validate the fields shared by NXazint1d and NXazint2d"
        self.assertEqual(entry["definition"][()].decode(), definition)
        for key in ("solid_angle_applied", "polarization_applied", "normalization_applied", "monitor_applied"):
            self.assertIn(key, entry)
        self.assertTrue(entry["solid_angle_applied"][()])
        self.assertFalse(entry["polarization_applied"][()])
        self.assertTrue(entry["monitor_applied"][()], "frames are normalized by a monitor")
        self.assertEqual(entry["instrument"].attrs["NX_class"], "NXinstrument")
        self.assertEqual(entry["instrument/name"][()].decode(), "id00")
        mono = entry["instrument/monochromator"]
        self.assertAlmostEqual(mono["wavelength"][()], 1.0)
        self.assertAlmostEqual(mono["energy"][()], 12.398, places=3)
        self.assertEqual(mono["energy"].attrs["units"], "keV")
        for key in ("name", "type", "probe"):
            self.assertIn(key, entry["instrument/source"])
        reduction = entry["reduction"]
        self.assertEqual(reduction.attrs["NX_class"], "NXprocess")
        for key in ("program", "version", "date", "reference", "note"):
            self.assertIn(key, reduction)
        self.assertEqual(reduction["input"].attrs["NX_class"], "NXparameters")
        self.assertIn("nbpt_rad", reduction["input"])

        nxdata = entry["data"]
        self.assertEqual(nxdata.attrs["NX_class"], "NXdata")
        self.assertEqual(entry.attrs["default"], "data")
        self.assertEqual(nxdata.attrs["signal"], "I")
        npt = len(results[0].radial)
        self.assertEqual(nxdata["I"].shape, (len(results),) + results[0].intensity.shape)
        self.assertEqual(nxdata["I_errors"].shape, nxdata["I"].shape)
        for i, res in enumerate(results):
            self.assertTrue(numpy.allclose(nxdata["I"][i], res.intensity, equal_nan=True), f"frame {i}")
            self.assertTrue(numpy.allclose(nxdata["I_errors"][i], res.sigma, equal_nan=True), f"errors {i}")
        self.assertTrue(numpy.allclose(nxdata["radial_axis"][()], results[0].radial))
        edges = nxdata["radial_axis_edges"][()]
        self.assertEqual(edges.shape, (npt + 1,))
        self.assertTrue(numpy.allclose(0.5 * (edges[1:] + edges[:-1]), results[0].radial))
        self.assertTrue(numpy.allclose(nxdata["norm"][()], results[0].sum_normalization))
        self.assertTrue(numpy.allclose(entry["monitor/data"][()], [res.normalization_factor for res in results]))
        return nxdata

    def make_writer(self, filename, nbpt_azim=1):
        writer = io.AzintWriter(filename, instrument_name="id00")
        writer.init({"poni": dict(self.ai.get_config()), "nbpt_rad": 100,
                     "nbpt_azim": nbpt_azim, "unit": "q_nm^-1"})
        return writer

    def test_1d(self):
        filename = os.path.join(self.tmpdir, "azint1d.nxs")
        writer = self.make_writer(filename)
        results = [self.ai.integrate1d(frame, 100, unit="q_nm^-1", error_model="poisson",
                                       normalization_factor=i + 2.0)
                   for i, frame in enumerate(self.frames)]
        for res in results:
            writer.write(res)
        writer.close()
        with h5py.File(filename, "r") as h5:
            entry = h5[h5.attrs["default"]]
            nxdata = self.check_common(entry, "NXazint1d", results)
            self.assertEqual(list(nxdata.attrs["axes"]), [".", "radial_axis"])
            self.assertEqual(nxdata.attrs["interpretation"], "spectrum")
            self.assertEqual(nxdata["radial_axis"].attrs["long_name"], "q")
            self.assertEqual(nxdata["radial_axis"].attrs["units"], "1/nm")

    def test_2d(self):
        filename = os.path.join(self.tmpdir, "azint2d.nxs")
        writer = self.make_writer(filename, nbpt_azim=36)
        results = [self.ai.integrate2d(frame, 100, 36, unit="2th_deg", error_model="poisson",
                                       normalization_factor=i + 2.0)
                   for i, frame in enumerate(self.frames)]
        for res in results:
            writer.write(res)
        writer.close()
        with h5py.File(filename, "r") as h5:
            entry = h5[h5.attrs["default"]]
            nxdata = self.check_common(entry, "NXazint2d", results)
            self.assertEqual(list(nxdata.attrs["axes"]), [".", "azimuthal_axis", "radial_axis"])
            self.assertEqual(nxdata.attrs["interpretation"], "image")
            self.assertEqual(nxdata["I"].shape, (3, 36, 100))
            self.assertEqual(nxdata["norm"].shape, (36, 100))
            self.assertEqual(nxdata["radial_axis"].attrs["long_name"], "2theta")
            self.assertEqual(nxdata["radial_axis"].attrs["units"], "degrees")
            self.assertTrue(numpy.allclose(nxdata["azimuthal_axis"][()], results[0].azimuthal))
            self.assertEqual(nxdata["azimuthal_axis_edges"].shape, (37,))
            self.assertEqual(nxdata["azimuthal_axis"].attrs["units"], "degrees")

    def test_chunksize(self):
        filename = os.path.join(self.tmpdir, "chunked.nxs")
        writer = io.AzintWriter(filename, chunksize=2)
        writer.init()
        results = [self.ai.integrate2d(frame, 100, 36, error_model="poisson") for frame in self.frames]
        for res in results:
            writer.write(res)
            self.assertEqual(writer.intensity_ds.shape[0] % 2, 0)
        self.assertEqual(writer.intensity_ds.chunks, (2, 36, 100))
        self.assertEqual(writer.monitor_ds.shape, (4,))
        writer.close()
        with h5py.File(filename, "r") as h5:
            entry = h5[h5.attrs["default"]]
            self.assertEqual(entry["data/I"].shape, (3, 36, 100))
            self.assertEqual(entry["data/I_errors"].shape, (3, 36, 100))
            self.assertEqual(entry["monitor/data"].shape, (3,))
            self.assertTrue(numpy.allclose(entry["data/I"][2], results[2].intensity, equal_nan=True))

    def test_accumulators(self):
        filename = os.path.join(self.tmpdir, "accumulators.nxs")
        writer = io.AzintWriter(filename, chunksize=2, accumulators=True)
        writer.init()
        results = [self.ai.integrate2d(frame, 100, 36, error_model="poisson") for frame in self.frames]
        for res in results:
            writer.write(res)
        writer.close()
        with h5py.File(filename, "r") as h5:
            entry = h5[h5.attrs["default"]]
            grp = entry["data/accumulators"]
            self.assertEqual(grp.attrs["NX_class"], "NXcollection")
            self.assertNotIn("sum_crossed", grp, "not computed yet")
            for name in ("sum_signal", "sum_variance", "sum_normalization", "sum_normalization2"):
                self.assertEqual(grp[name].shape, (3, 36, 100), name)
                self.assertEqual(grp[name].chunks, (2, 36, 100), name)
                self.assertTrue(numpy.allclose(grp[name][()], [getattr(res, name) for res in results]), name)

    def test_inconsistent_frames(self):
        filename = os.path.join(self.tmpdir, "mixed.nxs")
        writer = self.make_writer(filename)
        writer.write(self.ai.integrate1d(self.frames[0], 100))
        with self.assertRaises(ValueError):
            writer.write(self.ai.integrate1d(self.frames[1], 50))
        with self.assertRaises(ValueError):
            writer.write(self.ai.integrate2d(self.frames[1], 100, 36))
        with self.assertRaises(TypeError):
            writer.write(self.frames[0])
        writer.close()

    def test_save_integrate_result(self):
        filename = os.path.join(self.tmpdir, "single.nxs")
        res = self.ai.integrate1d(self.frames[0], 100, filename=filename)
        res = self.ai.integrate1d(self.frames[1], 100, filename=filename)
        with h5py.File(filename, "r") as h5:
            entries = [k for k, v in h5.items() if v.attrs.get("NX_class") == "NXentry"]
            self.assertEqual(len(entries), 2, "the second integration is appended in a new entry")
            entry = h5[h5.attrs["default"]]
            self.assertEqual(entry["definition"][()].decode(), "NXazint1d")
            self.assertTrue(numpy.allclose(entry["data/I"][0], res.intensity))
            self.assertNotIn("I_errors", entry["data"])


class TestFabIOWriter(unittest.TestCase):
    """TODO finish !"""

    def setUp(self):
        unittest.TestCase.setUp(self)
        self.tmpdir = os.path.join(UtilsTest.tempdir, "io_FabIOwriter")
        if not os.path.isdir(self.tmpdir):
            os.mkdir(self.tmpdir)

    def tearDown(self):
        unittest.TestCase.tearDown(self)
        shutil.rmtree(self.tmpdir)
        self.tmpdir = None

    def test_writer(self):

        shape = 100, 128
        n = 10
        m = 3  # number of frames in memory
        data = UtilsTest.get_rng().random((m, shape[0], shape[1])).astype(numpy.float32)
        nmbytes = data.nbytes / 1e6 * n / m
        t0 = time.perf_counter()
        writer = io.FabioWriter(extension=".edf")
        logger.info(writer.__repr__())
        writer.init({"nbpt_azim": shape[0],
                     "nbpt_rad": shape[1],
                     "prefix": "toto",
                     "index_format": "_%04d",
                     "start_index": 1,
                     "directory": self.tmpdir})
        logger.info(writer.__repr__())

        for i in range(n):
            writer.write(data[i % m])
        writer.close()
        t = time.perf_counter() - t0
        logger.info("Writing of Fabio of %ix%s (%.3fMB) took %.3f (%.3fMByte/s)", n, shape, nmbytes, t, nmbytes / t)
        self.assertEqual(len(os.listdir(self.tmpdir)), n)


class TestSpotWriter(unittest.TestCase):

    def setUp(self):
        unittest.TestCase.setUp(self)

        detector = pyFAI.detector_factory("pilatus300k")
        self.ai = azimuthalIntegrator.AzimuthalIntegrator(detector=detector)
        nframes = 100
        nspots = UtilsTest.get_rng().uniform(1, nframes, size=nframes).astype(numpy.int64)
        self.spots = [numpy.empty(count, dtype=[("index", numpy.int32),
                                                ("intensity", numpy.float32),
                                                ("sigma", numpy.float32),
                                                ("pos0", numpy.float32),
                                                ("pos1", numpy.float32)])
                       for count in nspots]

    def test_nexus(self):
        tmpfile = os.path.join(UtilsTest.tempdir, "io_FabIOwriter_spots.nxs")
        spots.save_spots_nexus(tmpfile, self.spots, beamline="beamline", ai=self.ai)
        size = os.stat(tmpfile)
        self.assertGreater(size.st_size, sum(i.size for i in self.spots), "file is large enough")

    def test_cxi(self):
        tmpfile = os.path.join(UtilsTest.tempdir, "io_FabIOwriter_spots.nxs")
        spots.save_spots_cxi(tmpfile, self.spots, beamline="beamline", ai=self.ai)
        size = os.stat(tmpfile)
        self.assertGreater(size.st_size, sum(i.size for i in self.spots), "file is large enough")


class TestXrdmlWriter(unittest.TestCase):

    @classmethod
    def setUpClass(cls)->None:
        super().setUpClass()
        with fabio.open(UtilsTest.getimage("Pilatus1M.edf")) as fimg:
            cls.img = fimg.data
        cls.ai = pyFAI.load(UtilsTest.getimage("Pilatus1M.poni"))
        cls.result = cls.ai.integrate1d(cls.img, 200, method=("no", "histogram", "cython"), unit="2th_deg")
    @classmethod
    def tearDownClass(cls)->None:
        super().tearDownClass()
        cls.ai = cls.img = cls.result=None

    def test_xrdml(self):
        from ..io.xrdml import save_xrdml
        fd, tmpfile = UtilsTest.tempfile(".xrdml")
        os.close(fd)
        save_xrdml(tmpfile, self.result)
        self.assertGreater(os.path.getsize(tmpfile), 3000)

    def test_integration(self):
        fd, tmpfile = UtilsTest.tempfile(".xrdml")
        os.close(fd)
        self.ai.integrate1d(self.img, 200, method=("no", "histogram", "cython"), unit="2th_deg",
                            filename=tmpfile)
        self.assertGreater(os.path.getsize(tmpfile), 3000)
        from xml.etree import ElementTree as et
        with open(tmpfile, "rb") as f:
            xml = et.fromstring(f.read())
        self.assertIsNotNone(xml)


def suite():
    testsuite = unittest.TestSuite()
    loader = unittest.defaultTestLoader.loadTestsFromTestCase
    testsuite.addTest(loader(TestIsoTime))
    testsuite.addTest(loader(TestNexus))
    testsuite.addTest(loader(TestHDF5Writer))
    testsuite.addTest(loader(TestAzintWriter))
    testsuite.addTest(loader(TestFabIOWriter))
    testsuite.addTest(loader(TestSpotWriter))
    testsuite.addTest(loader(TestXrdmlWriter))
    testsuite.addTest(loader(TestPoniFile))
    testsuite.addTest(loader(TestPoniFileCopyWith))
    return testsuite


if __name__ == "__main__":
    runner = unittest.TextTestRunner()
    runner.run(suite())
    UtilsTest.clean_up()
