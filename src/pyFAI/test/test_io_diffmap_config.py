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

"""Test suites for diffmap config serialization"""

__author__ = "Jérôme Kieffer"
__contact__ = "Jerome.Kieffer@ESRF.eu"
__license__ = "MIT"
__copyright__ = "European Synchrotron Radiation Facility, Grenoble, France"
__date__ = "17/12/2026"

import json
import logging
import os
import shutil
import unittest
from dataclasses import fields

import fabio
import h5py
import numpy

from ..app import diff_map
from ..diffmap import DiffMap, url_path
from ..integrator.azimuthal import AzimuthalIntegrator
from ..io.diffmap_config import (
    CURRENT_VERSION,
    DataSet,
    DiffmapConfig,
    ListDataSet,
    parse_bliss,
)
from .utilstest import UtilsTest

logger = logging.getLogger(__name__)


test_data = """
{
  "ai": {
    "application": "pyfai-integrate",
    "version": 5,
    "poni": {
      "poni_version": 2.1,
      "dist": 2.826838431400575,
      "poni1": 0.19391282381518082,
      "poni2": 0.09713342904802076,
      "rot1": 0.0,
      "rot2": 0.0,
      "rot3": 0.0,
      "detector": "Pilatus2M",
      "detector_config": {
        "orientation": 3
      },
      "wavelength": 9.918735791712574e-11
    },
    "nbpt_rad": 1000,
    "nbpt_azim": null,
    "unit": "q_nm^-1",
    "chi_discontinuity_at_0": false,
    "polarization_description": null,
    "normalization_factor": 1.0,
    "val_dummy": null,
    "delta_dummy": null,
    "correct_solid_angle": true,
    "dark_current": null,
    "flat_field": null,
    "mask_file": "fabio:/tmp/bm29/mask_28thFeb25.npy",
    "error_model": "no",
    "method": [
      "full",
      "csr",
      "opencl"
    ],
    "opencl_device": [
      0,
      1
    ],
    "azimuth_range": null,
    "radial_range": null,
    "integrator_class": "AzimuthalIntegrator",
    "integrator_method": null,
    "extra_options": null,
    "monitor_name": null,
    "shape": [
      1679,
      1475
    ]
  },
  "experiment_title": "Diffraction Mapping",
  "fast_motor_name": "fast",
  "slow_motor_name": "slow",
  "nbpt_fast": 21,
  "nbpt_slow": 31,
  "offset": null,
  "zigzag_scan": true,
  "output_file": "scan17_b.h5",
  "input_data": [
    [
      "/tmp/bm29/scan0017/scan_channel_chip_00020000.h5",
      "",
      null
    ],
    [
      "/tmp/bm29/scan0017/scan_channel_chip_00020001.h5",
      "",
      null
    ],
    [
      "/tmp/bm29/scan0017/scan_channel_chip_00020002.h5",
      "",
      null
    ],
    [
      "/tmp/bm29/scan0017/scan_channel_chip_00020003.h5",
      "",
      null
    ],
    [
      "/tmp/bm29/scan0017/scan_channel_chip_00020004.h5",
      "",
      null
    ],
    [
      "/tmp/bm29/scan0017/scan_channel_chip_00020005.h5",
      "",
      null
    ],
    [
      "/tmp/bm29/scan0017/scan_channel_chip_00020006.h5",
      "",
      null
    ]
  ],
  "fast_motor_range": [
    0.0,
    1.0
  ],
  "slow_motor_range": [
    0.0,
    1.0
  ]
}
""" # data obtained with pyFAI 2025.

class TestDiffmapConfig(unittest.TestCase):
    """Test diffmap config
    """
    @classmethod
    def setUpClass(cls):
        cls.inp = json.loads(test_data)
    @classmethod
    def tearDownClass(cls):
        cls.inp = None

    def test_parse(self):
        parsed = DiffmapConfig.from_dict(self.inp)
        for field in fields(DiffmapConfig):
            value = parsed.__getattribute__(field.name)
            msg = f"{field.name} is type {type(value).__name__}, expected {field.type.__name__}"
            if value is None:
                logger.warning(msg)
            else:
                self.assertTrue(isinstance(value, field.type), msg)
        #just a few test to validate the parsing...
        self.assertEqual(parsed.output_file, self.inp["output_file"])
        self.assertEqual(parsed.diffmap_config_version, CURRENT_VERSION)
        self.assertEqual(parsed.experiment_title, self.inp["experiment_title"])
        self.assertEqual(parsed.offset, self.inp["offset"])
        self.assertEqual(parsed.zigzag_scan, self.inp["zigzag_scan"])

    def test_consistency(self):
        ref = DiffmapConfig.from_dict(self.inp)
        obt = DiffmapConfig.from_dict(ref.as_dict())
        for field in fields(DiffmapConfig):
            # logger.info("%s: %s %s", field.name, ref.__getattribute__(field.name), obt.__getattribute__(field.name))
            self.assertEqual(ref.__getattribute__(field.name), obt.__getattribute__(field.name),
                    f"{field.name}: {ref.__getattribute__(field.name)} ≠ {obt.__getattribute__(field.name)}")

    def test_diffmap_parse(self):
        fn = os.path.join(UtilsTest.tempdir, "test_diffmap_parse.json")
        with open(fn, "w", encoding="utf-8") as w:
            w.write(test_data)
        dm = DiffMap()
        _opts, config = dm.parse(sysargv=["diffmap", "--config", fn], with_config=True)
        parsed = DiffmapConfig.from_dict(self.inp)
        for field in fields(DiffmapConfig):
            value = config.__getattribute__(field.name)
            msg = f"{field.name} is type {type(value).__name__}, expected {field.type.__name__}"
            if value is None:
                logger.warning(msg)
            else:
                self.assertTrue(isinstance(value, field.type), msg)
        #just a few test to validate the parsing...
        self.assertEqual(parsed.output_file, config.output_file)
        self.assertEqual(parsed.diffmap_config_version, CURRENT_VERSION)
        self.assertEqual(parsed.experiment_title, config.experiment_title)
        self.assertEqual(parsed.offset, config.offset)
        self.assertEqual(parsed.zigzag_scan, config.zigzag_scan)

    def test_diffmap_consistency(self):
        fn = os.path.join(UtilsTest.tempdir, "test_diffmap_parse.json")
        with open(fn, "w", encoding="utf-8") as w:
            w.write(test_data)
        dm = DiffMap()
        dm.set_config(self.inp)
        config = dm.get_config()
        parsed = DiffmapConfig.from_dict(self.inp)
        for field in fields(DiffmapConfig):
            value = config.__getattribute__(field.name)
            msg = f"{field.name} is type {type(value).__name__}, expected {field.type.__name__}"
            if value is None:
                logger.warning(msg)
            else:
                self.assertTrue(isinstance(value, field.type), msg)
        #just a few test to validate the parsing...
        self.assertEqual(parsed.output_file, config.output_file)
        self.assertEqual(parsed.diffmap_config_version, CURRENT_VERSION)
        self.assertEqual(parsed.experiment_title, config.experiment_title)
        self.assertEqual(config.offset, 0)  # parsed was None, changed to 0 in the DiffMap instance
        self.assertEqual(parsed.zigzag_scan, config.zigzag_scan)


class TestDiffMapChunksize(unittest.TestCase):
    """Option --chunksize of diff_map (#2982)"""

    def setUp(self):
        self.tmpdir = os.path.join(UtilsTest.tempdir, "diffmap_chunksize")
        os.makedirs(self.tmpdir, exist_ok=True)
        ai = AzimuthalIntegrator(detector="Pilatus100k", dist=0.1, poni1=0.02, poni2=0.04, wavelength=1e-10)
        self.poni = os.path.join(self.tmpdir, "geometry.poni")
        ai.write(self.poni)
        rng = UtilsTest.get_rng()
        self.images = []
        for i in range(9):
            filename = os.path.join(self.tmpdir, f"frame_{i:04d}.edf")
            fabio.edfimage.EdfImage(data=rng.poisson(100, ai.detector.shape).astype(numpy.float32)).write(filename)
            self.images.append(filename)

    def tearDown(self):
        shutil.rmtree(self.tmpdir)
        self.tmpdir = None

    def test_config(self):
        "The option is stored in the configuration, and survives a round-trip"
        dm = DiffMap()
        _options, config = dm.parse(sysargv=["--no-gui", "--chunksize", "6"], with_config=True)
        self.assertEqual(config.chunksize, 6)
        self.assertEqual(DiffmapConfig.from_dict(config.as_dict()).chunksize, 6)
        other = DiffMap()
        other.set_config(config)
        self.assertEqual(other.get_config().chunksize, 6)
        _options, config = DiffMap().parse(sysargv=["--no-gui"], with_config=True)
        self.assertIsNone(config.chunksize, "None by default")

    def test_process(self):
        "Chunks of 6 frames are 2 rows of 3: one row more than declared grows a whole chunk, trimmed at close"
        output = os.path.join(self.tmpdir, "map.h5")
        diff_map.main(["--no-gui", "-p", self.poni, "-t", "3", "-r", "2", "-c", "50",
                       "-o", output, "--chunksize", "6"] + self.images)
        with h5py.File(output, "r") as h5:
            intensity = h5["entry_0000/pyFAI/result/intensity"]
            self.assertEqual(intensity.chunks, (2, 3, 50))
            self.assertEqual(intensity.shape, (3, 3, 50))
            self.assertFalse(numpy.isnan(intensity[()]).all(axis=-1).any(), "every frame was written")
            self.assertTrue(numpy.array_equal(h5["entry_0000/pyFAI/result/map_ptr"][()],
                                              numpy.arange(9).reshape(3, 3)))

    def test_default_chunks(self):
        "Without --chunksize, a chunk holds a row in 1D and a single frame in 2D"
        for extra, chunks in (([], (1, 3, 50)), (["--npt-azim", "8"], (1, 1, 8, 50))):
            output = os.path.join(self.tmpdir, f"default_{len(extra)}.h5")
            diff_map.main(["--no-gui", "-p", self.poni, "-t", "3", "-r", "3", "-c", "50", "-o", output]
                          + extra + self.images)
            with h5py.File(output, "r") as h5:
                intensity = h5["entry_0000/pyFAI/result/intensity"]
                self.assertEqual(intensity.chunks, chunks)
                self.assertEqual(intensity.shape[:2], (3, 3))

    def test_chunks_warning(self):
        "A chunksize not matching the fast axis width (4 frames) is honoured, with a warning"
        dm = DiffMap(nbpt_fast=4)
        for chunksize, chunks, warns in ((8, (2, 4, 50), False),
                                         (2, (1, 2, 50), False),
                                         (6, (1, 4, 50), True),
                                         (3, (1, 3, 50), True)):
            dm.chunksize = chunksize
            with self.assertLogs("pyFAI.diffmap", level="WARNING") if warns else self.assertNoLogs("pyFAI.diffmap", level="WARNING"):
                self.assertEqual(dm._get_chunks((50,)), chunks, chunksize)

    def test_close_twice(self):
        "process() closes the file: closing again must neither touch closed datasets nor fail"
        output = os.path.join(self.tmpdir, "closed.h5")
        dm = DiffMap()
        _options, config = dm.parse(["--no-gui", "-p", self.poni, "-t", "3", "-r", "3", "-c", "50",
                                     "-o", output] + self.images, with_config=True)
        dm.configure_worker(config.ai)
        dm.makeHDF5()
        dm.process()
        for name in ("nxs", "entry_grp", "nxdata_grp", "dataset", "dataset_error", "map_ptr"):
            self.assertIsNone(getattr(dm, name), name)
        dm.close()
        with h5py.File(output, "r") as h5:
            self.assertEqual(h5["entry_0000/pyFAI/result/intensity"].shape, (3, 3, 50))


class TestUrlPath(unittest.TestCase):
    """Input files of diff_map given as paths or URLs"""

    def test_url_path(self):
        for url, path in (("/data/image.edf", "/data/image.edf"),
                          ("image.edf", "image.edf"),
                          ("fabio:///data/mask.edf?slice=1", "/data/mask.edf"),
                          ("file:///data/image.edf", "/data/image.edf"),
                          ("C:\\data\\image.edf", "C:\\data\\image.edf"),
                          ("D:/data/image.edf", "D:/data/image.edf")):
            self.assertEqual(url_path(url), path, url)


class TestListDataSet(unittest.TestCase):
    """Test ListDataSet serialization
    """

    def test_empty(self):
        empty = ListDataSet.from_serialized([])
        self.assertEqual(empty.commonroot(), "")


    def test_single(self):

        single = ListDataSet([DataSet("/a/b/c")])
        self.assertEqual(single.commonroot(), os.path.normpath("/a/b/c"))

    def test_multiple(self):
        multi = ListDataSet.from_serialized([(os.path.normpath("/a/b/c"),None,None, (10,11)),
                                             (os.path.normpath("/a/b/d"), None, 2)])
        self.assertEqual(multi.commonroot(), os.path.normpath("/a/b")+os.sep)
        self.assertEqual(multi.nframes, 3)
        self.assertEqual(multi.shape, (10,11))

class TestParseBliss(unittest.TestCase):
    """Test the parsing of a Mesh scan in Bliss file (BM29)
    """
    def test_bliss(self):
        bliss = UtilsTest.getimage("chi_chan_seu_channel_chip_mesh_scan_channel_chip.h5")
        map1, range1 = parse_bliss(bliss, ("/1.1/measurement/chipy","/1.1/measurement/chipz"))
        self.assertEqual(map1.shape, (8,4))
        self.assertEqual(range1[0].name, "chipy")
        self.assertEqual(range1[1].name, "chipz")

        map1, range1 = parse_bliss(bliss, ("/1.1/measurement/chipy","/1.1/measurement/chipz"),
                                    transpose=True)
        self.assertEqual(map1.shape, (4,8))
        self.assertEqual(range1[0].name, "chipz")
        self.assertEqual(range1[1].name, "chipy")


def suite():

    loader = unittest.defaultTestLoader.loadTestsFromTestCase
    testsuite = unittest.TestSuite()
    testsuite.addTest(loader(TestDiffmapConfig))
    testsuite.addTest(loader(TestDiffMapChunksize))
    testsuite.addTest(loader(TestUrlPath))
    testsuite.addTest(loader(TestListDataSet))
    testsuite.addTest(loader(TestParseBliss))
    return testsuite


if __name__ == '__main__':
    runner = unittest.TextTestRunner()
    runner.run(suite())
