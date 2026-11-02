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

"""ASCII writer, one file per frame (.xy or .dat)"""

__author__ = "Jérôme Kieffer"
__contact__ = "Jerome.Kieffer@ESRF.eu"
__license__ = "MIT"
__copyright__ = "European Synchrotron Radiation Facility, Grenoble, France"
__date__ = "02/11/2026"
__status__ = "production"
__docformat__ = 'restructuredtext'

import logging
import os

import numpy

from ..nexus import get_isotime
from .base import Writer

logger = logging.getLogger(__name__)

__all__ = ["AsciiWriter"]


class AsciiWriter(Writer):
    """
    Ascii file writer (.xy or .dat)
    """

    def __init__(self, filename=None, prefix="fai_", extension=".dat"):
        """

        """
        Writer.__init__(self, filename, extension)
        self.header = None
        if os.path.isdir(filename):
            self.directory = filename
        else:
            self.directory = os.path.dirname(filename)
        self.prefix = prefix
        self.index_format = "%04i"
        self.start_index = 0

    def __repr__(self):
        return f"Ascii writer on file {self.filename}"

    def init(self, fai_cfg=None, lima_cfg=None):
        """
        Creates the directory that will host the output file(s)

        """
        Writer.init(self, fai_cfg, lima_cfg)
        lower_keys = [i.lower() for i in self.fai_cfg]
        with self._sem:
            header_lst = ["", "== Detector =="]
            if "detector" in lower_keys:
                header_lst.append(f"Detector: {self.fai_cfg['detector']}")
            if "splinefile" in lower_keys:
                header_lst.append(f"SplineFile: {self.fai_cfg['splinefile'] or self.fai_cfg['splineFile']}")
            if "pixel1" in self.fai_cfg:
                header_lst.append(f"PixelSize: {self.fai_cfg['pixel1']:.3e}, {self.fai_cfg['pixel2']:.3e} m")
            if "mask_file" in self.fai_cfg:
                header_lst.append(f"MaskFile: {self.fai_cfg['mask_file']}")

            header_lst.append("== pyFAI calibration ==")
            if "poni1" in lower_keys:
                header_lst.append(f"PONI: {self.fai_cfg['poni1']:.3e}, {self.fai_cfg['poni2']:.3e} m")
            if "dist" in lower_keys:
                header_lst.append(f"Distance Sample to Detector: {self.fai_cfg['dist']} m")
            if "rot1" in lower_keys:
                header_lst.append(f"Rotations: {self.fai_cfg['rot1']:.6f} {self.fai_cfg['rot2']:.6f} {self.fai_cfg['rot3']:.6f} rad")
            if "wavelength" in lower_keys:
                header_lst.append(f"Wavelength: {self.fai_cfg['wavelength']}")
            if "dark_current" in lower_keys:
                header_lst.append(f"Dark current: {self.fai_cfg['dark_current']}")
            if "flat_field" in lower_keys:
                header_lst.append(f"Flat field: {self.fai_cfg['flat_field']}")
            if "polarization_factor" in self.fai_cfg:
                header_lst.append(f"Polarization factor: {self.fai_cfg['polarization_factor']}")
            header_lst.append("")
            if "error_model" in lower_keys:
                header_lst.append(f"{self.fai_cfg['unit']!s:14s} {'I':14s} {'sigma':14s}")
            else:
                header_lst.append(f"{self.fai_cfg['unit']!s:14s} {'I':14s}")
            self.header = os.linesep.join([""] + ["# " + i for i in header_lst] + [""])
        self.prefix = lima_cfg.get("prefix", self.prefix)
        self.index_format = lima_cfg.get("index_format", self.index_format)
        self.start_index = lima_cfg.get("start_index", self.start_index)
        if not self.subdir:
            self.directory = lima_cfg.get("directory", self.directory)
        elif self.subdir.startswith("/"):
            self.directory = self.subdir
        else:
            self.directory = os.path.join(lima_cfg.get("directory", self.directory), self.subdir)
        if not os.path.exists(self.directory):
            logger.warning("Output directory: %s does not exist,creating it", self.directory)
            try:
                os.makedirs(self.directory)
            except Exception as error:
                logger.info("Problem while creating directory %s: %s", self.directory, error)

    def write(self, data, index=0):
        filename = os.path.join(self.directory, self.prefix + (self.index_format % (self.start_index + index)) + self.extension)
        if filename:
            with open(filename, "w", encoding="utf-8") as f:
                f.write(f"# Processing time: {get_isotime()}{self.header}")
                numpy.savetxt(f, data)
