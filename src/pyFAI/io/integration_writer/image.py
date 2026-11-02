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

"""Image writer based on FabIO, one file per frame"""

__author__ = "Jérôme Kieffer"
__contact__ = "Jerome.Kieffer@ESRF.eu"
__license__ = "MIT"
__copyright__ = "European Synchrotron Radiation Facility, Grenoble, France"
__date__ = "02/11/2026"
__status__ = "production"
__docformat__ = 'restructuredtext'

import logging
import os

from .base import Writer, fabio

logger = logging.getLogger(__name__)

__all__ = ["FabioWriter"]


class FabioWriter(Writer):
    """
    Image file writer based on FabIO

    """

    def __init__(self, filename=None, extension=None, directory="", prefix=None, index_format="_%04d", start_index=0, fabio_class=None):
        """Constructor of the class

        :param filename:
        :param extension:
        :param prefix: basename of the file
        :param index_format: "_%04s" gives "_0001" for example
        :param start_index: often 0 or 1
        :param fabio_class: type of file to write
        """
        Writer.__init__(self, filename, extension)
        self.header = {}
        self.directory = directory
        self.prefix = prefix
        self.index_format = index_format
        self.start_index = start_index
        self.index = self.start_index
        if fabio is None:
            raise RuntimeError("FabIO module is needed to save images")

        if fabio_class is None and self.extension:
            if self.extension[0] == ".":
                extension = self.extension[1:]
            else:
                extension = self.extension
                self.extension = "." + extension
            classes = fabio.fabioformats.get_classes_from_extension(extension)
            if classes:
                self.fabio_class = classes[0]
            else:
                raise RuntimeError(f"Unable to determine FabioClass from extrension {extension}")
        else:
            self.fabio_class = fabio_class

        if  self.fabio_class is None:
            raise RuntimeError("Unable to define the FabIO class to save images")

    def __repr__(self):
        return f"{self.fabio_class.__name__} writer on file {self.directory}/{self.prefix}{self.index_format}{self.extension}"

    def init(self, fai_cfg=None, lima_cfg=None, directory="pyFAI"):
        """
        Creates the directory that will host the output file(s)

        """
        Writer.init(self, fai_cfg, lima_cfg)
        with self._sem:
            # dim1_unit = units.to_unit(fai_cfg.get("unit", "r_mm"))
            _header_keys = ["dist", "poni1", "poni2", "rot1", "rot2", "rot3",
                            ]
            _header = {"dist": str(fai_cfg.get("dist")),
                       "poni1": str(fai_cfg.get("poni1")),
                       "poni2": str(fai_cfg.get("poni2")),
                       "rot1": str(fai_cfg.get("rot1")),
                       "rot2": str(fai_cfg.get("rot2")),
                       "rot3": str(fai_cfg.get("rot3")),
                       # "chi_min": str(fai_cfg.get("chi_min")),
                       # "chi_max": str(fai_cfg.get("chi_max")),
                       # dim1_unit.REPR + "_min": str(fai_cfg.get("dist")),
                       # dim1_unit.REPR + "_max": str(fai_cfg.get("dist")),
                       # "pixelX": str(fai_cfg.get("dist")),  # this is not a bug ... most people expect dim1 to be X
                       # "pixelY": str(fai_cfg.get("dist")),  # this is not a bug ... most people expect dim2 to be Y
                       # "polarization_factor": str(fai_cfg.get("dist")),
                       # "normalization_factor":str(fai_cfg.get("dist")),
                       }

#            if self.splineFile:
#                header["spline"] = str(self.splineFile)
#
#            if dark is not None:
#                if self.darkfiles:
#                    header["dark"] = self.darkfiles
#                else:
#                    header["dark"] = 'unknown dark applied'
#            if flat is not None:
#                if self.flatfiles:
#                    header["flat"] = self.flatfiles
#                else:
#                    header["flat"] = 'unknown flat applied'
#            f2d = self.getFit2D()
#            for key in f2d:
#                header["key"] = f2d[key]
        self.prefix = fai_cfg.get("prefix", "")
        self.index_format = fai_cfg.get("index_format", "%04i")
        self.start_index = fai_cfg.get("start_index", 0)
        if not self.subdir:
            self.directory = directory
        elif self.subdir.startswith("/"):
            self.directory = self.subdir
        else:
            self.directory = os.path.join(directory, self.subdir)
        self.directory = fai_cfg.get("directory", self.directory)
        if not os.path.exists(self.directory):
            logger.warning("Output directory: %s does not exist,creating it", self.directory)
            try:
                os.makedirs(self.directory)
            except Exception as error:
                logger.info("Problem while creating directory %s: %s", self.directory, error)

    def write(self, data, index=None, header=None):
        """
        :param data: 2d array to save
        :param index: index of the file
        :param header:
        """
        if index is None:
            index = self.index_format % (self.start_index + self.index)
            self.index += 1
        else:
            index = self.index_format % index
        filename = self.prefix + index + self.extension
        if self.directory:
            filename = os.path.join(self.directory, filename)
        if header is None:
            header = self.header
        else:
            _header = self.header.copy()
            _header.update(header)
            header = _header
        if filename:
            fimg = self.fabio_class(data=data, header=header)
            fimg.write(filename)
            fimg.close()
        return filename

    def close(self):
        pass
