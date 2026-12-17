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

"""Historical writer of the AzimuthalIntegrator: 1D in ASCII, 2D with FabIO"""

__author__ = "Jérôme Kieffer"
__contact__ = "Jerome.Kieffer@ESRF.eu"
__license__ = "MIT"
__copyright__ = "European Synchrotron Radiation Facility, Grenoble, France"
__date__ = "02/11/2026"
__status__ = "production"
__docformat__ = 'restructuredtext'

import logging
from collections import OrderedDict

import numpy

from ... import containers, units
from ...utils.decorators import deprecated_args
from .._json import json_dumps
from .base import Writer, fabio

logger = logging.getLogger(__name__)

__all__ = ["DefaultAiWriter"]


class DefaultAiWriter(Writer):

    def __init__(self, filename, engine=None):
        """Constructor of the historical writer of azimuthalIntegrator.

        :param filename: name of the output file
        :param ai: integrator, should provide make_headers method.
        """
        super().__init__(filename, engine)
        self._filename = filename
        self._engine = engine
        self._already_written = False

    def init(self, fai_cfg=None, lima_cfg=None):
        pass

    def set_filename(self, filename):
        """
        Define the filename while will be used
        """
        self._filename = filename
        self._already_written = False

    def make_headers(self, hdr="#", has_mask=None, has_dark=None, has_flat=None,
                     polarization_factor=None, normalization_factor=None,
                     metadata=None):
        """
        :param hdr: string used as comment in the header
        :type hdr: str
        :param has_dark: save the darks filenames (default: no)
        :type has_dark: bool
        :param has_flat: save the flat filenames (default: no)
        :type has_flat: bool
        :param polarization_factor: the polarization factor
        :type polarization_factor: float

        :return: the header
        :rtype: str
        """
        if "make_headers" in dir(self._engine):
            header_lst = self._engine.make_headers("list")
        else:
            header = str(self._engine)
            if "\n" in header:
                header_lst = header.split()
            else:
                header_lst = [header]

        header_lst += [""
                       f"Mask applied: {has_mask}",
                       f"Dark current applied: {has_dark}",
                       f"Flat field applied: {has_flat}",
                       f"Polarization factor: {polarization_factor}",
                       f"Normalization factor: {normalization_factor}"]

        if metadata is not None:
            header_lst += ["", "Headers of the input frame:"]
            header_lst += [i.strip() for i in json_dumps(metadata, indent=2).split("\n")]
        header = "\n".join([f"{hdr} {i}" for i in header_lst])

        return header

    @deprecated_args({"intensity":"I"}, since_version="2025.10")
    def save1D(self,
                filename:str,
                dim1:numpy.ndarray,
                intensity:numpy.ndarray,
                error:numpy.ndarray|None=None,
                dim1_unit:units.Unit|str="2th_deg",
                has_mask:bool=None,
                has_dark:bool=False,
                has_flat:bool=False,
                polarization_factor:float|None=None,
                normalization_factor:float|None=None,
                metadata:dict|None=None):
        """This method save the result of a 1D integration as ASCII file.

        :param filename: the filename used to save the 1D integration
        :type filename: str
        :param dim1: the x coordinates of the integrated curve
        :type dim1: numpy.ndarray
        :param intensity: The integrated intensity
        :type intensity: numpy.ndarray
        :param error: the error bar for each intensity
        :type error: numpy.ndarray or None
        :param dim1_unit: the unit of the dim1 array
        :type dim1_unit: pyFAI.units.Unit
        :param has_mask: a mask was used
        :param has_dark: a dark-current was applied
        :param has_flat: flat-field was applied
        :param polarization_factor: the polarization factor
        :type polarization_factor: float, None
        :param normalization_factor: the monitor value
        :type normalization_factor: float, None
        :param metadata: JSON serializable dictionary containing the metadata
        """
        dim1_unit = units.to_unit(dim1_unit)
        with open(filename, "w", encoding="utf-8") as f:
            f.write(self.make_headers(has_mask=has_mask, has_dark=has_dark,
                                      has_flat=has_flat,
                                      polarization_factor=polarization_factor,
                                      normalization_factor=normalization_factor,
                                      metadata=metadata))
            try:
                f.write(f"\n# --> {filename}\n")
            except UnicodeError:
                f.write(f"\n# --> {filename.encode('utf8')}\n")
            if error is None:
                f.write(f"#{dim1_unit!s:14s} {'I':14s}\n")
                f.write("\n".join([f"{t:14.6e}  {i:14.6e}" for t, i in zip(dim1, intensity)]))
            else:
                f.write("#{str(dim1_unit):14s}  {'I':14s}  {'sigma':14s}\n")
                f.write("\n".join([f"{t:14.6e}  {i:14.6e} {s:14.6e}" for t, i, s in zip(dim1, intensity, error)]))
            f.write("\n")

    @deprecated_args({"intensity":"I"}, since_version="2025.10")
    def save2D(self,
                filename:str,
                intensity:numpy.ndarray,
                dim1:numpy.ndarray,
                dim2:numpy.ndarray,
                error:numpy.ndarray|None=None,
                dim1_unit:units.Unit|str="2th_deg",
                dim2_unit:units.Unit|str="chi_deg",
                has_mask:bool=None,
                has_dark:bool=False,
                has_flat:bool=False,
                polarization_factor:float|None=None,
                normalization_factor:float|None=None,
                metadata:dict|None=None,
                format_:str="edf"):
        """This method save the result of a 2D integration.

        :param filename: the filename used to save the 2D histogram
        :type filename: str
        :param dim1: the 1st coordinates of the histogram
        :type dim1: numpy.ndarray
        :param dim1: the 2nd coordinates of the histogram
        :type dim1: numpy.ndarray
        :param intensity: The integrated intensity
        :type intensity: numpy.ndarray
        :param error: the error bar for each intensity
        :type error: numpy.ndarray or None
        :param dim1_unit: the unit of the dim1 array
        :type dim1_unit: pyFAI.units.Unit
        :param dim2_unit: the unit of the dim2 array
        :type dim2_unit: pyFAI.units.Unit
        :param has_mask: a mask was used
        :param has_dark: a dark-current was applied
        :param has_flat: flat-field was applied
        :param polarization_factor: the polarization factor
        :type polarization_factor: float, None
        :param normalization_factor: the monitor value
        :type normalization_factor: float, None
        :param metadata: JSON serializable dictionary containing the metadata
        :param format_: file-format to be used (FabIO format)
        """
        if fabio is None:
            raise RuntimeError("FabIO module is needed to save images")
        if dim2_unit == "chi_deg" and isinstance(dim1_unit, (tuple, list)) and len(dim1_unit) == 2:
            dim1_unit, dim2_unit = (units.to_unit(i) for i in dim1_unit)
        else:
            dim1_unit = units.to_unit(dim1_unit)
            dim2_unit = units.to_unit(dim2_unit)

        # Remove \n and \t)
        engine_info = " ".join(str(self._engine).split())
        header = OrderedDict()
        header["Engine"] = engine_info

        if "make_headers" in dir(self._engine):
            header.update(self._engine.make_headers("dict"))

        header[f"{dim1_unit.name}_min"] = str(dim1.min())
        header[f"{dim1_unit.name}_max"] = str(dim1.max())
        header[f"{dim2_unit.name}_min"] = str(dim2.min())
        header[f"{dim2_unit.name}_min"] = str(dim2.max())

        header["has_mask_applied"] = str(has_mask)
        header["has_dark_correction"] = str(has_dark)
        header["has_flat_correction"] = str(has_flat)
        header["polarization_factor"] = str(polarization_factor)
        header["normalization_factor"] = str(normalization_factor)

        if metadata is not None:
            blacklist = ['HEADERID', 'IMAGE', 'BYTEORDER', 'DATATYPE', 'DIM_1',
                         'DIM_2', 'DIM_3', 'SIZE']
            for key, value in metadata.items():
                if key.upper() in blacklist or key in header:
                    continue
                else:
                    header[key] = value
        try:
            des_format = fabio.fabioformats.factory(format_ + "image")
            img = des_format.__class__(data=intensity, header=header)

            if error is not None:
                try:
                    img.append_frame(data=error, header={"EDF_DataBlockID": "1.Image.Error"})
                except Exception:
                    logger.warning("Multi-frame format needed to save errors, saving as %s", img)
            img.write(filename)
        except OSError:
            logger.error("IOError while writing %s", filename)

    def write(self, data):
        """
        Minimalistic method to limit the overhead.

        :param data: array with intensities or tuple (2th,I) or (I,2th,chi)\
        :type data: Integrate1dResult, Integrate2dResult
        """

        if self._already_written:
            raise Exception("This file format do not support multi frame. You have to change the filename.")
        self._already_written = True

        if isinstance(data, containers.Integrate1dResult):
            self.save1D(filename=self._filename,
                        dim1=data.radial,
                        intensity=data.intensity,
                        error=data.sigma,
                        dim1_unit=data.unit,
                        has_mask=data.has_mask_applied,
                        has_dark=data.has_dark_correction,
                        has_flat=data.has_flat_correction,
                        polarization_factor=data.polarization_factor,
                        normalization_factor=data.normalization_factor,
                        metadata=data.metadata)

        elif isinstance(data, containers.Integrate2dResult):
            self.save2D(filename=self._filename,
                        intensity=data.intensity,
                        dim1=data.radial,
                        dim2=data.azimuthal,
                        error=data.sigma,
                        dim1_unit=data.unit,
                        has_mask=data.has_mask_applied,
                        has_dark=data.has_dark_correction,
                        has_flat=data.has_flat_correction,
                        polarization_factor=data.polarization_factor,
                        normalization_factor=data.normalization_factor,
                        metadata=data.metadata)
        else:
            raise Exception(f"Unsupported data type: {type(data)}")

    def flush(self):
        pass

    def close(self):
        pass
