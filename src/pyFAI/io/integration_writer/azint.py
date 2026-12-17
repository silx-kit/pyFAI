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

"""NeXus writer following the NXazint1d and NXazint2d application definitions.

These application definitions were designed at MAX IV for the `azint` software:

- https://manual.nexusformat.org/classes/applications/NXazint1d.html
- https://manual.nexusformat.org/classes/applications/NXazint2d.html

Each frame is appended to the stack ``I[nImg, nRad]`` (1D) or ``I[nImg, nEta, nRad]`` (2D).
"""

__author__ = "Jérôme Kieffer"
__contact__ = "Jerome.Kieffer@ESRF.eu"
__license__ = "MIT"
__copyright__ = "European Synchrotron Radiation Facility, Grenoble, France"
__date__ = "02/11/2026"
__status__ = "development"
__docformat__ = 'restructuredtext'

import logging

import numpy

from ... import containers, units, version
from .._json import json_dumps
from ..integration_config import WorkerConfig, WorkerFiberConfig
from ..nexus import get_isotime, h5py
from .base import Writer
from .hdf5 import HDF5Writer

logger = logging.getLogger(__name__)

__all__ = ["AzintWriter"]

REFERENCE = ("G. Ashiotis, A. Deschildre, Z. Nawaz, J. P. Wright, D. Karkoulis, F. E. Picca and J. Kieffer, "
             "The fast azimuthal integration Python library: pyFAI, "
             "J. Appl. Cryst. (2015) 48, 510-519, https://doi.org/10.1107/S1600576715004306")
NOTE = ("Azimuthal angle chi as defined in pyFAI, "
        "see https://pyfai.readthedocs.io/en/stable/geometry.html")

# long_name of the radial axis allowed by NXazint, indexed by the space of the pyFAI unit
RADIAL_NAMES = {"q": "q", "2th": "2theta"}
# NeXus spelling of the units, indexed by the `unit_symbol` of the pyFAI unit
UNIT_SYMBOLS = {"deg": "degrees",
                "rad": "rad",
                "nm^{-1}": "1/nm",
                "\\AA^{-1}": "1/angstrom"}


def bin_edges(centers):
    """Calculate the edges of bins from their centers

    The edges lie half-way between consecutive centers, and the outer edges
    half a bin beyond the first and last centers.

    :param centers: 1D array with the position of the center of the bins
    :return: 1D array of size len(centers)+1 with the edges
    """
    centers = numpy.asarray(centers, dtype=numpy.float64)
    if centers.size < 2:
        raise ValueError("At least 2 bins are needed to define their edges")
    edges = numpy.empty(centers.size + 1, dtype=numpy.float64)
    edges[1:-1] = 0.5 * (centers[1:] + centers[:-1])
    edges[0] = centers[0] - 0.5 * (centers[1] - centers[0])
    edges[-1] = centers[-1] + 0.5 * (centers[-1] - centers[-2])
    return edges


class AzintWriter(HDF5Writer):
    """Writer for stacks of 1D or 2D integrated frames, as NXazint1d or NXazint2d.

    The dimensionality is taken from the first frame written. Only the results of
    the azimuthal integrator (:class:`Integrate1dResult` and :class:`Integrate2dResult`)
    are supported, fiber/grazing-incidence results are not.

    Layout of the NXentry::

        definition                    NXazint1d | NXazint2d
        solid_angle_applied, polarization_applied, normalization_applied, monitor_applied
        instrument:NXinstrument       name, monochromator (wavelength, energy), source (name, type, probe)
        reduction:NXprocess           program, version, date, reference, note, input:NXparameters
        monitor:NXmonitor             data[nImg]: normalization_factor of each frame
        data:NXdata                   I, I_errors, radial_axis(_edges), azimuthal_axis(_edges), norm
    """
    DATASET_NAME = "I"

    def __init__(self, filename, hpath=None, entry_template=None, append_frames=True, mode=HDF5Writer.MODE_ERROR,
                 instrument_name="unknown", source_name="unknown",
                 source_type="Synchrotron X-ray Source", source_probe="x-ray", chunksize=None, accumulators=False):
        """Constructor of a NXazint writer

        :param str filename: name of the file
        :param str hpath: name of the NXentry
        :param str entry_template: formattable template to create a new entry (if hpath is not specified)
        :param bool append_frames: when no index is given, append each frame after the previous one
        :param str mode: what to do with an existing file/entry, one of the HDF5Writer.MODE_*
        :param str instrument_name: name of the instrument (beamline)
        :param str source_name: name of the facility
        :param str source_type: type of source, as in NXsource/type
        :param str source_probe: type of probe, as in NXsource/probe
        :param int chunksize: number of frames per HDF5 chunk, by default as many as fit in 1 MiB
        :param bool accumulators: store also the accumulators of each frame, in float32 compressed with ZFP,
                                  in the NXcollection `data/accumulators`
        """
        HDF5Writer.__init__(self, filename, hpath=hpath, entry_template=entry_template,
                            append_frames=append_frames, mode=mode, chunksize=chunksize,
                            accumulators=accumulators)
        self.instrument_name = instrument_name
        self.source_name = source_name
        self.source_type = source_type
        self.source_probe = source_probe
        self.instrument_grp = None
        self.monitor_ds = None
        self.result_class = None
        self.frame_shape = None

    def __repr__(self):
        return f"NXazint writer on file {self.filename}:{self.hpath} {'' if self.intensity_ds else 'un'}initialized"

    def init(self, fai_cfg=None, lima_cfg=None):
        """Create the NXentry and the metadata independent of the frames

        :param fai_cfg: configuration of the worker, as a dictionary or a WorkerConfig, optional
        :param lima_cfg: configuration of the acquisition made by LIMA as a dictionary
        """
        if isinstance(fai_cfg, dict):
            integrator_class = fai_cfg.get("integrator_class", "AzimuthalIntegrator")
            if integrator_class != "AzimuthalIntegrator":
                raise TypeError(f"{self.__class__.__name__} does not support {integrator_class}")
            fai_cfg = WorkerConfig.from_dict(fai_cfg)
        elif isinstance(fai_cfg, WorkerFiberConfig):
            raise TypeError(f"{self.__class__.__name__} does not support fiber/grazing-incidence integration")
        Writer.init(self, fai_cfg, lima_cfg)
        with self._sem:
            self.entry_grp = self._require_main_entry(self._mode)
            self.nxs.h5.attrs["default"] = self.entry_grp.name.strip("/")
            self.entry_grp.attrs["default"] = "data"

            self.instrument_grp = self.nxs.new_class(self.entry_grp, "instrument", "NXinstrument")
            self.instrument_grp["name"] = str(self.instrument_name)
            self.nxs.new_class(self.instrument_grp, "monochromator", "NXmonochromator")
            source_grp = self.nxs.new_class(self.instrument_grp, "source", "NXsource")
            source_grp["name"] = str(self.source_name)
            source_grp["type"] = str(self.source_type)
            source_grp["probe"] = str(self.source_probe)

            self.process_grp = self.nxs.new_class(self.entry_grp, "reduction", "NXprocess")
            self.process_grp["program"] = "pyFAI"
            self.process_grp["version"] = version
            self.process_grp["date"] = get_isotime()
            self.process_grp["reference"] = REFERENCE
            self.process_grp["note"] = NOTE
            self.config_grp = self.nxs.new_class(self.process_grp, "input", "NXparameters")
            if isinstance(self.fai_cfg, WorkerConfig):
                self._write_parameters(self.fai_cfg.as_dict())
                poni = self.fai_cfg.poni
                wavelength = poni.get("wavelength") if isinstance(poni, dict) else getattr(poni, "wavelength", None)
                self._write_wavelength(wavelength)

            self.nxdata_grp = self.nxs.new_class(self.entry_grp, "data", "NXdata")
            self.nxdata_grp.attrs["signal"] = self.DATASET_NAME

    def _write_parameters(self, config):
        """Store the integration parameters in reduction/input

        :param config: dict with the configuration of the worker
        """
        for key, value in config.items():
            if value is None:
                continue
            if isinstance(value, (dict, list, tuple)):
                value = json_dumps(value)
            elif not isinstance(value, (bool, int, float, str)):
                value = str(value)
            self.config_grp[key] = value

    def _write_wavelength(self, wavelength):
        """Store the wavelength and the energy in the monochromator, once

        :param wavelength: wavelength in meter
        """
        mono = self.instrument_grp["monochromator"]
        if "wavelength" in mono or not wavelength:
            return
        wavelength_A = wavelength * 1e10
        mono["wavelength"] = wavelength_A
        mono["wavelength"].attrs["units"] = "angstrom"
        mono["energy"] = units.hc / wavelength_A
        mono["energy"].attrs["units"] = "keV"

    def _write_axis(self, name, positions, unit, long_name, edges_long_name):
        """Store an axis with its bin edges in the NXdata group

        :param name: name of the axis dataset, the edges are in `name`_edges
        :param positions: centers of the bins
        :param unit: pyFAI unit of the axis
        :param long_name: long_name of the axis
        :param edges_long_name: long_name of the edges
        """
        symbol = UNIT_SYMBOLS.get(unit.unit_symbol, unit.unit_symbol)
        for dsname, values, lname in ((name, positions, long_name),
                                      (name + "_edges", bin_edges(positions), edges_long_name)):
            ds = self.nxdata_grp.create_dataset(dsname, data=values)
            ds.attrs["units"] = symbol
            ds.attrs["long_name"] = lname

    def _init_frames(self, result):
        """Create everything which depends on the frames, from the first one

        :param result: Integrate1dResult or Integrate2dResult
        """
        do_2d = isinstance(result, containers.Integrate2dResult)
        self.result_class = result.__class__
        self.frame_shape = result.intensity.shape
        entry = self.entry_grp
        entry["definition"] = "NXazint2d" if do_2d else "NXazint1d"
        solid_angle = result.has_solidangle_correction
        if solid_angle is None and isinstance(self.fai_cfg, WorkerConfig):
            solid_angle = self.fai_cfg.correct_solid_angle
        entry["solid_angle_applied"] = bool(solid_angle)
        entry["polarization_applied"] = result.polarization_factor is not None
        # pyFAI always divides the signal by the sum of normalization
        entry["normalization_applied"] = True
        entry["monitor_applied"] = False

        if result.poni is not None:
            self._write_wavelength(result.poni.wavelength)

        radial_unit = units.to_unit(result.radial_unit if do_2d else result.unit)
        radial_name = RADIAL_NAMES.get(radial_unit.space)
        if radial_name is None:
            logger.warning("NXazint expects a radial axis in q or 2theta, got %s: the file will not be compliant",
                           radial_unit)
            radial_name = radial_unit.space
        self._write_axis("radial_axis", result.radial, radial_unit, radial_name, radial_name + " bin edges")
        if do_2d:
            azimuthal_unit = units.to_unit(result.azimuthal_unit, type_=units.AZIMUTHAL_UNITS)
            self._write_axis("azimuthal_axis", result.azimuthal, azimuthal_unit,
                             "azimuthal bin center", "azimuthal bin edges")
            axes = [".", "azimuthal_axis", "radial_axis"]
            self.nxdata_grp.attrs["interpretation"] = "image"
            entry["title"] = "2D azimuthally integrated data"
        else:
            axes = [".", "radial_axis"]
            self.nxdata_grp.attrs["interpretation"] = "spectrum"
            entry["title"] = "Azimuthally integrated data"
        self.nxdata_grp.attrs["axes"] = numpy.array(axes, dtype=h5py.special_dtype(vlen=str))

        if result.sum_normalization is not None:
            norm = numpy.asarray(result.sum_normalization)
            if norm.shape == self.frame_shape:
                ds = self.nxdata_grp.create_dataset("norm", data=norm)
                ds.attrs["units"] = "arbitrary units"
                ds.attrs["long_name"] = "effective number of pixels contributing to the corresponding bin"
            else:
                logger.warning("Normalization of shape %s does not match the frame %s: not saved",
                               norm.shape, self.frame_shape)

        self._init_stack(self.frame_shape, result.intensity.dtype, self.lima_cfg.get("number_of_frames", 0))
        self.intensity_ds = self._require_dataset(self.DATASET_NAME, result.intensity.dtype)
        self.intensity_ds.attrs["long_name"] = "intensity"

        monitor_grp = self.nxs.new_class(entry, "monitor", "NXmonitor")
        self.monitor_ds = monitor_grp.create_dataset("data", shape=self.shape[:1], chunks=self.chunk[:1],
                                                     maxshape=(None,), dtype=numpy.float64, fillvalue=numpy.nan)
        self.monitor_ds.attrs["long_name"] = "normalization factor (monitor) of each frame"

    def _require_dataset(self, name, dtype):
        """Create a stack of frames, extensible along the first dimension

        :param name: name of the dataset in the NXdata group
        :param dtype: data type of the frames
        :return: the HDF5 dataset
        """
        ds = self.nxdata_grp.create_dataset(name, shape=self.shape, dtype=dtype, chunks=self.chunk,
                                            maxshape=(None,) + self.chunk[1:], fillvalue=numpy.nan)
        ds.attrs["units"] = "arbitrary units"
        return ds

    def write(self, data, index=None):
        """Append (or write at `index`) the result of the integration of one frame

        :param data: Integrate1dResult or Integrate2dResult
        :param index: position of the frame in the stack, by default after the previous one
        """
        if not isinstance(data, (containers.Integrate1dResult, containers.Integrate2dResult)):
            raise TypeError(f"{self.__class__.__name__} needs an Integrate1dResult or an Integrate2dResult, got {type(data)}")
        if index is None:
            if self._append_frames:
                self._current_frame = 0 if self._current_frame is None else self._current_frame + 1
                index = self._current_frame
            else:
                index = 0
        with self._sem:
            if self.nxdata_grp is None:
                raise RuntimeError("Writer not initialized, call `init()` first")
            if self.result_class is None:
                self._init_frames(data)
            elif data.__class__ is not self.result_class or data.intensity.shape != self.frame_shape:
                raise ValueError(f"Frame {index} of type {type(data).__name__} and shape {data.intensity.shape} "
                                 f"differs from the first one: {self.result_class.__name__} {self.frame_shape}")
            sigma = data.sigma
            if sigma is not None and self.error_ds is None:
                self.error_ds = self._require_dataset(self.DATASET_NAME + "_errors", sigma.dtype)
                self.error_ds.attrs["long_name"] = "estimated intensity error"
            self._require_accumulators(data)
            self._grow(index + 1)
            self.intensity_ds[index] = data.intensity
            if sigma is not None:
                self.error_ds[index] = sigma
            monitor = 1.0 if data.normalization_factor is None else data.normalization_factor
            self.monitor_ds[index] = monitor
            self._write_accumulators(data, (index,))
            if monitor != 1.0 and not self.entry_grp["monitor_applied"][()]:
                self.entry_grp["monitor_applied"][()] = True

    def _stack_datasets(self):
        """List of the datasets stacking one element per frame: I, I_errors, accumulators and monitor/data

        :return: list of h5py.Dataset
        """
        stacks = HDF5Writer._stack_datasets(self)
        if self.monitor_ds is not None:
            stacks.append(self.monitor_ds)
        return stacks

    def flush(self, *args, **kwargs):
        """Flush the file on disk

        The axes are written with the first frame: the arguments of
        :meth:`HDF5Writer.flush` are accepted but ignored.
        """
        with self._sem:
            if not (self.nxs and self.nxs.h5):
                raise RuntimeError('No opened file')
            self.nxs.flush()

    def close(self):
        """Trim the stacks to the frames written, flush and close the file"""
        HDF5Writer.close(self)
        with self._sem:
            self.instrument_grp = None
            self.monitor_ds = None
