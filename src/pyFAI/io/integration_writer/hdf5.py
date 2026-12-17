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

"""HDF5/NeXus writer, stacking 1D or 2D integrated frames in nD datasets"""

__author__ = "Jérôme Kieffer"
__contact__ = "Jerome.Kieffer@ESRF.eu"
__license__ = "MIT"
__copyright__ = "European Synchrotron Radiation Facility, Grenoble, France"
__date__ = "02/11/2026"
__status__ = "production"
__docformat__ = 'restructuredtext'

import logging
import os
import posixpath

import numpy

import __main__ as main

from ... import containers, units, version
from .._json import json_dumps
from ..integration_config import WorkerConfig, WorkerFiberConfig
from ..nexus import Nexus, get_isotime, h5py
from .base import Writer

logger = logging.getLogger(__name__)

__all__ = ["HDF5Writer", "frames_per_chunk", "ACCUMULATORS"]


# Activating compression has an important performance penalty and,
# as we are saving Float32, the compression obtained is far from optimal
#
# # If compression is activated, the test pyFAI.test.test_io is likely to fail
#
# try:
#     import hdf5plugin
# except ImportError:
#     CMP = {}
# else:
#     CMP = hdf5plugin.Bitshuffle()
CMP = {}

# Default size of a chunk: it should fit in the chunk cache of HDF5, 1 MiB by default
CHUNK_BYTES = 1 << 20


# Accumulators stored per frame when requested: the intensity is sum_signal / sum_normalization.
# sum_crossed is not yet provided by the integrators, it is stored as soon as it is (#2980).
ACCUMULATORS = {"sum_signal": "sum of the signal",
                "sum_variance": "sum of the variance",
                "sum_normalization": "sum of the normalization",
                "sum_normalization2": "sum of the squared normalization",
                "sum_crossed": "sum of the cross-term of the variance, for an exact merge with the azimuthal error model"}


def zfp_compression():
    """Lossless (reversible) ZFP compression for h5py, from hdf5plugin

    :return: dict with the compression arguments of `create_dataset`, empty if hdf5plugin is not available
    """
    try:
        import hdf5plugin
    except ImportError:
        logger.warning("hdf5plugin is not available: the accumulators are not compressed")
        return {}
    return dict(hdf5plugin.Zfp(reversible=True))


def frames_per_chunk(frame_shape, dtype, chunksize=None):
    """Number of frames to store in one HDF5 chunk

    :param frame_shape: shape of one frame (or element of the stack)
    :param dtype: data type of the stack
    :param chunksize: number of frames requested by the user, None for automatic
    :return: `chunksize` if defined, else as many frames as fit in CHUNK_BYTES (at least 1)
    """
    if chunksize:
        return int(chunksize)
    nbytes = int(numpy.prod(frame_shape, dtype=numpy.int64)) * numpy.dtype(dtype).itemsize
    return max(1, CHUNK_BYTES // max(nbytes, 1))



class HDF5Writer(Writer):
    """
    Class allowing to write HDF5 Files.
    """
    CONFIG = "configuration"
    DATASET_NAME = "data"

    MODE_ERROR = "error"
    MODE_DELETE = "delete"
    MODE_APPEND = "append"
    MODE_OVERWRITE = "overwrite"

    def __init__(self, filename, hpath=None, entry_template=None, fast_scan_width=None, append_frames=False, mode=MODE_ERROR,
                 chunksize=None, accumulators=False):
        """
        Constructor of an HDF5 writer:

        :param str filename: name of the file
        :param str hpath: Name of the entry group that will contains the NXprocess.
        :param str entry_template: Formattable template to create a new entry (if hpath is not specified)
        :param int fast_scan_width: set it to define the width of
        :param int chunksize: number of frames per HDF5 chunk (rows of `fast_scan_width` frames in mapping mode).
                              By default, as many frames as fit in 1 MiB.
        :param bool accumulators: store also the accumulators of each frame (see ACCUMULATORS),
                                  in float32 compressed with ZFP, in the NXcollection `accumulators` of the NXdata
        """
        if chunksize is not None:
            chunksize = int(chunksize)
            if chunksize < 1:
                raise ValueError(f"chunksize must be a positive integer, got {chunksize}")
        self.chunksize = chunksize
        self.accumulators = bool(accumulators)
        self.accumulators_grp = None
        self.accumulators_ds = {}  # name -> h5py.Dataset, created at the first frame providing them
        Writer.__init__(self, filename)
        if entry_template is None:
            entry_template = "entry_{num:04}"
        self._entry_template = entry_template

        self.hpath = hpath

        self.fast_scan_width = None
        if fast_scan_width is not None:
            try:
                self.fast_scan_width = int(fast_scan_width)
            except ValueError:
                pass
        self.nxs = None
        self.entry_grp = None
        self.process_grp = None
        self.nxdata_grp = None
        self.intensity_ds = None
        self.error_ds = None
        self.stored_input = set()

        self.config_grp = None
        self.radial_ds = None
        self.azimuthal_ds = None
        self.inplane_ds = None
        self.outofplane_ds = None
        self.has_radial_values = False
        self.has_azimuthal_values = False
        self.has_ip_values = False
        self.has_oop_values = False
        self.has_error_values = False
        self.chunk = None
        self.shape = None
        self._nb_written = 0  # number of elements (frames or rows) of the stacks actually written
        self._nb_expected = 0  # number of elements announced by the acquisition
        self.ndim = None
        self._current_frame = None
        self._append_frames = append_frames
        self._mode = mode

    def __repr__(self):
        return f"HDF5 writer on file {self.filename}:{self.hpath} {'' if self.intensity_ds else 'un'}initialized"


    @property
    def do2D(self):
        if self.shape:
            return len(self.shape)>=3

    def _require_main_entry(self, mode):
        """
        Create and return the main entry used to store the data processing.

        Update `self.hpath` is needed.

        Load and return the entry while will contains the data processing.

        According to modes, this function will delete and recreate the file,
        or append the data to a new entry, or overwrite the existing entry.
        """
        if h5py is None:
            logger.error("No h5py library, no chance")
            raise RuntimeError("No h5py library, no chance")

        try:
            if mode == self.MODE_DELETE:
                self.nxs = Nexus(self.filename, mode="w", creator="pyFAI")
            else:
                self.nxs = Nexus(self.filename, mode="a", creator="pyFAI")
        except OSError:  # typically a corrupted HDF5 file !
            if mode == self.MODE_DELETE:
                logger.error("File can't be read. File %s deleted.", self.filename)
                os.unlink(self.filename)
                self.nxs = Nexus(self.filename, mode="w", creator="pyFAI")
            else:
                raise

        name = self.hpath or self._entry_template.split("_")[0]
        if "/" in name:
            logger.error("NXentry should always be at the NXroot level. Please consider using a NXsubentry then")
            force_name = True
        else:
            force_name = False

        try:
            entry = self.nxs.new_entry(entry=name, program_name="pyFAI",
                                       title=None, force_name=force_name)
        except TypeError:  # object already exists
            nb_entries = len(self.nxs.get_entries())
            entry_base = self.hpath or self._entry_template.split("_")[0]
            entry_name = f"{entry_base}_{nb_entries:04d}"
            if mode == self.MODE_OVERWRITE:
                del self.nxs.h5[entry_name]
                entry = self.nxs.new_entry(entry=entry_name, force_name=True,
                                           program_name="pyFAI", title=None)
            elif mode == self.MODE_ERROR:
                raise OSError(f"Entry name {self.filename}::{entry_name} already exists")
            elif mode == self.MODE_APPEND:
                while entry_name in self.nxs.h5:
                    nb_entries += 1
                    entry_name = f"{entry_base}_{nb_entries:04d}"
                entry = self.nxs.new_entry(entry=entry_name, force_name=True,
                                           program_name="pyFAI", title=None)
            else:
                raise RuntimeError()
        entry["program_name"].attrs["version"] = version
        self.hpath = entry.name
        return entry

    def init(self, fai_cfg=None, lima_cfg=None):
        """
        Initializes the HDF5 file for writing
        :param fai_cfg: the configuration of the worker as a dictionary|WorkerConfig
        :param lima_cfg: the configuration of the acquisition made by LIMA as a dictionary
        """
        logger.debug("Init")
        if isinstance(fai_cfg, dict):
            integrator_class = fai_cfg.get("integrator_class", "AzimuthalIntegrator")
            if integrator_class == "AzimuthalIntegrator":
                fai_cfg = WorkerConfig.from_dict(fai_cfg)
            elif integrator_class == "FiberIntegrator":
                fai_cfg = WorkerFiberConfig.from_dict(fai_cfg)
            else:
                raise TypeError(f"{integrator_class} is not a valid integrator class")
        Writer.init(self, fai_cfg, lima_cfg)
        with self._sem:
            if logger.isEnabledFor(logging.DEBUG):
                fai_cfg.save("fai_cfg.debug.json")
                with open("lima_cfg.debug.json", "w", encoding="utf-8") as w:
                    w.write(json_dumps(self.lima_cfg, indent=4))

            #self.fai_cfg.nbpt_rad = 1000 if self.fai_cfg.nbpt_rad is None else self.fai_cfg.nbpt_rad

            self.entry_grp = self._require_main_entry(self._mode)

            self.nxs.h5.attrs["default"] = self.entry_grp.name.strip("/")

            self.process_grp = self.nxs.new_class(self.entry_grp, "integrate", class_type="NXprocess")
            self.process_grp["program"] = getattr(main, '__file__', 'pyFAI')
            self.process_grp["version"] = version
            self.process_grp["date"] = get_isotime()
            self.process_grp["sequence_index"] = 1


            self.nxdata_grp = self.nxs.new_class(self.process_grp, "results", "NXdata")
            self.nxdata_grp.attrs["signal"] = self.DATASET_NAME
            self.process_grp.attrs["default"] = posixpath.relpath(self.nxdata_grp.name, self.process_grp.name)
            self.entry_grp.attrs["default"] = posixpath.relpath(self.nxdata_grp.name, self.entry_grp.name)

            self.config_grp = self.nxs.new_class(self.process_grp, self.CONFIG, "NXnote")
            self.config_grp.attrs["desc"] = "PyFAI worker configuration"
            self.config_grp["type"] = "text/json"
            self.config_grp["data"] = json_dumps(self.fai_cfg.as_dict(),
                                                 indent=2,
                                                 separators=(",\r\n", ": "))

            if type(fai_cfg) is WorkerConfig:
                self._init_azimuthal()
            elif type(fai_cfg) is WorkerFiberConfig:
                self._init_fiber()

    def _init_azimuthal(self):
        self.fai_cfg.nbpt_rad = 1000 if self.fai_cfg.nbpt_rad is None else self.fai_cfg.nbpt_rad
        unit = self.fai_cfg.unit
        if unit is None:
            unit = self.fai_cfg.unit = units.TTH_DEG
        rad_name = unit.space
        rad_unit = unit.unit_symbol

        self.radial_ds = self.nxdata_grp.require_dataset("radial", (self.fai_cfg.nbpt_rad,), numpy.float32)
        self.radial_ds.attrs["unit"] = rad_unit
        self.radial_ds.attrs["interpretation"] = "scalar"
        self.radial_ds.attrs["name"] = rad_name
        self.radial_ds.attrs["long_name"] = f"Diffraction radial direction {rad_name} ({rad_unit})"

        if self.fai_cfg.do_2D:
            self.azimuthal_ds = self.nxdata_grp.require_dataset("chi", (self.fai_cfg.nbpt_azim,), numpy.float32)
            self.azimuthal_ds.attrs["unit"] = "deg"
            self.azimuthal_ds.attrs["interpretation"] = "scalar"
            self.azimuthal_ds.attrs["long_name"] = "Azimuthal angle χ (degree)"
            self.nxdata_grp["title"] = "2D azimuthaly integrated data"
        else:
            self.nxdata_grp["title"] = "Azimuthaly integrated data"

        if self.fast_scan_width:
            self.fast_motor = self.entry_grp.require_dataset("fast", (self.fast_scan_width,), numpy.float32)
            self.fast_motor.attrs["long_name"] = "Fast motor position"
            self.fast_motor.attrs["interpretation"] = "scalar"
            if self.fai_cfg.do_2D:
                chunk = (1, self.fast_scan_width, self.fai_cfg.nbpt_azim, self.fai_cfg.nbpt_rad)
                self.ndim = 4
                axis_definition = [".", "fast", "chi", "radial"]
            else:
                chunk = 1, self.fast_scan_width, self.fai_cfg.nbpt_rad
                self.ndim = 3
                axis_definition = [".", "fast", "radial"]
        else:
            if self.fai_cfg.do_2D:
                axis_definition = [".", "chi", "radial"]
                chunk = (1, self.fai_cfg.nbpt_azim, self.fai_cfg.nbpt_rad)
                self.ndim = 3
            else:
                axis_definition = [".", "radial"]
                chunk = (1, self.fai_cfg.nbpt_rad)
                self.ndim = 2

        utf8vlen_dtype = h5py.special_dtype(vlen=str)
        self.nxdata_grp.attrs["axes"] = numpy.array(axis_definition, dtype=utf8vlen_dtype)

        if self.DATASET_NAME in self.nxdata_grp:
            del self.nxdata_grp[self.DATASET_NAME]
        nb_expected = self.lima_cfg.get("number_of_frames", 0)
        if nb_expected > 0 and self.fast_scan_width is not None:
            nb_expected = 1 + nb_expected // self.fast_scan_width
        dtype = self.lima_cfg.get("dtype")
        if dtype is None:
            dtype = numpy.float32
        else:
            dtype = numpy.dtype(dtype)
        self._init_stack(chunk[1:], dtype, nb_expected)
        self.intensity_ds = self._require_dataset(self.DATASET_NAME, dtype=dtype)
        name = "Mapping " if self.fast_scan_width else "Scanning "
        name += "2D" if self.fai_cfg.do_2D else "1D"
        name += " experiment"
        self.entry_grp["title"] = name

    def _init_fiber(self):
        self.fai_cfg.npt_ip = 1000 if self.fai_cfg.npt_ip is None else self.fai_cfg.npt_ip
        self.fai_cfg.npt_oop = 1000 if self.fai_cfg.npt_oop is None else self.fai_cfg.npt_oop

        ip = self.fai_cfg.unit_ip
        oop = self.fai_cfg.unit_oop

        ip_name= ip.space
        oop_name = oop.space
        ip_unit = ip.unit_symbol
        oop_unit =oop.unit_symbol

        if self.fai_cfg.do_2D or (not self.fai_cfg.do_2D and self.fai_cfg.vertical_integration):
            self.outofplane_ds = self.nxdata_grp.require_dataset("out-of-plane", (self.fai_cfg.npt_oop,), numpy.float32)
            self.outofplane_ds.attrs.update({
                "unit" : oop_unit,
                "interpretation" : "scalar",
                "name" : oop_name,
                "long_name" : f"Diffraction out-of-plane direction {oop_name} ({oop_unit})"
            })
        if self.fai_cfg.do_2D or (not self.fai_cfg.do_2D and not self.fai_cfg.vertical_integration):
            self.inplane_ds = self.nxdata_grp.require_dataset("in-plane", (self.fai_cfg.npt_ip,), numpy.float32)
            self.inplane_ds.attrs.update({
                "unit" : ip_unit,
                "interpretation" : "scalar",
                "name" : ip_name,
                "long_name" : f"Diffraction out-of-plane direction {ip_name} ({ip_unit})"
            })

        if self.fai_cfg.do_2D:
            self.nxdata_grp["title"] = "2D Fiber/Grazing-Incidence integrated data"
        else:
            self.nxdata_grp["title"] = "1D Fiber/Grazing-Incidence integrated data"

        if self.fast_scan_width:
            self.fast_motor = self.entry_grp.require_dataset("fast", (self.fast_scan_width,), numpy.float32)
            self.fast_motor.attrs["long_name"] = "Fast motor position"
            self.fast_motor.attrs["interpretation"] = "scalar"
            if self.fai_cfg.do_2D:
                chunk = 1, self.fast_scan_width, self.fai_cfg.npt_oop, self.fai_cfg.npt_ip
                self.ndim = 4
                axis_definition = [".", "fast", "out-of-plane", "in-plane"]
            elif self.fai_cfg.vertical_integration:
                chunk = 1, self.fast_scan_width, self.fai_cfg.npt_oop
                self.ndim = 3
                axis_definition = [".", "fast", "out-of-plane"]
            elif not self.fai_cfg.vertical_integration:
                chunk = 1, self.fast_scan_width, self.fai_cfg.npt_ip
                self.ndim = 3
                axis_definition = [".", "fast", "in-plane"]
        else:
            if self.fai_cfg.do_2D:
                axis_definition = [".", "out-of-plane", "in-plane"]
                chunk = 1, self.fai_cfg.npt_oop, self.fai_cfg.npt_ip
                self.ndim = 3
            elif self.fai_cfg.vertical_integration:
                axis_definition = [".", "in-plane"]
                chunk = 1, self.fai_cfg.npt_ip
                self.ndim = 2
            elif not self.fai_cfg.vertical_integration:
                axis_definition = [".", "out-of-plane"]
                chunk = 1, self.fai_cfg.npt_oop
                self.ndim = 2

        utf8vlen_dtype = h5py.special_dtype(vlen=str)
        self.nxdata_grp.attrs["axes"] = numpy.array(axis_definition, dtype=utf8vlen_dtype)

        if self.DATASET_NAME in self.nxdata_grp:
            del self.nxdata_grp[self.DATASET_NAME]
        nb_expected = self.lima_cfg.get("number_of_frames", 0)
        if nb_expected > 0 and self.fast_scan_width is not None:
            nb_expected = 1 + nb_expected // self.fast_scan_width
        dtype = self.lima_cfg.get("dtype")
        if dtype is None:
            dtype = numpy.float32
        else:
            dtype = numpy.dtype(dtype)
        self._init_stack(chunk[1:], dtype, nb_expected)
        self.intensity_ds = self._require_dataset(self.DATASET_NAME, dtype=dtype)
        name = "Mapping " if self.fast_scan_width else "Scanning "
        name += "2D" if self.fai_cfg.do_2D else "1D"
        name += " experiment"
        self.entry_grp["title"] = name

    def _get_chunksize(self, element_shape, dtype):
        """Number of elements of the stack in one HDF5 chunk

        :param element_shape: shape of one element of the stack (frame or row of frames)
        :param dtype: data type of the stack
        :return: `chunksize` if defined, else the number of elements fitting in CHUNK_BYTES
        """
        return frames_per_chunk(element_shape, dtype, self.chunksize)

    def _init_stack(self, element_shape, dtype, nb_expected=0):
        """Define the chunk and the initial shape of the stacks of frames

        :param element_shape: shape of one element of the stack (frame or row of frames)
        :param dtype: data type of the stack
        :param nb_expected: number of elements announced by the acquisition, 0 if unknown
        """
        element_shape = tuple(element_shape)
        chunksize = self._get_chunksize(element_shape, dtype)
        self._nb_expected = max(int(nb_expected), 0)
        self._nb_written = 0
        self.chunk = (chunksize,) + element_shape
        self.shape = (self._nb_expected or chunksize,) + element_shape

    def _stack_datasets(self):
        """List of the datasets stacking one element per frame, along their first dimension

        :return: list of h5py.Dataset
        """
        return [ds for ds in (self.intensity_ds, self.error_ds) if ds is not None] + list(self.accumulators_ds.values())

    def _require_accumulators(self, result):
        """Create the stacks of the accumulators provided by `result`, if requested

        Stacks are float32, compressed with ZFP (lossless) and chunked like the intensity.
        Missing accumulators (None or not computed) are created as soon as a frame provides them.
        Must be called with `self._sem` acquired, before `_grow`.

        :param result: IntegrateResult (anything else has no accumulators)
        """
        if not self.accumulators:
            return
        for name, long_name in ACCUMULATORS.items():
            if name in self.accumulators_ds or getattr(result, name, None) is None:
                continue
            if self.accumulators_grp is None:
                self.accumulators_grp = self.nxs.new_class(self.nxdata_grp, "accumulators", "NXcollection")
                self.accumulators_grp.attrs["description"] = "Accumulators of each frame: intensity = sum_signal / sum_normalization"
            ds = self.accumulators_grp.create_dataset(name, shape=self.shape, dtype=numpy.float32, chunks=self.chunk,
                                                      maxshape=(None,) + self.chunk[1:], **zfp_compression())
            ds.attrs["long_name"] = long_name
            ds.attrs["interpretation"] = "image" if self.do2D else "spectrum"
            self.accumulators_ds[name] = ds

    def _write_accumulators(self, result, position):
        """Store the accumulators of one frame

        Must be called with `self._sem` acquired, after `_grow`.

        :param result: IntegrateResult
        :param position: index of the frame in the stacks, as a tuple
        """
        for name, ds in self.accumulators_ds.items():
            value = getattr(result, name, None)
            if value is not None:
                ds[position] = value

    def _grow(self, size):
        """Resize the stacks so that they hold at least `size` elements

        The stacks grow by whole chunks: the new size is rounded up to a multiple of the chunksize.
        Stacks created after the first frames (like errors) are aligned on the intensity.
        Must be called with `self._sem` acquired.

        :param size: number of elements needed along the first dimension
        """
        self._nb_written = max(self._nb_written, size)
        new_size = self.intensity_ds.shape[0]
        if size > new_size:
            chunksize = self.chunk[0]
            new_size = chunksize * ((size + chunksize - 1) // chunksize)
        for ds in self._stack_datasets():
            if ds.shape[0] != new_size:
                ds.resize(new_size, axis=0)

    def _trim(self):
        """Shrink the stacks to the number of elements written (or announced)

        Removes the empty frames left by the growth by whole chunks.
        Must be called with `self._sem` acquired.
        """
        size = max(self._nb_written, self._nb_expected)
        for ds in self._stack_datasets():
            if ds.shape[0] > size:
                ds.resize(size, axis=0)

    def flush(self, radial=None, azimuthal=None, ip=None, oop=None):
        """
        Update some data like axis units and so on.

        :param radial: position in radial direction
        :param  azimuthal: position in azimuthal direction
        :param  ip: position in in-plane direction (only for FiberIntegrator)
        :param  oop: position in out-of-plane direction (only for FiberIntegrator)
        """
        with self._sem:
            if not (self.nxs and self.nxs.h5):
                raise RuntimeError('No opened file')
            if radial is not None:
                if radial.shape == self.radial_ds.shape:
                    self.radial_ds[:] = radial
                else:
                    logger.warning("Unable to assign radial axis position")
            if azimuthal is not None:
                if azimuthal.shape == self.azimuthal_ds.shape:
                    self.azimuthal_ds[:] = azimuthal
                else:
                    logger.warning("Unable to assign azimuthal axis position")
            if ip is not None:
                if ip.shape == self.inplane_ds.shape:
                    self.inplane_ds[:] = ip
                else:
                    logger.warning("Unable to assign in-plane axis position")
            if oop is not None:
                if oop.shape == self.outofplane_ds.shape:
                    self.outofplane_ds[:] = oop
                else:
                    logger.warning("Unable to assign out-of-plane axis position")
            self.nxs.flush()

    def close(self):
        logger.debug("Close")
        if self.nxs:
            self.flush()
            with self._sem:
                self._trim()
                # Remove any links to HDF5 file
                self.entry_grp = None
                self.nxdata_grp = None
                self.config_grp = None
                self.process_grp = None
                self.intensity_ds = None
                self.error_ds = None
                self.accumulators_grp = None
                self.accumulators_ds = {}
                self.radial_ds = None
                self.azimuthal_ds = None
                self.inplane_ds = None
                self.outofplane_ds = None
                self.fast_motor = None
                # Close the file
                self.nxs.close()
                self.nxs = None

    def write(self, data, index=None):
        """
        Minimalistic method to limit the overhead.
        :param data: array with intensities or tuple (2th,I) or (I,2th,chi)
        """
        if index is None:
            if self._append_frames:
                if self._current_frame is None:
                    self._current_frame = 0
                else:
                    self._current_frame = self._current_frame + 1
                index = self._current_frame
            else:
                index = 0
        logger.debug("Write frame %s", index)
        radial = None
        azimuthal = None
        inplane = None
        outofplane = None
        error = None
        if isinstance(data, containers.Integrate1dResult):
            intensity = data.intensity
            radial = data.radial
            error = data.sigma
        elif isinstance(data, containers.Integrate2dResult):
            intensity = data.intensity
            radial = data.radial
            azimuthal = data.azimuthal
            error = data.sigma
        elif isinstance(data, containers.Integrate1dFiberResult):
            intensity = data.intensity
            if data.vertical_integration is True:
                outofplane = data.integrated
            elif data.vertical_integration is False:
                inplane = data.integrated
            else:
                radial = data.integrated
            error = data.sigma
        elif isinstance(data, containers.Integrate2dFiberResult):
            intensity = data.intensity
            inplane = data.inplane
            outofplane = data.outofplane
            error = data.sigma
        elif isinstance(data, numpy.ndarray):
            intensity = data
        elif isinstance(data, (list, tuple)):
            n = len(data)
            if n == 2:
                radial, intensity = data
            elif n == 3:
                if data[0].ndim == 2:
                    intensity, radial, azimuthal = data
                else:
                    radial, intensity, error = data
        with self._sem:
            if self.intensity_ds is None:
                logger.warning("Writer not initialized !")
                return
            if error is not None and self.error_ds is None:
                self.error_ds = self._require_dataset(self.DATASET_NAME + "_errors", dtype=error.dtype)
            self._require_accumulators(data)

            if self.fast_scan_width:
                position = (index // self.fast_scan_width, index % self.fast_scan_width)
            else:
                position = (index,)
            self._grow(position[0] + 1)
            self.intensity_ds[position] = intensity
            if error is not None:
                self.error_ds[position] = error
            self._write_accumulators(data, position)

            if (not self.has_azimuthal_values) and \
               (azimuthal is not None) and \
               self.azimuthal_ds is not None:
                self.azimuthal_ds[:] = azimuthal
            if (not self.has_azimuthal_values) and \
               (azimuthal is not None) and \
               self.azimuthal_ds is not None:
                self.azimuthal_ds[:] = azimuthal
                self.has_azimuthal_values = True
            if (not self.has_radial_values) and \
               (radial is not None) and \
               self.radial_ds is not None:
                self.radial_ds[:] = radial
                self.has_radial_values = True
            if (not self.has_ip_values) and \
               (inplane is not None) and \
               self.inplane_ds is not None:
                self.inplane_ds[:] = inplane
                self.has_ip_values = True
            if (not self.has_oop_values) and \
               (outofplane is not None) and \
               self.outofplane_ds is not None:
                self.outofplane_ds[:] = outofplane
                self.has_oop_values = True

    def _require_dataset(self, name, dtype):
        """Returns the dataset to store data/error ."""
        kwargs = {  "shape": self.shape,
                    "dtype": dtype,
                    "chunks": self.chunk,
                    "maxshape": (None,) + self.chunk[1:]
        }
        if self.do2D:
            result = self.nxdata_grp.require_dataset(name,
                                                    **kwargs,
                                                    **CMP)
            result.attrs["interpretation"] = "image"
        else:
            result = self.nxdata_grp.require_dataset(name,
                                                    **kwargs)
            result.attrs["interpretation"] = "spectrum"
        return result

    def set_hdf5_input_dataset(self, dataset):
        "record the input dataset with an external link"
        if not isinstance(dataset, h5py.Dataset):
            return
        if not (self.nxs and self.nxs.h5 and self.entry_grp):
            return
        id_ = id(dataset)
        if id_ in self.stored_input:
            return
        else:
            self.stored_input.add(id_)
        # Process 0: measurement group
        if "measurement" in self.entry_grp:
            measurement_grp = self.entry_grp["measurement"]
        else:
            measurement_grp = self.nxs.new_class(self.entry_grp, "measurement", "NXdata")
        here = os.path.dirname(os.path.abspath(self.nxs.filename))
        there = os.path.abspath(dataset.file.filename)
        name = f"images_{len(self.stored_input):04d}"
        measurement_grp[name] = h5py.ExternalLink(os.path.relpath(there, here), dataset.name)
        if "signal" not in measurement_grp.attrs:
            measurement_grp.attrs["signal"] = name
