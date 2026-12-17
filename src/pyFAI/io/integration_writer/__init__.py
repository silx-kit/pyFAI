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

"""Writers for the results of integration, used by :class:`pyFAI.worker.Worker`.

One class per output format, all derived from :class:`Writer`:

- :class:`HDF5Writer`: stacks of 1D or 2D frames in a NeXus file (needs h5py)
- :class:`AzintWriter`: stacks of 1D or 2D frames following the NXazint1d/NXazint2d application definitions (needs h5py)
- :class:`DefaultAiWriter`: historical writer of the integrators (1D in ASCII, 2D with FabIO)
- :class:`AsciiWriter`: one ASCII file per frame
- :class:`FabioWriter`: one image file per frame, any format supported by FabIO
"""

__author__ = "Jérôme Kieffer"
__contact__ = "Jerome.Kieffer@ESRF.eu"
__license__ = "MIT"
__copyright__ = "European Synchrotron Radiation Facility, Grenoble, France"
__date__ = "02/11/2026"
__status__ = "production"
__docformat__ = 'restructuredtext'

from .ascii import AsciiWriter
from .azint import AzintWriter
from .base import Writer
from .default import DefaultAiWriter
from .hdf5 import HDF5Writer
from .image import FabioWriter

__all__ = ["Writer", "HDF5Writer", "AzintWriter", "DefaultAiWriter", "AsciiWriter", "FabioWriter",
           "save_integrate_result"]


def save_integrate_result(filename, result, title="title", sample="sample", instrument="beamline"):
    """Dispatcher for saving in different formats
    """
    if filename.endswith(".nxs"):
        writer = AzintWriter(filename, mode=AzintWriter.MODE_APPEND, instrument_name=instrument)
        writer.init()
        writer.write(result)
        writer.close()
    elif filename.endswith(".xrdml"):
        from ..xrdml import save_xrdml
        save_xrdml(filename, result)
    else:
        writer = DefaultAiWriter(filename, result.poni)
        writer.write(result)
