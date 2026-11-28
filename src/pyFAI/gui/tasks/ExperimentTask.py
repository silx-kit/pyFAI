# /*##########################################################################
#
# Copyright (C) 2016-2018 European Synchrotron Radiation Facility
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
#
# ###########################################################################*/

__authors__ = ["Valentin Valls", "Jérôme Kieffer"]
__license__ = "MIT"
__date__ = "28/11/2026"

import html
import logging
import pprint

import numpy
import silx.gui.plot
from silx.gui import icons, qt

import pyFAI.detectors
import pyFAI.utils
from pyFAI.calibrant import Calibrant

from ..CalibrationContext import CalibrationContext
from ..dialog.DetectorSelectorDialog import DetectorSelectorDialog
from ..helper.SynchronizePlotBackground import SynchronizePlotBackground
from ..helper.SynchronizeRawView import SynchronizeRawView
from ..model import MarkerModel
from ..utils import FilterBuilder, units, validators
from .AbstractCalibrationTask import AbstractCalibrationTask

_logger = logging.getLogger(__name__)


def formatDetectorSizes(detector) -> tuple[str, str]:
    """Pretty-print the detector shape and pixel size after binning.

    :param detector: Detector instance, its `binning` is taken into account
    :return: 2-tuple of strings (binned size, binned pixel size), "N.A." when unavailable
    """
    try:
        shape = detector.shape
        size = f"{shape[0]} × {shape[1]}"
    except Exception as e:
        # Is the detector without shape?
        _logger.debug(e, exc_info=True)
        size = "N.A."

    try:
        pixelSize = " × ".join(
            f"{s * 10 ** 6:0.1f}" for s in (detector.pixel1, detector.pixel2))
    except Exception as e:
        # Is heterogeneous detectors have pixel size?
        _logger.debug(e, exc_info=True)
        pixelSize = "N.A."

    return size, pixelSize


def formatDetectorConfiguration(detector) -> str:
    """Return the detector's full configuration formatted for an info tooltip.

    :param detector: Detector whose details are displayed in the experiment panel
    :return: HTML-escaped, readable detector configuration
    """
    configuration = {
        "class": detector.__class__.__name__,
        "shape": detector.shape,
        "max_shape": detector.max_shape,
        "binning": detector.binning,
        "pixel_size_m": (detector.pixel1, detector.pixel2),
        "configuration": detector.get_config(),
    }
    details = pprint.pformat(configuration, sort_dicts=True)
    return html.escape(details)


class ExperimentTask(AbstractCalibrationTask):

    def _initGui(self):
        qt.loadUi(pyFAI.utils.get_ui_file("calibration-experiment.ui"), self)
        icon = icons.getQIcon("pyfai:gui/icons/task-settings")
        self.setWindowIcon(icon)

        self.initNextStep()

        self._detectorLabel.setAcceptDrops(True)
        self._image.setAcceptDrops(True)
        self._mask.setAcceptDrops(True)
        self._dark.setAcceptDrops(True)
        self._flat.setAcceptDrops(True)

        self._imageLoader.setDialogTitle("Load calibration image")
        self._maskLoader.setDialogTitle("Load mask image")
        self._darkLoader.setDialogTitle("Load dark-current image")
        self._flatLoader.setDialogTitle("Load flat-field image")

        self._customDetector.clicked.connect(self.__customDetector)
        self._detectorInfo.setIcon(
            qt.QApplication.style().standardIcon(qt.QStyle.SP_MessageBoxInformation))

        self.__plot = self.__createPlot(parent=self._imageHolder)
        self.__plot.setObjectName("plot-experiment")
        self.__plotBackground = SynchronizePlotBackground(self.__plot)

        layout = qt.QVBoxLayout(self._imageHolder)
        layout.addWidget(self.__plot)
        layout.setContentsMargins(1, 1, 1, 1)
        self._imageHolder.setLayout(layout)

        self._detectorFileDescription.setElideMode(qt.Qt.ElideMiddle)

        #self._calibrant.setFileLoadable(True)
        self._calibrant.sigLoadFileRequested.connect(self.loadCalibrant)
        recentCalibrants = CalibrationContext.instance().getRecentCalibrants().value()
        self._calibrant.setRecentCalibrants(recentCalibrants)

        self.__synchronizeRawView = SynchronizeRawView()
        self.__synchronizeRawView.registerTask(self)
        self.__synchronizeRawView.registerPlot(self.__plot)

        validator = validators.AdvancedDoubleValidator(self)
        validator.setBottom(0)
        validator.setIncludedBound(False, True)
        validator.setAllowEmpty(True)
        self._energy.setValidator(validator)
        self._wavelength.setValidator(validator)
        super()._initGui()

    def aboutToClose(self):
        super().aboutToClose()
        recentCalibrants = self._calibrant.recentCalibrants()
        CalibrationContext.instance().getRecentCalibrants().setValue(recentCalibrants)

    def __createPlot(self, parent):
        plot = silx.gui.plot.PlotWidget(parent=parent)
        plot.setKeepDataAspectRatio(True)
        plot.setDataMargins(0.1, 0.1, 0.1, 0.1)
        plot.setGraphXLabel("X")
        plot.setGraphYLabel("Y")

        colormap = CalibrationContext.instance().getRawColormap()
        plot.setDefaultColormap(colormap)

        from silx.gui.plot import tools
        toolBar = tools.InteractiveModeToolBar(parent=self, plot=plot)
        plot.addToolBar(toolBar)
        toolBar = tools.ImageToolBar(parent=self, plot=plot)
        colormapDialog = CalibrationContext.instance().getColormapDialog()
        toolBar.getColormapAction().setColormapDialog(colormapDialog)
        plot.addToolBar(toolBar)

        toolBar = qt.QToolBar(self)
        plot3dAction = qt.QAction(self)
        plot3dAction.setIcon(icons.getQIcon("pyfai:gui/icons/3d"))
        plot3dAction.setText("3D visualization")
        plot3dAction.setToolTip("Display a 3D visualization of the detector")
        plot3dAction.triggered.connect(self.__display3dDialog)
        toolBar.addAction(plot3dAction)
        plot.addToolBar(toolBar)

        return plot

    def __display3dDialog(self):
        from ..dialog.Detector3dDialog import Detector3dDialog
        dialog = Detector3dDialog(self)

        settings = self.model().experimentSettingsModel()
        detector = settings.detectorModel().detector()
        image = settings.image().value()
        mask = settings.mask().value()
        colormap = CalibrationContext.instance().getRawColormap()
        dialog.setData(detector=detector,
                       image=image, mask=mask, colormap=colormap,
                       geometry=None)
        (dialog).exec()

    def _updateModel(self, model):
        self.__synchronizeRawView.registerModel(model.rawPlotView())

        settings = model.experimentSettingsModel()

        self._calibrant.setCalibrantModel(settings.calibrantModel())
        self._detectorLabel.setDetectorModel(settings.detectorModel())
        self._image.setModel(settings.image())
        self._imageLoader.setModel(settings.image())
        self._mask.setModel(settings.mask())
        self._maskLoader.setModel(settings.mask())
        self._dark.setModel(settings.dark())
        self._darkLoader.setModel(settings.dark())
        self._flat.setModel(settings.flat())
        self._flatLoader.setModel(settings.flat())

        self._wavelength.setModelUnit(units.Unit.METER_WL)
        self._wavelength.setDisplayedUnit(units.Unit.ANGSTROM)
        self._energy.setModelUnit(units.Unit.METER_WL)
        self._energy.setDisplayedUnit(units.Unit.ENERGY)
        self._wavelength.setModel(settings.wavelength())
        self._energy.setModel(settings.wavelength())

        self.__parallaxChangedUpdateModel()  # Initialize & wire
        self._detectorParallax.toggled.connect(self.__parallaxChangedUpdateModel)

        settings.image().changed.connect(self.__imageUpdated)

        settings.calibrantModel().changed.connect(self.__calibrantChanged)
        settings.detectorModel().changed.connect(self.__detectorModelUpdated)
        settings.wavelength().changed.connect(self.__waveLengthChanged)
        settings.parallaxCorrection().changed.connect(self.__parallaxChangedUpdateUI)

        settings.changed.connect(self.__settingsChanged)

        self.__imageUpdated()
        self.__waveLengthChanged()
        self.__calibrantChanged()
        self.__detectorModelUpdated()
        self.__settingsChanged()

    def __settingsChanged(self):
        settings = self.model().experimentSettingsModel()
        settings.detectorModel().changed.connect(self.__detectorModelUpdated)

        image = settings.image().value()
        detectorModel = settings.detectorModel().detector()
        calibrantModel = settings.calibrantModel().calibrant()
        wavelength = settings.wavelength().value()

        warnings = []

        if image is None:
            warnings.append("An image has to be specified")
        if detectorModel is None:
            warnings.append("A detector has to be specified")
        if calibrantModel is None:
            warnings.append("A calibrant has to be specified")
        if wavelength is None:
            warnings.append("An energy has to be specified")
        if image is not None and detectorModel is not None:
            try:
                detector = settings.detector()
                binning = detector.guess_binning(image)
                if not binning:
                    raise Exception("inconsistency")
            except Exception:
                warnings.append("Inconsistency between sizes of image and detector")
            # guess_binning mutates the detector shape even on failure, so on
            # re-evaluation it can no longer detect the mismatch: check the
            # actual mask stored in the model against the image instead.
            mask = settings.mask().value()
            if mask is not None and mask.shape != image.shape[:2]:
                warnings.append(
                    f"Mask shape {mask.shape} does not match image shape {image.shape[:2]}, "
                    "check the detector selection")

        self._globalWarnings = warnings
        self.updateNextStepStatus()

    def nextStepWarning(self):
        if len(self._globalWarnings) == 0:
            return None
        else:
            warning = ""
            for w in self._globalWarnings:
                warning += f"<li>{w}</li>"
            warning = f"<ul>{warning}</ul>"
            warning = f"<html>{warning}</html>"
            return warning

    def __customDetector(self):
        settings = self.model().experimentSettingsModel()
        detector = settings.detectorModel().detector()
        dialog = DetectorSelectorDialog(self)
        dialog.selectDetector(detector)
        result = (dialog).exec()
        if result and dialog.selectedDetector():
            newDetector = dialog.selectedDetector()
            settings.detectorModel().setDetector(newDetector)
            # Set also the origin of the detector if appropriate
            markerModel = self.model().markerModel()
            markerModel.removeLabel("Detector origin")
            markerModel.removeLabel("Image origin")
            markerModel.removeLabel("Origin")

            if newDetector.orientation in (0,3):
                markerModel.add(MarkerModel.PixelMarker("Origin", 0, 0))
            else:
                do = newDetector.origin
                markerModel.add(MarkerModel.PixelMarker("Image origin", 0, 0))
                markerModel.add(MarkerModel.PixelMarker("Detector origin", do[-1], do[0]))

    def __waveLengthChanged(self):
        settings = self.model().experimentSettingsModel()
        self._calibrantPreview.setWaveLength(settings.wavelength().value())

    def __parallaxChangedUpdateModel(self):
        settings = self.model().experimentSettingsModel()
        settings.parallaxCorrection().setValue(self._detectorParallax.isChecked())

    def __parallaxChangedUpdateUI(self):
        parallaxModel = self.model().experimentSettingsModel().parallaxCorrection()
        self._detectorParallax.setChecked(parallaxModel.value())

    def __calibrantChanged(self):
        calibrantModel = self.model().experimentSettingsModel().calibrantModel()
        calibrant = calibrantModel.calibrant()
        if calibrant is not None:
            # Validate early: a calibrant listed in the dropdown may point to a
            # missing or empty file. Force the lazy load and reject the selection
            # with a dialog instead of letting it crash later (preview / fitting).
            try:
                dspacing = calibrant.dspacing
                if not dspacing:
                    raise ValueError("the calibrant file is missing or contains no d-spacing")
            except Exception as error:
                _logger.exception("Selected calibrant could not be loaded: %s",
                                  calibrant.filename)
                # Ask the user whether to simply revert, or to also drop a
                # user-added entry from the dropdown. "Remove" is offered only
                # for user-added calibrants (a real filename, not a "pyfai:"
                # resource), and we never delete the file on disk: a renamed or
                # moved file cannot be deleted and would itself raise.
                filename = calibrant.filename
                is_user_added = (filename is not None and not filename.startswith("pyfai:"))
                msgbox = qt.QMessageBox(self)
                msgbox.setIcon(qt.QMessageBox.Critical)
                msgbox.setWindowTitle("Calibrant error")
                msgbox.setText(f"The selected calibrant could not be loaded:\n\n{error}\n\n"
                               "Please pick another calibrant.")
                revert_button = msgbox.addButton("Revert", qt.QMessageBox.RejectRole)  # noqa
                remove_button = None
                if is_user_added:
                    remove_button = msgbox.addButton(
                        "Remove from list", qt.QMessageBox.AcceptRole)
                msgbox.exec_()
                if remove_button is not None and msgbox.clickedButton() is remove_button:
                    self.__removeUserCalibrant(calibrant)
                # Either way, revert the invalid selection; setCalibrant(None)
                # re-enters this slot with calibrant=None (a harmless no-op).
                calibrantModel.setCalibrant(None)
                return

        self._calibrantPreview.setCalibrant(calibrant)

    def __removeUserCalibrant(self, calibrant):
        """Drop a user-added calibrant from the dropdown (in-memory only).

        The file on disk is intentionally left untouched: in the typical
        failure case the file was already renamed or moved, so deleting it
        would raise. Only the dropdown entry and the recent list are updated.
        """
        filename = calibrant.filename
        model = self._calibrant.model()
        index = model.indexFromCalibrant(calibrant)
        if index.isValid():
            model.removeRow(index.row())
        recent = self._calibrant.recentCalibrants()
        recent = [item for item in recent if item != filename]
        self._calibrant.setRecentCalibrants(recent)

    def __detectorModelUpdated(self):
        detector = self.model().experimentSettingsModel().detectorModel().detector()

        self._detectorSizeUnit.setVisible(detector is not None)
        if detector is None:
            self._detectorLabel.setStyleSheet("QLabel { color: red }")
            self._detectorSize.setText("")
            self._detectorPixelSize.setText("")
            self._detectorInfo.setToolTip("")
            self._detectorOrientationName.setText("")
            self._detectorOrientationValue.setText("")
            self._detectorSensorLabel.setText("")
            self._detectorSensorName.setText("")
            self._detectorParallax.setChecked(False)
            self._detectorParallax.setVisible(False)
            self._detectorFileDescription.setEnabled(False)
            self._detectorFileDescriptionTitle.setEnabled(False)

        else:
            self._detectorLabel.setStyleSheet("QLabel { }")
            self.__setDetectorSizeTexts(detector)
            self._detectorOrientationName.setText(detector.orientation.name)
            self._detectorOrientationValue.setText(f"({detector.orientation.value})")
            if detector.sensor:
                self._detectorSensorLabel.setText("Sensor:")
                self._detectorSensorName.setText(str(detector.sensor))
                self._detectorParallax.setVisible(True)
            else:
                self._detectorSensorLabel.setText("")
                self._detectorSensorName.setText("")
                self._detectorParallax.setChecked(False)
                self._detectorParallax.setVisible(False)

            if detector.HAVE_TAPER or detector.__class__ == pyFAI.detectors.Detector:
                fileDescription = detector.splinefile
            elif isinstance(detector, pyFAI.detectors.NexusDetector):
                fileDescription = detector.filename
            else:
                fileDescription = None
            if fileDescription is not None:
                fileDescription = fileDescription.strip()
            if fileDescription == "":
                fileDescription = None

            self._detectorFileDescription.setVisible(fileDescription is not None)
            self._detectorFileDescriptionTitle.setVisible(fileDescription is not None)
            self._detectorFileDescription.setText(fileDescription if fileDescription else "")

        self.__updateDetector()

    def __setDetectorSizeTexts(self, detector):
        """Display binned size and pixel size, with full details in an info tooltip.

        :param detector: Detector whose `binning` is already up-to-date with the image
        """
        size, pixelSize = formatDetectorSizes(detector)
        self._detectorSize.setText(size)
        self._detectorPixelSize.setText(pixelSize)
        details = formatDetectorConfiguration(detector)
        self._detectorInfo.setToolTip(f"<b>Detector configuration</b><br><pre>{details}</pre>")

    def __displayError(self, label, message=""):
        self._error.setVisible(True)
        self._binning.setVisible(False)
        self._binningLabel.setVisible(False)
        # self._nextStep.setEnabled(False)
        self._error.setText(label)
        self._error.setToolTip(message)

    def __updateDetectorTemplate(self):
        try:
            detector = self.model().experimentSettingsModel().detector()
        except Exception:
            detector = self.model().experimentSettingsModel().detectorModel().detector()

        if detector is None:
            self._detectorSize.setText("")
            self._detectorPixelSize.setText("")
            self._detectorInfo.setToolTip("")
            self.__plot.removeMarker("xmin")
            self.__plot.removeMarker("xmax")
            self.__plot.removeMarker("ymin")
            self.__plot.removeMarker("ymax")
        else:
            try:
                binning = detector.binning
            except Exception:
                binning = 1, 1
            # clamping
            if binning[0] == 0:
                binning = 1, binning[1]
            if binning[1] == 0:
                binning = binning[0], 1

            shape = detector.max_shape[1] // binning[1], detector.max_shape[0] // binning[0]
            self.__plot.addXMarker(x=0, legend="xmin", color="grey")
            self.__plot.addXMarker(x=shape[0], legend="xmax", color="grey")
            self.__plot.addYMarker(y=0, legend="ymin", color="grey")
            self.__plot.addYMarker(y=shape[1], legend="ymax", color="grey")
            dummy = numpy.array([[[0xF0, 0xF0, 0xF0]]], dtype=numpy.uint8)
            self.__plot.addImage(data=dummy, scale=shape, legend="dummy", z=-10, replace=False)
            self.__plot.resetZoom()

    def __updateDetector(self):
        image = self.model().experimentSettingsModel().image().value()
        if image is None:
            self.__displayError("No image")
            self.__updateDetectorTemplate()
            return
        try:
            detector = self.model().experimentSettingsModel().detector()
            if detector is None:
                self._error.setVisible(False)
                self.__updateDetectorTemplate()
                return
            binning = detector.binning
        except Exception as e:
            _logger.error(e.args[0])
            _logger.debug("Backtrace", exc_info=True)
            self.__displayError("Sizes not valid", "Inconsistency between image and detector")
            self.__updateDetectorTemplate()
            return

        self._detectorSizeUnit.setVisible(detector is not None)
        self.__updateDetectorTemplate()
        if detector.guess_binning(image):
            self.__setDetectorSizeTexts(detector)
            text = [str(s) for s in binning]
            text = " × ".join(text)
            self._binning.setText(text)
            self._binning.setVisible(True)
            self._binningLabel.setVisible(True)
            self._error.setVisible(False)
        else:
            self.__displayError("Sizes not valid", "Inconsistency between image and detector")

    def __imageUpdated(self):
        image = self.model().experimentSettingsModel().image().value()
        self._imageSize.setVisible(image is not None)
        self._imageSizeLabel.setVisible(image is not None)
        self._imageSizeUnit.setVisible(image is not None)
        if image is not None:
            self.__plot.addImage(image, legend="image", z=-1, replace=False, copy=False)
            text = [str(s) for s in image.shape]
            text = " × ".join(text)
            self._imageSize.setText(text)
        else:
            self.__plot.removeImage("image")
            self._imageSize.setText("")

        self.__plot.resetZoom()
        self.__updateDetector()

    def createImageDialog(self, title, forMask=False, previousFile=None):
        dialog = CalibrationContext.instance().createFileDialog(self, previousFile=previousFile)
        dialog.setWindowTitle(title)
        dialog.setModal(True)

        builder = FilterBuilder.FilterBuilder()
        builder.addImageFormat("EDF image files", "edf")
        builder.addImageFormat("TIFF image files", "tif tiff")
        builder.addImageFormat("NumPy binary files", "npy")
        builder.addImageFormat("CBF files", "cbf")
        builder.addImageFormat("MarCCD image files", "mccd")
        if forMask:
            builder.addImageFormat("Fit2D mask files", "msk")
        dialog.setNameFilters(builder.getFilters())
        dialog.setFileMode(qt.QFileDialog.ExistingFile)
        return dialog

    def createCalibrantDialog(self, title):
        dialog = CalibrationContext.instance().createFileDialog(self)
        dialog.setWindowTitle(title)
        dialog.setModal(True)

        builder = FilterBuilder.FilterBuilder()
        builder.addFileFormat("Calibrant files", "D d DS ds")

        dialog.setNameFilters(builder.getFilters())
        dialog.setFileMode(qt.QFileDialog.ExistingFile)
        return dialog

    def loadCalibrant(self):
        dialog = self.createCalibrantDialog("Load calibrant file")
        result = dialog.exec()
        if not result:
            return

        filename = dialog.selectedFiles()[0]
        try:
            calibrant = Calibrant(filename=filename)
        except Exception as e:
            _logger.error(e.args[0])
            _logger.debug("Backtrace", exc_info=True)
            qt.QMessageBox.critical(self, "Load calibrant", str(e.args[0]) if e.args else str(e))
            return
        except KeyboardInterrupt:
            raise

        try:
            settings = self.model().experimentSettingsModel()
            settings.calibrantModel().setCalibrant(calibrant)
        except Exception as e:
            _logger.error(e.args[0])
            _logger.debug("Backtrace", exc_info=True)
            qt.QMessageBox.critical(self, "Set calibrant", str(e.args[0]) if e.args else str(e))
        except KeyboardInterrupt:
            raise
