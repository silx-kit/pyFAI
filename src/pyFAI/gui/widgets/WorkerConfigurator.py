#!/usr/bin/env python
#
#    Project: Azimuthal integration
#             https://github.com/silx-kit/pyFAI
#
#    Copyright (C) 2013-2025 European Synchrotron Radiation Facility, Grenoble, France
#
#    Principal author:       Jérôme Kieffer (Jerome.Kieffer@ESRF.eu)
#
#  Permission is hereby granted, free of charge, to any person obtaining a copy
#  of this software and associated documentation files (the "Software"), to deal
#  in the Software without restriction, including without limitation the rights
#  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#  copies of the Software, and to permit persons to whom the Software is
#  furnished to do so, subject to the following conditions:
#  .
#  The above copyright notice and this permission notice shall be included in
#  all copies or substantial portions of the Software.
#  .
#  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
#  THE SOFTWARE.

"""Module containing a widget to configure pyFAI integration.
"""

__author__ = "Jérôme Kieffer"
__contact__ = "Jerome.Kieffer@ESRF.eu"
__license__ = "MIT"
__copyright__ = "European Synchrotron Radiation Facility, Grenoble, France"
__date__ = "04/12/2026"
__status__ = "production"

from typing import ClassVar
import logging
import os.path

import numpy
from silx.gui import qt

from ... import method_registry
from ...containers import ErrorModel, PolarizationDescription, SolidAngleCorrection
from ...integrator import load_engines
from ...io import integration_config
from ...io.ponifile import PoniFile
from ...units import RADIAL_UNITS, Unit, UnitFiber, to_unit
from ...utils import float_, get_ui_file, str_, stringutil
from ..dialog.DetectorSelectorDialog import DetectorSelectorDialog
from ..dialog.GeometryDialog import GeometryDialog
from ..dialog.IntegrationMethodDialog import IntegrationMethodDialog
from ..dialog.MessageBox import exception
from ..dialog.OpenClDeviceDialog import OpenClDeviceDialog
from ..model.DataModel import DataModel
from ..model.GeometryModel import GeometryModel
from ..model.ImageModel import ImageFilenameModel
from ..utils import FilterBuilder, units, validators

logger = logging.getLogger(__name__)


class _WorkerModel:

    def __init__(self):
        self.maskFileModel = ImageFilenameModel()
        self.darkFileModel = ImageFilenameModel()
        self.flatFileModel = ImageFilenameModel()


class WorkerConfigurator(qt.QWidget):
    """Frame displaying integration configuration which can be used as input
    param of the ~`pyFAI.worker.Worker`.
    """
    INTEGRATOR_METHODS: ClassVar[dict] = {"integrate/average": "integrate1d_ng",
                          "sigma-clip": "sigma_clip_ng",
                          "median-filter": "medfilt1d_ng"}

    def __init__(self, parent=None):
        qt.QWidget.__init__(self, parent)
        filename = get_ui_file("worker-configurator.ui")
        qt.loadUi(filename, self)

        self.__model = _WorkerModel()

        self.__openclDevice = None
        self.__method = None
        self.__wavelengthLabel = None
        self.__geometryModel = GeometryModel()
        self.__detector = None
        self.__only1dIntegration = False

        self.geometry_label.setGeometryModel(self.__geometryModel)

        # automatic by default (not set in the ui file: the loader cannot read Qt::PartiallyChecked)
        self.__setCorrectAbsorption(None)
        # relative solid angle by default (partially checked: not settable in the ui file either)
        self.__setSolidAngle(SolidAngleCorrection.RELATIVE)

        # Connect widget to edit the wavelength
        wavelengthUnit = DataModel()

        self.wavelengthEdit.setModel(self.__geometryModel.wavelength())
        self.wavelengthEdit.setDisplayedUnitModel(wavelengthUnit)
        self.wavelengthEdit.setModelUnit(units.Unit.METER_WL)
        self.wavelengthUnit.setUnitModel(wavelengthUnit)
        self.wavelengthUnit.setUnitEditable(True)
        wavelengthUnit.changed.connect(self.__unitChanged)
        wavelengthUnit.setValue(units.Unit.ENERGY)

        self.load_detector.clicked.connect(self.selectDetector)
        self.opencl_config_button.clicked.connect(self.selectOpenclDevice)
        self.method_config_button.clicked.connect(self.selectMethod)
        self.show_geometry.clicked.connect(self.selectGeometry)

        # Connect file selection windows
        self.file_import.clicked.connect(self.__selectFile)
        self.poni_save.clicked.connect(self.__savePoni)

        # Connect mask/dark/flat
        self.mask_file.setModel(self.__model.maskFileModel)
        self.file_mask_file.setDialogTitle("Open a mask image")
        self.file_mask_file.setModel(self.__model.maskFileModel)
        self.__model.maskFileModel.changed.connect(self.__maskFileChanged)
        self.dark_current.setModel(self.__model.darkFileModel)
        self.file_dark_current.setDialogTitle("Open a dark image")
        self.file_dark_current.setModel(self.__model.darkFileModel)
        self.__model.darkFileModel.changed.connect(self.__darkFileChanged)
        self.flat_field.setModel(self.__model.flatFileModel)
        self.file_flat_field.setDialogTitle("Open a flatfield image")
        self.file_flat_field.setModel(self.__model.flatFileModel)
        self.__model.flatFileModel.changed.connect(self.__flatFileChanged)

        self.do_2D.toggled.connect(self.__dimChanged)

        npt_validator = qt.QIntValidator()
        npt_validator.setBottom(1)
        self.nbpt_rad.setValidator(npt_validator)
        self.nbpt_azim.setValidator(npt_validator)

        radial_units = [v for v in RADIAL_UNITS.values() if (isinstance(v, Unit) and not isinstance(v, UnitFiber))]
        self.radial_unit.setUnits(radial_units)
        self.radial_unit.model().setValue(RADIAL_UNITS["2th_deg"])

        self.radial_unit.setShortNameDisplay(True)
        self.radial_unit.model().changed.connect(self.__radialUnitUpdated)
        self.__radialUnitUpdated()

        # Fiber integration parameters
        fiber_units = [v for v in RADIAL_UNITS.values() if isinstance(v, UnitFiber)]
        self.ip_unit.setUnits(fiber_units)
        self.ip_unit.model().setValue(RADIAL_UNITS["qip_nm^-1"])

        self.oop_unit.setUnits(fiber_units)
        self.oop_unit.model().setValue(RADIAL_UNITS["qoop_nm^-1"])

        self.nbpt_ip.setValidator(npt_validator)
        self.nbpt_oop.setValidator(npt_validator)

        so_validator = qt.QIntValidator()
        so_validator.setBottom(1)
        so_validator.setTop(8)
        self.sample_orientation.setValidator(so_validator)

        doubleOrEmptyValidator = validators.AdvancedDoubleValidator(self)
        doubleOrEmptyValidator.setAllowEmpty(True)
        self.normalization_factor.setValidator(doubleOrEmptyValidator)
        self.normalization_factor.setText("1.0")

        for value in range(1 + max(ErrorModel)):
            text = ErrorModel(value).as_str().capitalize()
            self.error_model.addItem(text, value)
        self.error_model.setCurrentIndex(0)

        for text, value in self.INTEGRATOR_METHODS.items():
            self.integrator_name.addItem(text, value)
        self.integrator_name.setCurrentIndex(0)
        self.sigmaclip_threshold.setValidator(qt.QDoubleValidator(0.0, 100.0, 1))
        self.sigmaclip_threshold.setText("5.0")
        self.sigmaclip_maxiter.setValidator(qt.QIntValidator(0, 100))
        self.sigmaclip_maxiter.setText("5")
        self.medfilt_lower.setValidator(qt.QDoubleValidator(0.0, 100.0, 1))
        self.medfilt_upper.setValidator(qt.QDoubleValidator(0.0, 100.0, 1))
        self.medfilt_upper.setText("50.0")
        self.medfilt_lower.setText("50.0")

        self.__configureDisabledStates()

        self.setDetector(None)
        self.__setMethod(None)

    def __configureDisabledStates(self):
        self.do_mask.clicked.connect(self.__updateDisabledStates)
        self.do_dark.clicked.connect(self.__updateDisabledStates)
        self.do_flat.clicked.connect(self.__updateDisabledStates)
        self.do_dummy.clicked.connect(self.__updateDisabledStates)
        self.do_polarization.clicked.connect(self.__updateDisabledStates)
        self.do_radial_range.clicked.connect(self.__updateDisabledStates)
        self.do_azimuthal_range.clicked.connect(self.__updateDisabledStates)
        self.do_ip_range.clicked.connect(self.__updateDisabledStates)
        self.do_oop_range.clicked.connect(self.__updateDisabledStates)
        self.do_normalization.clicked.connect(self.__updateDisabledStates)
        self.do_1d_integration.clicked.connect(self.__updateDisabledStates)
        self.integrator_name.currentTextChanged.connect(self.__updateDisabledStates)

        self.__updateDisabledStates()

    def __updateDisabledStates(self):
        self.mask_file.setEnabled(self.do_mask.isChecked())
        self.dark_current.setEnabled(self.do_dark.isChecked())
        self.flat_field.setEnabled(self.do_flat.isChecked())
        self.val_dummy.setEnabled(self.do_dummy.isChecked())
        self.delta_dummy.setEnabled(self.do_dummy.isChecked())
        self.polarization_factor.setEnabled(self.do_polarization.isChecked())
        enabled = self.do_radial_range.isChecked()
        self.radial_range_min.setEnabled(enabled)
        self.radial_range_max.setEnabled(enabled)
        enabled = self.do_azimuthal_range.isChecked()
        self.azimuth_range_min.setEnabled(enabled)
        self.azimuth_range_max.setEnabled(enabled)
        enabled = self.do_ip_range.isChecked()
        self.ip_range_min.setEnabled(enabled)
        self.ip_range_max.setEnabled(enabled)
        enabled = self.do_oop_range.isChecked()
        self.oop_range_min.setEnabled(enabled)
        self.oop_range_max.setEnabled(enabled)
        enabled = self.do_1d_integration.isChecked()
        self.vertical_integration.setEnabled(enabled)

        self.normalization_factor.setEnabled(self.do_normalization.isChecked())
        self.monitor_name.setEnabled(self.do_normalization.isChecked())
        self.sigmaclip_threshold.setEnabled(self.integrator_name.currentText() == "sigma-clip")
        self.sigmaclip_maxiter.setEnabled(self.integrator_name.currentText() == "sigma-clip")
        self.medfilt_lower.setEnabled(self.integrator_name.currentText() == "median-filter")
        self.medfilt_upper.setEnabled(self.integrator_name.currentText() == "median-filter")

    def __unitChanged(self):
        unit = self.wavelengthUnit.getUnit()
        self.setUnitLabel("Energy"
                        if unit == units.Unit.ENERGY
                        else "Wavelength")

    def setUnitLabel(self, label:str):
        """Change the label, if needed"""
        if label != self.__wavelengthLabel:
            self.__wavelengthLabel = label
            self.wavelengthLabel.setText(f"{label}:")

    def set1dIntegrationOnly(self, only1d):
        """Enable only 1D integration for this widget."""
        if only1d:
            self.do_2D.setChecked(False)
        self.do_2D.setVisible(not only1d)
        self.__only1dIntegration = only1d

    def __getRadialUnit(self):
        unit = self.radial_unit.model().value()
        if unit is not None:
            return unit
        logger.warning("Undefined unit !!! falling back on 2th_deg")
        return RADIAL_UNITS["2th_deg"]

    def __getRadialNbpt(self):
        value = str(self.nbpt_rad.text()).strip()
        if value == "":
            return None
        return int(value)

    def __getAzimuthalNbpt(self):
        value = str(self.nbpt_azim.text()).strip()
        if value == "":
            return None
        return int(value)

    def __getInPlaneNbpt(self):
        # Only for WorkerFiberConfig
        value = str(self.nbpt_ip.text()).strip()
        if value == "":
            return None
        return int(value)

    def __getOutOfPlaneNbpt(self):
        # Only for WorkerFiberConfig
        value = str(self.nbpt_oop.text()).strip()
        if value == "":
            return None
        return int(value)

    def getPoni(self):
        poni = {"wavelength": self.__geometryModel.wavelength().value(),
                "dist": self.__geometryModel.distance().value(),
                "poni1": self.__geometryModel.poni1().value(),
                "poni2": self.__geometryModel.poni2().value(),
                "rot1": self.__geometryModel.rotation1().value(),
                "rot2": self.__geometryModel.rotation2().value(),
                "rot3": self.__geometryModel.rotation3().value()}
        if self.__detector is not None:
            poni["detector"] = self.__detector.__class__.__name__
            poni["detector_config"] = self.__detector.get_config()

        ponifile = PoniFile(poni)
        return ponifile

    def getPoniDict(self):
        return self.getPoni().as_dict()

    def __getSolidAngle(self) -> SolidAngleCorrection:
        """Value of the tristate checkbox: unchecked is off, partially checked is relative, checked is absolute"""
        state = self.do_solid_angle.checkState()
        if state == qt.Qt.CheckState.Checked:
            return SolidAngleCorrection.ABSOLUTE
        return SolidAngleCorrection.RELATIVE if state == qt.Qt.CheckState.PartiallyChecked else SolidAngleCorrection.OFF

    def __setSolidAngle(self, value):
        """Set the tristate checkbox from a SolidAngleCorrection, or what `SolidAngleCorrection.parse` accepts"""
        state = {SolidAngleCorrection.OFF: qt.Qt.CheckState.Unchecked,
                 SolidAngleCorrection.RELATIVE: qt.Qt.CheckState.PartiallyChecked,
                 SolidAngleCorrection.ABSOLUTE: qt.Qt.CheckState.Checked}.get(SolidAngleCorrection.parse(value), qt.Qt.CheckState.PartiallyChecked)  # historical powers of cos are shown as relative
        self.do_solid_angle.setCheckState(state)

    def __getCorrectAbsorption(self) -> bool | None:
        """Value of the tristate checkbox: None (automatic) when partially checked"""
        state = self.do_absorption.checkState()
        if state == qt.Qt.CheckState.PartiallyChecked:
            return None
        return state == qt.Qt.CheckState.Checked

    def __setCorrectAbsorption(self, value: bool | None):
        """Set the tristate checkbox from None (automatic), True or False"""
        if value is None:
            state = qt.Qt.CheckState.PartiallyChecked
        else:
            state = qt.Qt.CheckState.Checked if value else qt.Qt.CheckState.Unchecked
        self.do_absorption.setCheckState(state)

    def _getIntegrationActiveTab(self) -> int:
        # tab_index = 0 -> Azimuthal integration
        # tab_index = 1 -> Fiber integration
        tab_index = int(self.tabWidget.currentIndex())
        return tab_index

    def getWorkerConfigGeneric(self):
        """Read the configuration of the plugin and returns it as a WorkerConfig / WorkerFiberConfig instance

        :return: WorkerConfig/WorkerFiberConfig instance
        """
        active_tab = self._getIntegrationActiveTab()
        if active_tab == 0:
            return self.getWorkerConfig()
        elif active_tab == 1:
            return self.getWorkerFiberConfig()
        else:
            raise ValueError(f"Tab with index {active_tab} is not associated to any worker config")

    def getWorkerConfig(self):
        """Read the configuration of the plugin and returns it as a WorkerConfig instance

        :return: WorkerConfig instance
        """

        def splitFiles(filenames):
            """In case files was provided with comma.

            The file browser was in this case not working, but the returned
            config will be valid.
            """
            filenames = filenames.strip()
            if filenames == "":
                return None
            return [name.strip() for name in filenames.split("|")]

        wc = integration_config.WorkerConfig(application="pyfai-integrate",
                                             poni=self.getPoni())
        # pre-processing
        if self.do_mask.isChecked():
            wc.mask_image = str_(self.mask_file.text()).strip()
        if self.do_dark.isChecked():
            wc.dark_current_image = splitFiles(self.dark_current.text())
        if self.do_flat.isChecked():
            wc.flat_field_image = splitFiles(self.flat_field.text())
        if self.do_polarization.isChecked():
            wc.polarization_description = PolarizationDescription(float_(self.polarization_factor.value()), 0.0)
        if self.do_dummy.isChecked():
            wc.val_dummy = self._float("val_dummy", None)
            wc.delta_dummy = self._float("delta_dummy", None)

        # integration
        if self.do_2D.isChecked():
            wc.nbpt_azim = self.__getAzimuthalNbpt()
        wc.nbpt_rad = self.__getRadialNbpt()
        wc.unit = to_unit(str(self.radial_unit.model().value()))
        if self.do_radial_range.isChecked():
            wc.radial_range = [self._float("radial_range_min", -numpy.inf),
                               self._float("radial_range_max", numpy.inf)]
        if self.do_azimuthal_range.isChecked():
            wc.azimuth_range = [self._float("azimuth_range_min", -numpy.inf),
                                self._float("azimuth_range_max", numpy.inf)]

        # processing-config
        wc.chi_discontinuity_at_0 = bool(self.chi_discontinuity_at_0.isChecked())
        wc.correct_solid_angle = self.__getSolidAngle()
        wc.correct_absorption = self.__getCorrectAbsorption()
        wc.error_model = ErrorModel(self.error_model.currentIndex())

        method = self.__method
        if method is not None:
            wc.method = (method.split, method.algo, method.impl)
            if method.impl == "opencl":
                wc.opencl_device = self.__openclDevice

        if self.do_normalization.isChecked():
            value = self.normalization_factor.text()
            if value != "":
                try:
                    value = float(value)
                except ValueError:
                    value = None
                if value not in [1.0, None]:
                    wc.normalization_factor = value

            value = self.monitor_name.text()
            if value != "":
                value = str(value)
                wc.monitor_name = value

        if self.integrator_name.currentText() == "sigma-clip":
            wc.nbpt_azim = 1
            wc.integrator_method = "sigma_clip_ng"
            wc.extra_options = {"thres": float(self.sigmaclip_threshold.text()),
                                "max_iter": int(self.sigmaclip_maxiter.text()),
                               }
        elif self.integrator_name.currentText() == "median-filter":
            wc.nbpt_azim = 1
            wc.integrator_method = "medfilt1d_ng"
            wc.extra_options = {"percentile":(float(self.medfilt_lower.text()),
                                              float(self.medfilt_upper.text())),
                               }
        return wc

    def getWorkerFiberConfig(self):
        """Read the configuration of the plugin and returns it as a WorkerFiberConfig instance

        :return: WorkerFiberConfig instance
        """

        def splitFiles(filenames):
            """In case files was provided with comma.

            The file browser was in this case not working, but the returned
            config will be valid.
            """
            filenames = filenames.strip()
            if filenames == "":
                return None
            return [name.strip() for name in filenames.split("|")]

        wc = integration_config.WorkerFiberConfig(application="pyfai-integrate",
                                             poni=self.getPoni())
        # pre-processing
        if self.do_mask.isChecked():
            wc.mask_image = str_(self.mask_file.text()).strip()
        if self.do_dark.isChecked():
            wc.dark_current_image = splitFiles(self.dark_current.text())
        if self.do_flat.isChecked():
            wc.flat_field_image = splitFiles(self.flat_field.text())
        if self.do_polarization.isChecked():
            wc.polarization_description = PolarizationDescription(float_(self.polarization_factor.value()), 0.0)
        if self.do_dummy.isChecked():
            wc.val_dummy = self._float("val_dummy", None)
            wc.delta_dummy = self._float("delta_dummy", None)

        # integration-fiber
        wc.npt_oop = self.__getOutOfPlaneNbpt()
        wc.npt_ip = self.__getInPlaneNbpt()
        wc.unit_oop = to_unit(str(self.oop_unit.model().value()))
        wc.unit_ip = to_unit(str(self.ip_unit.model().value()))
        incident_angle = numpy.deg2rad(float(self.incident_angle_deg.text()))
        tilt_angle = numpy.deg2rad(float(self.tilt_angle_deg.text()))
        sample_orientation = int(self.sample_orientation.text())
        wc.unit_oop.incident_angle = incident_angle
        wc.unit_ip.incident_angle = incident_angle
        wc.unit_oop.tilt_angle = tilt_angle
        wc.unit_ip.tilt_angle = tilt_angle
        wc.unit_oop.sample_orientation = sample_orientation
        wc.unit_ip.sample_orientation = sample_orientation

        if self.do_ip_range.isChecked():
            wc.ip_range = [self._float("ip_range_min", -numpy.inf),
                               self._float("ip_range_max", numpy.inf)]
        if self.do_oop_range.isChecked():
            wc.oop_range = [self._float("oop_range_min", -numpy.inf),
                                self._float("oop_range_max", numpy.inf)]

        wc.vertical_integration = self.vertical_integration.isChecked()
        wc.integration_1d = self.do_1d_integration.isChecked()

        # processing-config
        wc.chi_discontinuity_at_0 = bool(self.chi_discontinuity_at_0.isChecked())
        wc.correct_solid_angle = self.__getSolidAngle()
        wc.correct_absorption = self.__getCorrectAbsorption()
        wc.error_model = ErrorModel(self.error_model.currentIndex())

        method = self.__method
        if method is not None:
            wc.method = (method.split, method.algo, method.impl)
            if method.impl == "opencl":
                wc.opencl_device = self.__openclDevice

        if self.do_normalization.isChecked():
            value = self.normalization_factor.text()
            if value != "":
                try:
                    value = float(value)
                except ValueError:
                    value = None
                if value not in [1.0, None]:
                    wc.normalization_factor = value

            value = self.monitor_name.text()
            if value != "":
                value = str(value)
                wc.monitor_name = value

        if self.integrator_name.currentText() == "sigma_clip_ng":
            wc.nbpt_azim = 1
            wc.integrator_method = "sigma_clip_ng"
            wc.extra_options = {"thres": float(self.sigmaclip_threshold.text()),
                                "max_iter": float(self.sigmaclip_maxiter.text()),
                               }
        return wc

    def getConfig(self):
        """Read the configuration of the plugin and returns it as a dictionary

        :return: dict with all information
        """
        return self.getWorkerConfig().as_dict()

    def setConfig(self, dico):
        """Setup the widget from its description

        :param dico: dictionary|WorkerConfig/WorkerFiberConfig with description of the widget
        :type dico: dict
        """
        integrator_class = dico.get("integrator_class", "AzimuthalIntegrator")
        if integrator_class == "AzimuthalIntegrator":
            self.setWorkerConfig(integration_config.WorkerConfig.from_dict(dico, inplace=False))
            self.tabWidget.setCurrentIndex(0)
        elif integrator_class == "FiberIntegrator":
            self.setWorkerConfig(integration_config.WorkerFiberConfig.from_dict(dico, inplace=False))
            self.tabWidget.setCurrentIndex(1)
        else:
            raise ValueError(f"{integrator_class} is not a valid Integrator class")

    def setWorkerConfig(self, wc):
        """Setup the widget from its description

        :param wc: WorkerConfig/WorkerFiberConfig instance with the description of the widget
        :type dico: WorkerConfig
        """

        def normalizeFiles(filenames):
            """Normalize different versions of the filename list.

            FIXME: The file browser will not work, but the returned config will
            be valid
            """
            if filenames is None:
                return ""
            if isinstance(filenames, list):
                return "|".join(filenames)
            filenames = filenames.strip()
            return filenames

        # Clean up the GUI
        self.setDetector(None)
        self.__geometryModel.wavelength().setValue(None)
        self.__geometryModel.distance().setValue(None)
        self.__geometryModel.poni1().setValue(None)
        self.__geometryModel.poni2().setValue(None)
        self.__geometryModel.rotation1().setValue(None)
        self.__geometryModel.rotation2().setValue(None)
        self.__geometryModel.rotation3().setValue(None)

        poni = wc.poni
        if not isinstance(poni, PoniFile):
            poni = PoniFile(poni)

        if poni.wavelength:
            self.__geometryModel.wavelength().setValue(poni.wavelength)
        if poni.dist:
            self.__geometryModel.distance().setValue(poni.dist)
        if poni.poni1 is not None:
            self.__geometryModel.poni1().setValue(poni.poni1)
        if poni.poni2 is not None:
            self.__geometryModel.poni2().setValue(poni.poni2)
        if poni.rot1 is not None:
            self.__geometryModel.rotation1().setValue(poni.rot1)
        if poni.rot2 is not None:
            self.__geometryModel.rotation2().setValue(poni.rot2)
        if poni.rot3 is not None:
            self.__geometryModel.rotation3().setValue(poni.rot3)

        # detector
        if poni.detector is not None:
            self.setDetector(poni.detector)

        self.val_dummy.setText(str_(wc.val_dummy))
        self.delta_dummy.setText(str_(wc.delta_dummy))
        self.__model.maskFileModel.setFilename(str_(wc.mask_image))
        self.__model.darkFileModel.setFilename(normalizeFiles(wc.dark_current_image))
        self.__model.flatFileModel.setFilename(normalizeFiles(wc.flat_field_image))
        if isinstance(wc.polarization_factor, float):
            self.polarization_factor.setValue(wc.polarization_factor)
        elif isinstance(wc.polarization_factor, (tuple, list)):
            self.polarization_factor.setValue(wc.polarization_factor[0])

        if type(wc) is integration_config.WorkerConfig:
            self.nbpt_rad.setText(str_(wc.nbpt_rad))
            self.nbpt_azim.setText(str_(wc.nbpt_azim))
            self.chi_discontinuity_at_0.setChecked(wc.chi_discontinuity_at_0)
            self.radial_range_min.setText(str_(wc.radial_range_min))
            self.radial_range_max.setText(str_(wc.radial_range_max))
            self.azimuth_range_min.setText(str_(wc.azimuth_range_min))
            self.azimuth_range_max.setText(str_(wc.azimuth_range_max))
            self.do_radial_range.setChecked(wc.do_radial_range)
            self.do_azimuthal_range.setChecked(wc.do_azimuthal_range)
            value = wc.unit
            if value is not None:
                self.radial_unit.model().setValue(value)
        elif type(wc) is integration_config.WorkerFiberConfig:
            self.nbpt_ip.setText(str_(wc.npt_ip))
            self.nbpt_oop.setText(str_(wc.npt_oop))
            self.ip_range_min.setText(str_(wc.ip_range_min))
            self.ip_range_max.setText(str_(wc.ip_range_max))
            self.oop_range_min.setText(str_(wc.oop_range_min))
            self.oop_range_max.setText(str_(wc.oop_range_max))
            self.do_ip_range.setChecked(wc.do_ip_range)
            self.do_oop_range.setChecked(wc.do_oop_range)
            self.vertical_integration.setChecked(wc.vertical_integration)
            self.do_1d_integration.setChecked(wc.integration_1d)
            unit_ip = wc.unit_ip

            # In UnitSelector, searching the unit is made with 'is' not '==', not valid for FiberUnit (which are copies)
            for index in range(self.ip_unit.count()):
                item = self.ip_unit.itemData(index)
                if item == unit_ip:
                    self.ip_unit.setCurrentIndex(index)
                    break

            unit_oop = wc.unit_oop
            for index in range(self.oop_unit.count()):
                item = self.oop_unit.itemData(index)
                if item == unit_oop:
                    self.oop_unit.setCurrentIndex(index)
                    break

            self.incident_angle_deg.setText(f"{numpy.rad2deg(unit_ip.incident_angle):.2f}")
            self.tilt_angle_deg.setText(f"{numpy.rad2deg(unit_ip.tilt_angle):.2f}")
            self.sample_orientation.setText(str(unit_ip.sample_orientation))

        self.__setSolidAngle(wc.correct_solid_angle)
        self.__setCorrectAbsorption(wc.correct_absorption)
        self.do_dummy.setChecked(wc.do_dummy)
        self.do_dark.setChecked(wc.do_dark)
        self.do_flat.setChecked(wc.do_flat)
        self.do_polarization.setChecked(wc.do_polarization)
        self.do_mask.setChecked(wc.do_mask)
        self.__setNormalization(wc.normalization_factor, wc.monitor_name)

        if wc.error_model is not None:
            self.error_model.setCurrentIndex(int(wc.error_model))

        dim = 2 if wc.do_2D else 1
        method = wc.method
        if method is None:
            lngm = load_engines.PREFERED_METHODS_2D[0] if dim == 2 else load_engines.PREFERED_METHODS_1D[0]
            method = lngm.method
        method = method_registry.Method.parse_any(method, dim=dim, target=wc.opencl_device)

        self.__setMethod(method)
        self.__setOpenclDevice(method.target)

        self.do_2D.setChecked(wc.do_2D)
        if self.__only1dIntegration:
            # Force unchecked
            self.do_2D.setChecked(False)

        integrator_name = wc.integrator_method or "integrate"
        self.integrator_name.setCurrentText(integrator_name)
        if integrator_name.startswith("sigma_clip"):
            extra_options = wc.extra_options or {}
            self.sigmaclip_threshold.setText(str(extra_options.get("thres", 5.0)))
            self.sigmaclip_maxiter.setText(str(extra_options.get("max_iter", 5)))

        self.__updateDisabledStates()

    def getOpenFileName(self, title):
        """Display a dialog to select a filename and return it.

        Returns None if nothing selected.

        This code is compatible PyQt4/PyQt5 which is not the case for static
        functions provided by `qt.QFileDialog`.
        """
        dialog = qt.QFileDialog(self)
        dialog.setWindowTitle(title)
        dialog.setModal(True)
        dialog.setFileMode(qt.QFileDialog.ExistingFile)

        result = (dialog).exec()
        if not result:
            return None

        filename = dialog.selectedFiles()[0]
        return filename

    def selectDetector(self):
        dialog = DetectorSelectorDialog(self)
        dialog.selectDetector(self.__detector)
        result = (dialog).exec()
        if result:
            newDetector = dialog.selectedDetector()
            self.setDetector(newDetector)

    def __radialUnitUpdated(self):
        unit = self.__getRadialUnit()
        # FIXME extract the unit
        if unit.unit_symbol == "?":
            name = stringutil.latex_to_unicode(unit.short_name)
            toolTip = f"The unit for the quantity {name} is not expressible."
        else:
            toolTip = ""
        symbol = stringutil.latex_to_unicode(unit.unit_symbol)
        self._radialRangeUnit.setText(symbol)
        self._radialRangeUnit.setToolTip(toolTip)

    def selectGeometry(self):
        dialog = GeometryDialog(self)
        dialog.setGeometryModel(self.__geometryModel)
        dialog.setDetector(self.__detector)
        result = (dialog).exec()
        if result:
            geometry = dialog.geometryModel()
            if geometry.isValid(checkWaveLength=False):
                self.__geometryModel.setFrom(geometry)
            else:
                qt.QMessageBox.critical(self, "Geometry ignored", "Provided geometry is not consistent")

    def selectOpenclDevice(self):
        dialog = OpenClDeviceDialog(self)
        dialog.selectDevice(self.__openclDevice)
        result = (dialog).exec()
        if result:
            device = dialog.device()
            self.__setOpenclDevice(device)

    def selectMethod(self):
        dialog = IntegrationMethodDialog(self)
        dialog.selectMethod(self.__method)
        result = (dialog).exec()
        if result:
            method = dialog.selectedMethod()
            dim = 2 if self.do_2D.isChecked() else 1
            method = method.fixed(dim=dim)
            self.__setMethod(method)

    def __setNormalization(self, normalizationFactor, monitorName):
        factor = str(normalizationFactor) if normalizationFactor is not None else "1.0"
        self.normalization_factor.setText(factor)
        name = str(monitorName) if monitorName is not None else ""
        self.monitor_name.setText(name)
        enabled = normalizationFactor is not None or monitorName is not None
        self.do_normalization.setChecked(enabled)

    def setDetector(self, detector):
        self.__detector = detector
        self.detector_label.setDetector(detector)

    def __selectFile(self):
        dialog = qt.QFileDialog(self)
        dialog.setWindowTitle("Open a poni file")
        dialog.setModal(True)
        dialog.setAcceptMode(qt.QFileDialog.AcceptOpen)

        builder = FilterBuilder.FilterBuilder()
        builder.addFileFormat("PONI files", "poni")
        builder.addFileFormat("JSON files", "json")
        dialog.setNameFilters(builder.getFilters())

        result = (dialog).exec()
        if not result:
            return

        filename = dialog.selectedFiles()[0]
        if filename.endswith(".json"):
            self.loadFromJsonFile(filename)
        elif filename.endswith(".poni"):
            self.loadFromPoniFile(filename)
        else:
            logger.error("File %s unsupported", filename)

    def __savePoni(self):
        dialog = qt.QFileDialog(self)
        dialog.setWindowTitle("Save poni file")
        dialog.setModal(True)
        dialog.setAcceptMode(qt.QFileDialog.AcceptSave)

        builder = FilterBuilder.FilterBuilder()
        builder.addFileFormat("PONI files", "poni")
#         builder.addFileFormat("JSON files", "json")
        dialog.setNameFilters(builder.getFilters())

        result = (dialog).exec()
        if not result:
            return

        filename = dialog.selectedFiles()[0]
        poni = PoniFile(data=self.getPoniDict())
        with open(filename, 'w') as fd:
            poni.write(fd)

    def __maskFileChanged(self):
        model = self.__model.maskFileModel
        if model.hasFilename():
            self.do_mask.setChecked(True)
            self.__updateDisabledStates()

    def __darkFileChanged(self):
        model = self.__model.darkFileModel
        if model.hasFilename():
            self.do_dark.setChecked(True)
            self.__updateDisabledStates()

    def __flatFileChanged(self):
        model = self.__model.flatFileModel
        if model.hasFilename():
            self.do_flat.setChecked(True)
            self.__updateDisabledStates()

    def loadFromJsonFile(self, filename):
        """Initialize the widget using a json file."""
        if not os.path.isfile(filename):
            logger.error("No such file: %s", filename)
            return
        worker_config = integration_config.WorkerConfig.from_file(filename)
        self.setWorkerConfig(worker_config)

    def loadFromPoniFile(self, ponifile):
        try:
            poni = PoniFile(ponifile)
        except Exception as error:
            exception(self, f"File {ponifile} does not look like a poni-file", error, logger=logger)
            return

        model = self.__geometryModel
        model.distance().setValue(poni.dist)
        model.poni1().setValue(poni.poni1)
        model.poni2().setValue(poni.poni2)
        model.rotation1().setValue(poni.rot1)
        model.rotation2().setValue(poni.rot2)
        model.rotation3().setValue(poni.rot3)
        model.wavelength().setValue(poni.wavelength)

        self.setDetector(poni.detector)

    def _float(self, kw, default=0):
        fval = default
        txtval = str(self.__dict__[kw].text())
        if txtval:
            try:
                fval = float(txtval)
            except ValueError:
                logger.error("Unable to convert %s to float: %s", kw, txtval)
        return fval

    def __setOpenclDevice(self, device):
        self.__openclDevice = device
        self.opencl_label.setDevice(device)

    def __dimChanged(self):
        if self.__method is None:
            return
        _dim, split, algo, impl, target = self.__method
        dim = 2 if self.do_2D.isChecked() else 1
        method = method_registry.Method(dim=dim, split=split, algo=algo, impl=impl, target=target)
        self.__setMethod(method)

    def __setMethod(self, method):
        self.__method = method
        self.methodLabel.setMethod(method)
        openclEnabled = (method.impl if method is not None else "") == "opencl"
        self.opencl_title.setEnabled(openclEnabled)
        self.opencl_label.setEnabled(openclEnabled)
        self.opencl_config_button.setEnabled(openclEnabled)
