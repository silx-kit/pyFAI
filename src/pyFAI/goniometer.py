#!/usr/bin/env python
#
#    Project: Fast Azimuthal integration
#             https://github.com/silx-kit/pyFAI
#
#    Copyright (C) 2017-2021 European Synchrotron Radiation Facility, Grenoble, France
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

"""Everything you need to calibrate a detector mounted on a goniometer or any
translation table
"""

__author__ = "Jérôme Kieffer"
__contact__ = "Jerome.Kieffer@ESRF.eu"
__license__ = "MIT"
__copyright__ = "European Synchrotron Radiation Facility, Grenoble, France"
__date__ = "18/12/2026"
__status__ = "development"
__docformat__ = 'restructuredtext'

import json
import logging
import os
from pathlib import Path
from collections import OrderedDict, namedtuple

import numpy
from scipy.optimize import least_squares, minimize
from silx.image import marchingsquares

from .control_points import ControlPoints
from .detectors import Detector, detector_factory
from .ext.mathutil import build_qmask
from .geometry import Geometry
from .geometryRefinement import GeometryRefinement
from .integrator.azimuthal import AzimuthalIntegrator
from .io._json import json_dumps
from .massif import Massif
from .multi_geometry import MultiGeometry
from .units import CHI_RAD, TTH_RAD, CONST_hc, CONST_q
from .utils import StringTypes
from .utils.decorators import deprecated
from .utils.decorators import deprecated_warning
from .utils.mathutil import ThreadLocalNumExpr

logger = logging.getLogger(__name__)

try:
    import numexpr
except ImportError:
    logger.debug("Backtrace", exc_info=True)
    numexpr = None

# Solvers of scipy.optimize.least_squares usable for refining a goniometer
LEAST_SQUARES_METHODS = ("lm", "trf")

# Parameter set used in PyFAI:
PoniParam = namedtuple("PoniParam", ["dist", "poni1", "poni2", "rot1", "rot2", "rot3"])


class BaseTransformation:
    """This class, once instantiated, behaves like a function (via the __call__
    method). It is responsible for taking any input geometry and translate it
    into a set of parameters compatible with pyFAI, i.e. a tuple with:
    (dist, poni1, poni2, rot1, rot2, rot3)

    This class relies on a user provided function which does the work.
    """

    def __init__(self, funct, param_names, pos_names=None):
        """Constructor of the class

        :param funct: function which takes as parameter the param_names and the pos_name
        :param param_names: list of names of the parameters used in the model
        :param pos_names: list of motor names for gonio with >1 degree of freedom
        """
        self.callable = funct
        self.variables = {}
        self.param_names = tuple(param_names)
        if pos_names is not None:
            self.pos_names = tuple(pos_names)
        else:
            self.pos_names = ("pos",)
        for key in self.param_names + self.pos_names:
            if key in self.variables:
                raise RuntimeError("The keyword `%s` is already defined, please chose another variable name", key)
            self.variables[key] = numpy.nan
        self.codes = {}

    def __call__(self, param, pos):
        """This makes the class instance behave like a function,
        actually a function that translates the n-parameter of the detector
        positioning on the goniometer and the m-parameters.
        :param param: parameter of the fit
        :param pos: position of the goniometer (representation from the
            goniometer)
        :return: 6-tuple with (dist, poni1, poni2, rot1, rot2, rot3) as needed
            for pyFAI.
        """
        variables = self.variables.copy()
        for name, value in zip(self.param_names, param):
            variables[name] = value
        if len(self.pos_names) == 1:
            variables[self.pos_names[0]] = pos
        else:
            for name, value in zip(self.pos_names, pos):
                variables[name] = value

        res = self.callable(**variables)
        return PoniParam(*res)

    def __repr__(self):
        return f"BaseTransformation with param: {self.param_names} and pos: {self.pos_names}"

    def to_dict(self):
        """Export the instance representation for serialization as a dictionary
        """
        raise RuntimeError("BaseTransformation is not serializable")


class _DefinitionsMixin:
    """Handle the `definitions` of a transformation: named values shared by the
    formulas, either numbers or expressions of the parameters, the positions
    and the definitions previously declared (#3028).
    """

    def _init_definitions(self, definitions, constants):
        """Fill `self.definitions` and `self.variables` (the numerical definitions)
        and compile the definitions which are expressions.

        Must be called once `self.variables` holds the built-in values (`pi`...)
        and `self.param_names` and `self.pos_names` are set.

        :param definitions: dict name -> number or expression (str)
        :param constants: deprecated alias of `definitions`
        """
        if constants is not None:
            if definitions is not None:
                raise RuntimeError("`constants` is a deprecated alias of `definitions`: do not provide both")
            deprecated_warning("Argument", "constants", replacement="definitions",
                               since_version="2026.12", only_once=True,
                               skip_backtrace_count=2)
            definitions = constants
        self.definitions = OrderedDict(definitions) if definitions else OrderedDict()
        self.definition_codes = OrderedDict()
        known = set(self.variables) | set(self.param_names) | set(self.pos_names)
        for key in self.param_names + self.pos_names:
            if key in self.definitions:
                raise RuntimeError(f"The keyword `{key}` is already defined, please chose another variable name")
        for name, value in self.definitions.items():
            if isinstance(value, str):
                code = ThreadLocalNumExpr(value)
                unknown = [i for i in code.input_names if i not in known]
                if unknown:
                    raise RuntimeError(f"Definition `{name}` uses undefined variable(s) {unknown}: "
                                       "definitions can only use parameters, positions and previous definitions")
                self.definition_codes[name] = code
            else:
                self.variables[name] = value
            known.add(name)

    def __repr__(self):
        def block(items):
            width = max(len(name) for name, _ in items)
            return [f"    {name:<{width}} = {value}" for name, value in items]

        res = [f"{self.__class__.__name__} with:",
               f"* Positions: {self.pos_names}",
               f"* Parameters: {self.param_names}"]
        if self.definitions:
            res.append("* Definitions:")
            res += block(list(self.definitions.items()))
        res.append("* Finally:")
        res += block(list(self.expressions.items()))
        return os.linesep.join(res)

    def _evaluate_definitions(self, variables):
        """Evaluate, in order, the definitions which are expressions

        :param variables: dict with the parameters and positions, updated in place
        """
        for name, code in self.definition_codes.items():
            signa = [variables.get(i, numpy.nan) for i in code.input_names]
            variables[name] = float(code(*signa).item())


class GeometryTransformation(_DefinitionsMixin):
    """This class, once instantiated, behaves like a function (via the __call__
    method). It is responsible for taking any input geometry and translate it
    into a set of parameters compatible with pyFAI, i.e. a tuple with:
    (dist, poni1, poni2, rot1, rot2, rot3)
    This function uses numexpr for formula evaluation.
    """

    def __init__(self, dist_expr, poni1_expr, poni2_expr,
                 rot1_expr, rot2_expr, rot3_expr,
                 param_names, pos_names=None, definitions=None,
                 content=None, constants=None):
        """Constructor of the class

        :param dist_expr: formula (as string) providing with the dist
        :param poni1_expr: formula (as string) providing with the poni1
        :param poni2_expr: formula (as string) providing with the poni2
        :param rot1_expr: formula (as string) providing with the rot1
        :param rot2_expr: formula (as string) providing with the rot2
        :param rot3_expr: formula (as string) providing with the rot3
        :param param_names: list of names of the parameters used in the model
        :param pos_names: list of motor names for gonio with >1 degree of freedom
        :param definitions: a dictionary (evaluated in order) with named values the formulas can use:
                            numbers or expressions of the parameters, positions and previous definitions
        :param content: Should be None or the name of the class (may be used
                        in the future to dispatch to multiple derivative classes)
        :param constants: deprecated, use `definitions`
        """
        if content is not None and content not in (self.__class__.__name__, "GeometryTransformation"):
            raise RuntimeError("Ensures we use the constructor of the right class")
        if numexpr is None:
            raise RuntimeError("Geometry translation requires the *numexpr* package")
        self.expressions = OrderedDict()
        if dist_expr is not None:
            self.expressions["dist"] = dist_expr
        if poni1_expr is not None:
            self.expressions["poni1"] = poni1_expr
        if poni2_expr is not None:
            self.expressions["poni2"] = poni2_expr
        if rot1_expr is not None:
            self.expressions["rot1"] = rot1_expr
        if rot2_expr is not None:
            self.expressions["rot2"] = rot2_expr
        if rot3_expr is not None:
            self.expressions["rot3"] = rot3_expr

        self.variables = {"pi": numpy.pi}
        self.param_names = tuple(param_names)
        if pos_names is not None:
            self.pos_names = tuple(pos_names)
        else:
            self.pos_names = ("pos",)
        self._init_definitions(definitions, constants)
        for key in self.param_names + self.pos_names:
            if key in self.variables:
                raise RuntimeError(f"The keyword `{key}` is already defined, please chose another variable name")
            self.variables[key] = numpy.nan
        self.codes = OrderedDict(((name, ThreadLocalNumExpr(expr)) for name, expr in self.expressions.items()))

    @property
    def dist_expr(self):
        return self.expressions.get("dist")

    @property
    def poni1_expr(self):
        return self.expressions.get("poni1")

    @property
    def poni2_expr(self):
        return self.expressions.get("poni2")

    @property
    def rot1_expr(self):
        return self.expressions.get("rot1")

    @property
    def rot2_expr(self):
        return self.expressions.get("rot2")

    @property
    def rot3_expr(self):
        return self.expressions.get("rot3")

    def __call__(self, param, pos):
        """This makes the class instance behave like a function,
        actually a function that translates the n-parameter of the detector
        positioning on the goniometer and the m-parameters.
        :param param: parameter of the fit
        :param pos: position of the goniometer (representation from the
            goniometer)
        :return: 6-tuple with (dist, poni1, poni2, rot1, rot2, rot3) as needed
            for pyFAI.
        """
        res = {}
        variables = self.variables.copy()
        for name, value in zip(self.param_names, param):
            variables[name] = value
        if len(self.pos_names) == 1:
            variables[self.pos_names[0]] = pos
        else:
            for name, value in zip(self.pos_names, pos):
                variables[name] = value
        self._evaluate_definitions(variables)
        for name, code in self.codes.items():
            signa = [variables.get(name, numpy.nan) for name in code.input_names]
            res[name] = float(code(*signa).item())
            # could be done in a single liner but harder to understand !
        return PoniParam(**res)

    def to_dict(self):
        """Export the instance representation for serialization as a dictionary
        """
        res = OrderedDict([("content", self.__class__.__name__),
                           ("param_names", self.param_names),
                           ("pos_names", self.pos_names),
                           ("dist_expr", self.dist_expr),
                           ("poni1_expr", self.poni1_expr),
                           ("poni2_expr", self.poni2_expr),
                           ("rot1_expr", self.rot1_expr),
                           ("rot2_expr", self.rot2_expr),
                           ("rot3_expr", self.rot3_expr),
                           ])
        res["definitions"] = OrderedDict(self.definitions)
        return res


class ExtendedTransformation(_DefinitionsMixin):
    """This class behaves like GeometryTransformation and extends transformation
    to the wavelength parameter.

    This function uses numexpr for formula evaluation.
    """

    def __init__(self, dist_expr=None, poni1_expr=None, poni2_expr=None,
                 rot1_expr=None, rot2_expr=None, rot3_expr=None, wavelength_expr=None,
                 param_names=None, pos_names=None, definitions=None,
                 content=None, constants=None):
        """Constructor of the class

        :param dist_expr: formula (as string) providing with the dist
        :param poni1_expr: formula (as string) providing with the poni1
        :param poni2_expr: formula (as string) providing with the poni2
        :param rot1_expr: formula (as string) providing with the rot1
        :param rot2_expr: formula (as string) providing with the rot2
        :param rot3_expr: formula (as string) providing with the rot3
        :param wavelength_expr: formula (as a string) to calculate wavelength used in angstrom
        :param param_names: list of names of the parameters used in the model
        :param pos_names: list of motor names for gonio with >1 degree of freedom
        :param definitions: a dictionary (evaluated in order) with named values the formulas can use:
            numbers or expressions of the parameters, positions and previous definitions
        :param content: Should be None or the name of the class (may be used
            in the future to dispatch to multiple derivative classes)
        :param constants: deprecated, use `definitions`
        """
        if content is not None and content not in (self.__class__.__name__, "ExtendedTransformation"):
            raise RuntimeError("Ensures we use the constructor of the right class")
        if numexpr is None:
            raise RuntimeError("This Transformation requires the *numexpr* package")
        self.expressions = OrderedDict()

        if dist_expr is not None:
            self.expressions["dist"] = dist_expr
        if poni1_expr is not None:
            self.expressions["poni1"] = poni1_expr
        if poni2_expr is not None:
            self.expressions["poni2"] = poni2_expr
        if rot1_expr is not None:
            self.expressions["rot1"] = rot1_expr
        if rot2_expr is not None:
            self.expressions["rot2"] = rot2_expr
        if rot3_expr is not None:
            self.expressions["rot3"] = rot3_expr
        if wavelength_expr is not None:
            self.expressions["wavelength"] = wavelength_expr
        self.ParamNT = namedtuple("ParamNT", list(self.expressions.keys()))
        self.variables = {"pi": numpy.pi,
                          "hc": CONST_hc,
                          "q": CONST_q}
        self.param_names = tuple(param_names) if param_names is not None else ()
        if pos_names is not None:
            self.pos_names = tuple(pos_names)
        else:
            self.pos_names = ("pos",)
        self._init_definitions(definitions, constants)
        for key in self.param_names + self.pos_names:
            if key in self.variables:
                raise RuntimeError("The keyword `%s` is already defined, please chose another variable name", key)
            self.variables[key] = numpy.nan

        self.codes = OrderedDict(((name, ThreadLocalNumExpr(expr)) for name, expr in self.expressions.items()))

    def __call__(self, param, pos):
        """This makes the class instance behave like a function,
        actually a function that translates the n-parameter of the detector
        positioning on the goniometer and the m-parameters.

        :param param: parameter of the fit
        :param pos: position of the goniometer (representation from the
            goniometer)
        :return: 6-tuple with (dist, poni1, poni2, rot1, rot2, rot3) as needed
            for pyFAI.
        """
        res = {}
        variables = self.variables.copy()
        for name, value in zip(self.param_names, param):
            variables[name] = value
        if len(self.pos_names) == 1:
            variables[self.pos_names[0]] = pos
        else:
            for name, value in zip(self.pos_names, pos):
                variables[name] = value
        self._evaluate_definitions(variables)
        for name, code in self.codes.items():
            signa = [variables.get(name, numpy.nan) for name in code.input_names]
            res[name] = float(code(*signa).item())
            # could ne done in a single liner but harder to understand !
        return self.ParamNT(**res)

    def to_dict(self):
        """Export the instance representation for serialization as a dictionary
        """
        res = OrderedDict([("content", self.__class__.__name__),
                           ("param_names", self.param_names),
                           ("pos_names", self.pos_names),
                           ])
        for name, expr in self.expressions.items():
            res[name + "_expr"] = expr
        res["definitions"] = OrderedDict(self.definitions)
        return res


GeometryTranslation = GeometryTransformation


def _transformation_from_dict(tansfun: dict):
    """Build the transformation function from its serialized description.

    Files written before #3028 hold the `definitions` under the key `constants`:
    they are read silently.

    :param tansfun: the `trans_function` entry of the JSON file (modified in place)
    :return: GeometryTransformation or ExtendedTransformation instance
    """
    if "constants" in tansfun and "definitions" not in tansfun:
        tansfun["definitions"] = tansfun.pop("constants")
    content = tansfun.pop("content", None)
    # May be adapted for other classes of GeometryTransformation functions
    if content is None or content in ("GeometryTranslation", "GeometryTransformation"):
        return GeometryTransformation(**tansfun)
    if content == "ExtendedTransformation":
        return ExtendedTransformation(**tansfun)
    raise RuntimeError(f"content={content}, not in in (GeometryTranslation, GeometryTransformation, ExtendedTransformation)")


class Goniometer:
    """This class represents the goniometer model. Unlike this name suggests,
    it may include translation in addition to rotations
    """

    _file_version_1_1 = "Goniometer calibration v1.1"

    _file_version_2 = "Goniometer calibration v2"

    # Latest version of the file format: only written when the goniometer needs it
    # (definitions which are expressions, #3028), v2 is written otherwise to stay
    # readable by older versions of pyFAI.
    file_version = "Goniometer calibration v3"
    _readable_versions = (file_version, _file_version_2, _file_version_1_1)

    def __init__(self, param, trans_function, detector="Detector",
                 wavelength=None, param_names=None, pos_names=None):
        """Constructor of the Goniometer class.

        :param param: vector of parameter to refine for defining the detector
                        position on the goniometer
        :param trans_function: function taking the parameters of the
                        goniometer and the goniometer position and return the
                        6 parameters [dist, poni1, poni2, rot1, rot2, rot3]
        :param detector: detector mounted on the moving arm
        :param wavelength: the wavelength used for the experiment
        :param param_names: list of names to "label" the param vector.
        :param pos_names: list of names to "label" the position vector of
            the gonio.
        """

        self.param = param
        self.trans_function = trans_function
        self.detector = detector_factory(detector)
        self._wavelength = wavelength
        if param_names is None and "param_names" in dir(trans_function):
            param_names = trans_function.param_names
        if param_names is not None:
            if isinstance(param, dict):
                self.param = [param.get(i, 0) for i in param_names]
            self.nt_param = namedtuple("GonioParam", param_names)
        else:
            self.nt_param = lambda *x: tuple(x)
        if pos_names is None and "pos_names" in dir(trans_function):
            pos_names = trans_function.pos_names
        self.nt_pos = namedtuple("GonioPos", pos_names) if pos_names else lambda *x: tuple(x)

    def __repr__(self):
        return f"Goniometer with param {self.nt_param(*self.param)}    {os.linesep} with {self.detector}"



    @property
    def wavelength(self) -> float:
        """Get the current wavelength, checking if it depends on motors."""
        wl_fct = self.trans_function.codes.get("wavelength")
        if wl_fct is not None:
            # Check that wavelength does not depend on motor positions
            params = wl_fct.input_names
            for motor in self.trans_function.pos_names:
                if motor in params:
                    logger.warning(
                        "Wavelength depends on motors, returning the default value"
                    )
                    return self._wavelength
            dummy_position = [0] * len(self.nt_pos._fields)
            return self.trans_function(self.param, dummy_position).wavelength
        return self._wavelength

    @wavelength.setter
    def wavelength(self, value: float) -> None:
        """Set the wavelength if it is not a fitted parameter."""
        if "wavelength" in self.trans_function.codes:
            logger.warning(
                "Wavelength is a fitted parameter, cannot be set. Please set fitted parameter"
            )
        else:
            self._wavelength = value

    # deprecated compatibility layer
    get_wavelength = deprecated(wavelength.fget, reason="use property", since_version="2025.09")
    set_wavelength = deprecated(wavelength.fset, reason="use property", since_version="2025.09")




    def get_ai(self, position):
        """Creates an azimuthal integrator from the motor position

        :param position: the goniometer position, a float for a 1 axis goniometer
        :return: A freshly build AzimuthalIntegrator
        """
        res = self.trans_function(self.param, position)
        params = {"detector": self.detector,
                  "wavelength": self._wavelength}
        for name, value in zip(res._fields, res):
            params[name] = value
        return AzimuthalIntegrator(**params)

    def get_mg(self, positions,
               unit="2th_deg",
               radial_range=(0, 180), azimuth_range=(-180, 180),
               empty=0.0, chi_disc=180):
        """Creates a MultiGeometry integrator from a list of goniometer
        positions.

        :param positions: A list of goniometer positions
        :param radial_range: common range for integration
        :param azimuthal_range: common range for integration
        :param empty: value for empty pixels
        :param chi_disc: if 0, set the chi_discontinuity at 0, else pi

        :return: A freshly build multi-geometry
        """
        ais = [self.get_ai(pos) for pos in positions]
        mg = MultiGeometry(ais, unit=unit,
                           radial_range=radial_range, azimuth_range=azimuth_range,
                           empty=empty, chi_disc=chi_disc)
        return mg

    def to_dict(self):
        """Export the goniometer configuration to a dictionary

        :return: Ordered dictionary
        """
        trans_dict = None
        if "to_dict" in dir(self.trans_function):
            trans_dict = self.trans_function.to_dict()
        definitions = (trans_dict or {}).get("definitions", {})
        if any(isinstance(value, str) for value in definitions.values()):
            version = self.file_version  # v3: expressions in definitions
        else:
            version = self._file_version_2
            if trans_dict is not None and "definitions" in trans_dict:
                # v2 only knows numerical `constants`
                trans_dict["constants"] = trans_dict.pop("definitions")
        dico = OrderedDict([("content", version)])

        dico["detector"] = self.detector.name
        dico["detector_config"] = self.detector.get_config()

        if self.wavelength:
            dico["wavelength"] = self.wavelength
        dico["param"] = tuple(self.param)
        if "_fields" in dir(self.nt_param):
            dico["param_names"] = self.nt_param._fields
        if "_fields" in dir(self.nt_pos):
            dico["pos_names"] = self.nt_pos._fields
        if trans_dict is not None:
            dico["trans_function"] = trans_dict
        else:
            logger.warning("trans_function is not serializable")
        return dico

    def save(self, filename):
        """Save the goniometer configuration to file

        :param filename: name of the file to save configuration to
        """
        dico = self.to_dict()
        try:
            with open(filename, "w", encoding="utf-8") as f:
                f.write(json_dumps(dico, indent=2))
        except OSError:
            logger.error("IOError while writing to file %s", filename)

    write = save

    @classmethod
    def _get_detector_from_dict(cls, dico):
        file_version = dico["content"]
        if file_version == cls._file_version_1_1:
            # v1.1
            # Try to extract useful keys
            detector = Detector.factory(dico["detector"])
            # This is not accurate, some keys could be missing
            keys = detector.get_config().keys()
            config = {}
            for k in keys:
                if k in dico:
                    config[k] = dico[k]
                    del dico[k]
            detector = Detector.factory(dico["detector"], config)
        else:
            # v2
            detector = Detector.factory(dico["detector"], dico.get("detector_config", None))
        return detector


    @classmethod
    def sload_from_dict(cls, dico: dict) -> "Goniometer":

        if "trans_function" not in dico:
            raise RuntimeError("No translation function defined in JSON file")
        file_version = dico["content"]
        if file_version not in cls._readable_versions:
            raise RuntimeError("JSON file contains a goniometer calibration")
        detector = cls._get_detector_from_dict(dico)
        funct = _transformation_from_dict(dico.get("trans_function", {}))

        gonio = cls(param=dico.get("param", []),
                    trans_function=funct,
                    detector=detector,
                    wavelength=dico.get("wavelength"))
        return gonio


    @classmethod
    def sload(cls, anything: str|dict|Path) -> "Goniometer":
        """Alternative constructor, instantiating a Goniometer object, if possible.

        :param anything: can be a dict with the config, a string or the name of the JSON file
        :return: Goniometer object
        """
        dico = None
        if isinstance(anything, dict):
            dico = anything
        elif isinstance(anything, (str, Path)):
            try:
                if os.path.exists(anything):
                    with open(anything) as f:
                        dico = json.load(f)
                else:
                    dico = json.loads(anything)
            except Exception as err:
                logger.info(f"Unable to parse `{anything}` as JSON file: {type(err)},")
        if dico is None:
            msg = f"Unable to initialize goniometer from {anything}"
            logger.error(msg)
            raise ValueError(msg)

        return cls.sload_from_dict(dico)


class SingleGeometry:
    """This class represents a single geometry of a detector position on a
    goniometer arm
    """

    def __init__(self, label, image=None, metadata=None, pos_function=None,
                 control_points=None, calibrant=None, detector=None, geometry=None):
        """Constructor of the SingleGeometry class, used for calibrating a
        multi-geometry setup with a moving detector.

        :param label: name of the geometry, a string or anything immutable
        :param image: image with Debye-Scherrer rings as 2d numpy array
        :param metadata: anything which contains the goniometer position
        :param pos_function: a function which takes the metadata as input
                                 and returns the goniometer arm position
        :param control_points: a pyFAI.control_points.ControlPoints instance
            (optional parameter)
        :param calibrant: a pyFAI.calibrant.Calibrant instance.
                        Contains the wavelength to be used (optional parameter)
        :param detector: a pyFAI.detectors.Detector instance or something like
                        that Contains the mask to be used (optional parameter)
        :param geometry: an azimuthal integrator or a ponifile
                        (or a dict with the geometry) (optional parameter)
        """
        dict_geo = {}
        self.label = label
        self.image = image
        self.metadata = metadata  # may be anything
        self.calibrant = calibrant
        if control_points is None or isinstance(control_points, ControlPoints):
            self.control_points = control_points
        else:
            # Probably a NPT file
            self.control_points = ControlPoints(control_points, calibrant=calibrant)

        if detector is not None:
            self.detector = detector_factory(detector)
        else:
            self.detector = None
        if isinstance(geometry, Geometry):
            dict_geo = geometry.get_config()
        elif isinstance(geometry, StringTypes) and os.path.exists(geometry):
            dict_geo = Geometry.sload(geometry).get_config()
        elif isinstance(geometry, dict):
            dict_geo = geometry

        if self.detector is not None:
            dict_geo["detector"] = self.detector
            dict_geo.pop("detector_config", None)
        elif "detector" in dict_geo:
            self.detector = detector_factory(dict_geo["detector"], dict_geo.pop("detector_config", None))
            dict_geo["detector"] = self.detector

        if self.control_points is not None:
            dict_geo["data"] = self.control_points.getList()
        if self.calibrant is not None:
            dict_geo["calibrant"] = self.calibrant
            if self.calibrant.wavelength:
                dict_geo["wavelength"] = self.calibrant.wavelength
        for key in ("max_shape", "poni_version"):
            # not used in constructor
            dict_geo.pop(key, None)

        self.geometry_refinement = GeometryRefinement(**dict_geo)
        if self.detector is None:
            self.detector = self.geometry_refinement.detector
        self.pos_function = pos_function
        self.massif = None

    def get_position(self):
        """This method  is in charge of calculating the motor position from metadata/label/..."""
        return self.pos_function(self.metadata)

    def extract_cp(self, max_rings=None, pts_per_deg=1.0, Imin=0, method="massif"):
        """Performs an automatic keypoint extraction and update the geometry refinement part

        :param max_ring: extract at most N rings from the image
        :param pts_per_deg: number of control points per azimuthal degree (increase for better precision)
        :param Imin: minimum intensity of the peaks (only for method="massif")
        :param method: "massif" (default, local maxima close to the predicted rings) or "profile"
            (centroid of the rings in the radial profile, unbiased for broad rings: see `pyFAI.ring_profile`, #3021)
        """
        if method not in ("massif", "profile"):
            raise ValueError(f"Unknown method '{method}' for the extraction of control points: 'massif' or 'profile'")
        if self.image is None:
            raise RuntimeError("To perform control point extraction, a data image must be provided: pyFAI.goniometer.SingleGeometry(image=...)")

        if not self.wavelength:
            raise RuntimeError("To perform control point extraction, a wavelength must be provided either through the calibrant or through the geometry.")

        if method == "profile":
            from .ring_profile import extract_ring_profiles  # noqa: PLC0415
            cp = extract_ring_profiles(self.image, self.geometry_refinement, self.calibrant,
                                       max_rings=max_rings, pts_per_deg=pts_per_deg)
            self.control_points = cp
            self.geometry_refinement.data = numpy.asarray(cp.getList(), dtype=numpy.float64)
            return cp

        if self.massif is None:
            if self.detector:
                mask = self.detector.dynamic_mask(self.image)
            else:
                mask = None
            self.massif = Massif(self.image, mask)

        tth = numpy.array([i for i in self.calibrant.get_2th() if i is not None])
        tth = numpy.unique(tth)
        tth_min = numpy.zeros_like(tth)
        tth_max = numpy.zeros_like(tth)
        delta = (tth[1:] - tth[:-1]) / 4.0
        tth_max[:-1] = delta
        tth_max[-1] = delta[-1]
        tth_min[1:] = -delta
        tth_min[0] = -delta[0]
        tth_max += tth
        tth_min += tth
        shape = self.image.shape
        ttha = self.geometry_refinement.center_array(shape, unit=TTH_RAD, scale=False)
        chia = self.geometry_refinement.center_array(shape, unit=CHI_RAD, scale=False)
        rings = 0
        cp = ControlPoints(calibrant=self.calibrant)
        if max_rings is None:
            max_rings = tth.size

        qmask, count = build_qmask(ttha, tth_min, tth_max, self.geometry_refinement.detector.mask)
        mask2 = numpy.empty(qmask.shape, dtype=bool)
        ms = marchingsquares.MarchingSquaresMergeImpl(ttha,
                                                      mask=self.geometry_refinement.detector.mask,
                                                      use_minmax_cache=True)
        for i in range(tth.size):
            if rings >= max_rings:
                break
            if count[i]:
                rings += 1
                mask = qmask == i
                sub_data = self.image[mask]
                mean = sub_data.mean(dtype=numpy.float64)
                std = sub_data.std(dtype=numpy.float64)
                upper_limit = mean + std
                numpy.logical_and(self.image > upper_limit, mask, out=mask2)
                size2 = mask2.sum(dtype=int)
                if size2 < 1000:
                    upper_limit = mean
                    numpy.logical_and(self.image > upper_limit, mask, out=mask2)
                    size2 = mask2.sum()
                # length of the arc:
                points = ms.find_pixels(tth[i])
                seeds = {(i[0], i[1]) for i in points if mask2[i[0], i[1]]}
                # max number of points: 360 points for a full circle
                azimuthal = chia[points[:, 0].clip(0, shape[0]), points[:, 1].clip(0, shape[1])]
                nb_deg_azim = numpy.unique(numpy.rad2deg(azimuthal).round()).size
                keep = int(nb_deg_azim * pts_per_deg)
                if keep == 0:
                    continue
                dist_min = len(seeds) / 2.0 / keep
                # why 3.0, why not ?

                logger.info("Extracting datapoint for ring %s (2theta = %.2f deg); " +
                            "searching for %i pts out of %i with I>%.1f, dmin=%.1f",
                            i, numpy.degrees(tth[i]), keep, size2, upper_limit, dist_min)
                res = self.massif.peaks_from_area(mask2, Imin=Imin, keep=keep, dmin=dist_min, seed=seeds, ring=i)
                cp.append(res, i)
        self.control_points = cp
        self.geometry_refinement.data = numpy.asarray(cp.getList(), dtype=numpy.float64)
        return cp

    def get_ai(self):
        """Create a new azimuthal integrator to be used.

        :return: Azimuthal Integrator instance
        """
        config = self.geometry_refinement.get_config()
        ai = AzimuthalIntegrator()
        ai.set_config(config)
        return ai

    @property
    def wavelength(self) -> float:
        """Get or set the wavelength, ensuring consistency between calibrant and geometry_refinement."""
        if self.calibrant is None:
            return self.geometry_refinement.wavelength
        if self.calibrant.wavelength != self.geometry_refinement.wavelength:
            raise RuntimeError("Wavelength inconsistency between calibrant and geometry_refinement")
        return self.geometry_refinement.wavelength

    @wavelength.setter
    def wavelength(self, value: float) -> None:
        self.calibrant.setWavelength_change2th(value)
        self.geometry_refinement.wavelength = value


    # Deprecated compatibility layer
    get_wavelength = deprecated(wavelength.fget, reason="use property", since_version="2025.09")
    set_wavelength = deprecated(wavelength.fset, reason="use property", since_version="2025.09")


class GoniometerRefinement(Goniometer):
    """This class allow the translation of a goniometer geometry into a pyFAI
    geometry using a set of parameter to refine.
    """

    def __init__(self, param, pos_function, trans_function,
                 detector="Detector", wavelength=None, param_names=None, pos_names=None,
                 bounds=None):
        """Constructor of the GoniometerRefinement class

        :param param: vector of parameter to refine for defining the detector
                            position on the goniometer
        :param pos_function: a function taking metadata and extracting the
                            goniometer position
        :param trans_function: function taking the parameters of the
                            goniometer and the gonopmeter position and return the
                            6/7 parameters [dist, poni1, poni2, rot1, rot2, rot3, wavelength]
        :param detector: detector mounted on the moving arm
        :param wavelength: the wavelength used for the experiment
        :param param_names: list of names to "label" the param vector.
        :param pos_names: list of names to "label" the position vector of the
                            gonio.
        :param bounds: list of 2-tuple with the lower and upper bound of each function
        """
        Goniometer.__init__(self, param, trans_function,
                            detector=detector, wavelength=wavelength,
                            param_names=param_names, pos_names=pos_names)
        self.single_geometries = OrderedDict()  # a dict of labels: SingleGeometry
        if bounds is None:
            self.bounds = [(None, None)] * len(self.param)
        else:
            if isinstance(bounds, dict) and "_fields" in dir(self.nt_param):
                self.bounds = [bounds.get(i, (None, None))
                               for i in self.nt_param._fields]
            else:
                self.bounds = list(bounds)
        self.pos_function = pos_function
        self.fit_wavelength = "wavelength" in self.trans_function.codes
        # Set by the lm/trf refinement, reset to None when another refinement changes `param`
        self.covariance = None  # covariance matrix of the free parameters
        self.param_errors = None  # standard deviation of the parameters (NaN when fixed), same layout as `param`

    def new_geometry(self, label, image=None, metadata=None, control_points=None,
                     calibrant=None, geometry=None):
        """Add a new geometry for calibration

        :param label: usually a string
        :param image: 2D numpy array with the Debye scherrer rings
        :param metadata: some metadata
        :param control_points: an instance of ControlPoints
        :param calibrant: the calibrant used for calibrating
        :param geometry: poni or AzimuthalIntegrator instance.
        """
        if geometry is None:
            geometry = self.get_ai(self.pos_function(metadata))
        sg = SingleGeometry(label=label,
                            image=image,
                            metadata=metadata,
                            control_points=control_points,
                            calibrant=calibrant,
                            detector=self.detector,
                            pos_function=self.pos_function,
                            geometry=geometry)
        self.single_geometries[label] = sg
        return sg

    def __repr__(self):
        name = self.__class__.__name__
        count = len(self.single_geometries)
        geometry_list = ", ".join(self.single_geometries.keys())
        return f"{name} with {count} geometries labeled: {geometry_list}."

    def residuals(self, param, free=None, const=None, weighted=False):
        """Vector of the residuals: the difference (in radians) between the 2theta
        angle of every control point and the one of its ring, for all `SingleGeometry`.

        :param param: parameter vector of the goniometer, or only the free ones when `free` is provided
        :param free: names of the free parameters, same size as `param` (optional)
        :param const: dict with the constant (non-fitted) parameters, mandatory when `free` is provided
        :param weighted: weighting by the uncertainty of the control points. Not available yet.
        :return: 1D numpy array, the concatenation of the residuals of all geometries
        """
        if weighted:
            raise NotImplementedError("Control points have no uncertainty yet: weighted residuals are not available")
        if free is not None:
            param = self.calc_param3(param, free, const)
        out = []
        for single in self.single_geometries.values():
            refinement = single.geometry_refinement
            if (refinement is not None) and (len(refinement.data) >= 1):
                motor_pos = single.get_position()
                single_param = self.trans_function(param, motor_pos)._asdict()
                pyFAI_param = [single_param.get(name, 0.0)
                               for name in ["dist", "poni1", "poni2", "rot1", "rot2", "rot3"]]
                pyFAI_param.append(single_param.get("wavelength", self.wavelength) * 1e10)
                data = refinement.data
                out.append(refinement.residu1_wavelength(pyFAI_param, data[:, 0], data[:, 1], data[:, 2]))
        if out:
            return numpy.concatenate(out)
        return numpy.empty(0, dtype=numpy.float64)

    def residu2(self, param):
        "Actually performs the calculation of the average of the error squared"
        res = self.residuals(param)
        return numpy.dot(res, res) / max(res.size, 1)

    def calc_param3(self, fit_param, free, const):
        """Function that calculate the param vector

        :param fit_param: numpy array of float
        :param free: names of the free parameters, array of same size as fit_param
        :param const: dict with constant (non-fitted) parameters
        :return: the parameter vector as in self.param
        """
        param = [ ]
        for name in self.nt_param._fields:
            if name in free:
                value = fit_param[free.index(name)]
                param.append(value)
            else:
                param.append(const[name])
        return param

    def residu3(self, fit_param, free, const):
        """Evaluate the cost function:

        :param fit_param: numpy array of float
        :param free: names of the free parameters, array of same size as fit_param
        :param const: dict with constant (non-fitted) parameters
        :return: cost function value
        """
        res = self.residuals(fit_param, free, const)
        return numpy.dot(res, res) / max(res.size, 1)

    def chi2(self, param=None):
        """Calculate the average of the square of the error for a given parameter set
        """
        if param is not None:
            return self.residu2(param)
        else:
            return self.residu2(self.param)

    def refine2(self, method="slsqp", **options):
        """Geometry refinement tool

        See https://docs.scipy.org/doc/scipy-0.18.1/reference/generated/scipy.optimize.minimize.html

        Nota: When upper and lower bounds are equal, the jacobian gets NaN since scipy 1.5.

        :param method: name of the minimizer, or "lm"/"trf" for least-squares (see `refine3`)
        :param options: options for the minimizer
        :return: refined set of parameter
        """
        if method.lower() in LEAST_SQUARES_METHODS:
            self.refine3(fix=None, method=method, **options)
            return self.param
        if method.lower() in ["simplex", "nelder-mead"]:
            method = "Nelder-Mead"
            bounds = None
            logger.warning("No bounds for optimization method Nelder-Mead")
            tol = options.pop("ftol", None)
            if tol is not None:
                options["fatol"] = tol
        else:
            bounds = self.bounds
        former_error = self.chi2()
        print(f"Cost function before refinement: {former_error}")
        param = numpy.asarray(self.param, dtype=numpy.float64)
        print(param)
        res = minimize(self.residu2, param, method=method,
                       bounds=bounds, tol=1e-12,
                       options=options)
        print(res)
        newparam = res.x
        new_error = res.fun
        print(f"Cost function after refinement: {new_error}")
        print(self.nt_param(*newparam))

        # print("Constrained Least square %s --> %s" % (former_error, new_error))
        if new_error < former_error:
            # print(param, newparam)

            i = abs(param - newparam).argmax()
            if "_fields" in dir(self.nt_param):
                name = self.nt_param._fields[i]
                print(f"maxdelta on: {name} ({i}) {self.param[i]} --> {newparam[i]}")
            else:
                print(f"maxdelta on: {i} {self.param[i]} --> {newparam[i]}")
            self.param = newparam
            self.covariance = self.param_errors = None  # no longer valid
            # update wavelength after successful optimization: not easy
            # if self.fit_wavelength:
            #     self.wavelength = self.
        elif self.fit_wavelength:
            print("Restore wavelength and former parameters")
            former_wavelength = self.wavelength
            for sg in self.single_geometries.values():
                sg.calibrant.setWavelength_change2th(former_wavelength)
            print(self.nt_param(*self.param))
        return self.param

    def refine3(self, fix=None, method="slsqp", verbose=True, **options):
        """Geometry refinement tool

        :param fixed: list of parameters to be fixed (others are left free for refinement)
        :param method: name of the minimizer: any method of `scipy.optimize.minimize`
            (cost function: mean squared error), or the least-squares solvers of
            `scipy.optimize.least_squares` working on the vector of residuals:
            "lm" (Levenberg-Marquardt, no bounds: "trf" is used instead, with a warning, when
            some bound is finite) and "trf" (Trust Region Reflective, honours the bounds).
            Those two also set `self.covariance` and `self.param_errors`.
        :param verbose: print the progress and the most correlated parameters
        :param options: options for the minimizer
        :return: value of the cost function (mean squared error)
        """
        if method.lower() in ["simplex", "nelder-mead"]:
            method = "Nelder-Mead"
            local_bounds = [(None, None) for i in self.param]
            logger.warning("No bounds for optimization method Nelder-Mead")
            tol = options.pop("ftol", None)
            if tol is not None:
                options["fatol"] = tol

        else:
            if self.bounds:
                local_bounds = self.bounds
            else:
                local_bounds = [(None, None) for i in self.param]

        fix = [] if fix is None else fix
        free = []
        param = []
        bounds = []
        const = {}
        for i, name in enumerate(self.nt_param._fields):
            value = self.param[i]
            if name in fix:
                const[name] = value
            else:
                minmax = local_bounds[i]
                if (minmax[0] == minmax[1]) and (minmax[0] is not None):
                    const[name] = value
                else:
                    free.append(name)
                    param.append(value)
                    bounds.append(minmax)
        param = numpy.array(param)
        if verbose:
            print(f"Free parameters: {free}\nFixed: {const}")
        old_delta_theta2 = self.residu3(param, free, const)

        if method.lower() in LEAST_SQUARES_METHODS:
            return self._refine_least_squares(param, free, const, bounds, old_delta_theta2,
                                              method=method.lower(), verbose=verbose, **options)

        res = minimize(self.residu3, param, method=method,
                       args=(free, const),
                       bounds=bounds, tol=1e-12,
                       options=options)

        new_delta_theta2 = self.residu3(res.x, free, const)

        if verbose:
            print(res)
            print(f"Constrained Least square {old_delta_theta2} --> {new_delta_theta2}")

        if new_delta_theta2 < old_delta_theta2:
            i = abs(param - res.x).argmax()
            if verbose:
                print(f"maxdelta on {free[i]}: {param[i]} --> {res.x[i]} ")

            self.param = self.calc_param3(res.x, free, const)
            self.covariance = self.param_errors = None  # no longer valid
            return new_delta_theta2
        else:
            return old_delta_theta2

    def _refine_least_squares(self, param, free, const, bounds, old_delta_theta2,
                              method="lm", verbose=True, **options):
        """Least-squares refinement of the free parameters, on the vector of residuals.

        The result is kept only if the cost function decreases. Sets `self.covariance`
        (free parameters only) and `self.param_errors`:
        cov = inv(J.T J) * chi2 / (N - n_free)

        :param param: starting values of the free parameters
        :param free: names of the free parameters
        :param const: dict with constant (non-fitted) parameters
        :param bounds: list of (min, max) for each free parameter, None for no bound
        :param old_delta_theta2: value of the cost function at the starting point
        :param method: "lm" or "trf"
        :param verbose: print the progress and the most correlated parameters
        :param options: keyword arguments for `scipy.optimize.least_squares`
        :return: value of the cost function (mean squared error)
        """
        lower = numpy.array([-numpy.inf if b[0] is None else b[0] for b in bounds], dtype=numpy.float64)
        upper = numpy.array([numpy.inf if b[1] is None else b[1] for b in bounds], dtype=numpy.float64)
        finite_bounds = bool(numpy.isfinite(lower).any() or numpy.isfinite(upper).any())
        if method == "lm" and finite_bounds:
            logger.warning("Method 'lm' does not support bounds, using 'trf' instead")
            method = "trf"
        kwargs = {"x_scale": "jac", "xtol": 1e-14, "ftol": 1e-14}
        if "tol" in options:
            kwargs["xtol"] = kwargs["ftol"] = options.pop("tol")
        kwargs.update(options)
        if method == "trf":
            kwargs["bounds"] = (lower, upper)
        res = least_squares(self.residuals, param, method=method, args=(free, const), **kwargs)
        new_delta_theta2 = self.residu3(res.x, free, const)
        if verbose:
            print(f"Least squares ({method}) {old_delta_theta2} --> {new_delta_theta2}")

        if new_delta_theta2 >= old_delta_theta2:
            return old_delta_theta2

        if verbose:
            i = abs(param - res.x).argmax()
            print(f"maxdelta on {free[i]}: {param[i]} --> {res.x[i]} ")
        self.param = self.calc_param3(res.x, free, const)

        # Covariance of the free parameters
        npt, nfree = res.fun.size, res.x.size
        jtj = numpy.dot(res.jac.T, res.jac)
        try:
            inverse = numpy.linalg.inv(jtj)
        except numpy.linalg.LinAlgError:
            inverse = numpy.linalg.pinv(jtj)
        if npt > nfree:
            self.covariance = inverse * numpy.dot(res.fun, res.fun) / (npt - nfree)
        else:
            self.covariance = numpy.full_like(inverse, numpy.nan)
        sigma = numpy.sqrt(numpy.diag(self.covariance))
        errors = [sigma[free.index(name)] if name in free else numpy.nan
                  for name in self.nt_param._fields]
        self.param_errors = self.nt_param(*errors)
        if verbose:
            self._print_correlations(free, sigma)
        return new_delta_theta2

    def _print_correlations(self, free, sigma, count=5):
        """Print the most correlated pairs of free parameters (degenerated parametrisation if close to 1)

        :param free: names of the free parameters
        :param sigma: standard deviation of the free parameters
        :param count: number of pairs to print
        """
        with numpy.errstate(divide="ignore", invalid="ignore"):
            corr = self.covariance / numpy.outer(sigma, sigma)
        pairs = [(abs(corr[i, j]), free[i], free[j]) for i in range(len(free)) for j in range(i)
                 if numpy.isfinite(corr[i, j])]
        for value, name1, name2 in sorted(pairs, reverse=True)[:count]:
            print(f"Correlation {name1} - {name2}: {value:.4f}")

    def set_bounds(self, name, mini=None, maxi=None):
        """Redefines the bounds for the refinement

        :param name: name of the parameter or index in the parameter set
        :param mini: minimum value
        :param maxi: maximum value
        """
        if isinstance(name, StringTypes) and "_fields" in dir(self.nt_param):
            idx = self.nt_param._fields.index(name)
        else:
            idx = int(name)
        self.bounds[idx] = (mini, maxi)

    @classmethod
    def sload(cls, filename, pos_function=None):
        """Class method for instantiating a Goniometer object from a JSON file

        :param filename: name of the JSON file
        :param pos_function: a function taking metadata and extracting the
                    goniometer position
        :return: Goniometer object
        """
        with open(filename) as f:
            dico = json.load(f)
        if dico["content"] not in cls._readable_versions:
            raise RuntimeError("JSON file contains a goniometer calibration")
        if "trans_function" not in dico:
            raise RuntimeError("No translation function defined in JSON file")
        detector = cls._get_detector_from_dict(dico)
        funct = _transformation_from_dict(dico.get("trans_function", {}))

        gonio = cls(param=dico.get("param", []),
                    trans_function=funct,
                    pos_function=pos_function,
                    detector=detector,
                    wavelength=dico.get("wavelength"))
        return gonio

    @property
    def wavelength(self) -> float:
        """Get the wavelength using the Goniometer logic."""
        return super().wavelength

    @wavelength.setter
    def wavelength(self, value: float) -> None:
        """Set the wavelength using Goniometer logic, and propagate to single geometries."""
        super().wavelength = value  # call the Goniometer setter
        for sg in self.single_geometries.values():
            sg.wavelength = value  # Use the property setter of single geometry


    # Deprecated compatibility layer
    get_wavelength = deprecated(wavelength.fget, reason="use property", since_version="2025.09")
    set_wavelength = deprecated(wavelength.fset, reason="use property", since_version="2025.09")
