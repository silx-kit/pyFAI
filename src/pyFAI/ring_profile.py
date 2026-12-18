#
#    Project: Azimuthal integration
#             https://github.com/silx-kit/pyFAI
#
#    Copyright (C) 2026-2026 European Synchrotron Radiation Facility, Grenoble, France
#
#    Principal author:       Jerome Kieffer (Jerome.Kieffer@ESRF.eu)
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

"""Extraction of control points from the radial profile of broad diffraction rings (#3021).

Instead of climbing to the local maximum nearest to the predicted ring (`Massif`), which makes
the control points follow the starting geometry when the rings are broad, the rings are measured
in the 2D-integrated image ("cake") calculated with the approximate geometry:

1. The valleys between two consecutive rings of the calibrant are located (the minimum of the
   smoothed profile) in every azimuthal sector. Before the first ring, the "valley" is the point
   half way between 0 and the ring; after the last one, it is the mirror image of this rule.
2. The valleys are interpolated into a continuous background, which is subtracted.
3. The centroid of every ring is the measured 2theta. It is calculated on the peak only (contiguous
   bins above half of the maximum), which has to be complete: a peak truncated by a hole (mask, gap)
   is rejected.
4. The position of the centroid is projected back on the detector with the same approximate geometry.

A sector is rejected when one of its two valleys does not exist (not found, masked,
outside of the detector...): the background, hence the centroid, would not be reliable.

The function `extract_ring_profiles` is independent of Qt and of `SingleGeometry`: it is meant
to be shared by the goniometer, calib2, calib...
"""

from __future__ import annotations

__authors__ = ["Jérôme Kieffer"]
__contact__ = "Jerome.Kieffer@ESRF.eu"
__license__ = "MIT"
__copyright__ = "European Synchrotron Radiation Facility, Grenoble, France"
__date__ = "18/12/2026"
__status__ = "development"

import logging
from collections.abc import Callable, Sequence

import numpy
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree

from . import units
from .control_points import ControlPoints
from .integrator.azimuthal import AzimuthalIntegrator

logger = logging.getLogger(__name__)

#: integration method: full pixel splitting (the bins are correlated, so the noise estimate is only indicative)
_METHOD = ("full", "histogram", "cython")
#: minimum length (in pixels) of the arc of an azimuthal sector, at the radius of the ring
MIN_ARC = 3.0
#: minimum (fractional) number of pixels in a bin to be used: the edges of the detector and of the masks only get slivers
MIN_COUNT = 0.5


def _smooth(intensity: numpy.ndarray, valid: numpy.ndarray, width: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Running mean along the radial axis, ignoring the invalid bins.

    :return: smoothed profile, and the fraction of valid bins used for each point
    """
    weight = valid.astype(numpy.float64)
    num = uniform_filter1d(numpy.where(valid, intensity, 0.0), width, axis=-1, mode="constant")
    den = uniform_filter1d(weight, width, axis=-1, mode="constant")
    with numpy.errstate(divide="ignore", invalid="ignore"):
        smooth = num / den
    return smooth, den


def _ring_boundaries(rings: numpy.ndarray) -> numpy.ndarray:
    """2theta of the *fixed* valleys: half way between 0 and the first ring, and the mirror image
    of this rule after the last ring. Array of length `len(rings) + 1`; the inner valleys, which
    are searched in the data, are set to their mid-point."""
    n = rings.size
    bounds = numpy.empty(n + 1)
    bounds[0] = rings[0] / 2.0
    bounds[1:n] = (rings[:-1] + rings[1:]) / 2.0
    bounds[n] = rings[-1] + (rings[-1] - rings[-2]) / 2.0 if n > 1 else rings[0] * 1.5
    return bounds


def _find_valleys(radial: numpy.ndarray, smooth: numpy.ndarray, support: numpy.ndarray,
                  rings: numpy.ndarray, bounds: numpy.ndarray, kmin: int, kmax: int,
                  margin: float, min_support: float = 0.5) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Locate the valleys `kmin..kmax` (valley `k` is before ring `k`) in all azimuthal sectors.

    :return: position (2theta), value of the smoothed profile and validity of each valley, as
        arrays of shape (kmax-kmin+1, nb sectors)
    """
    nb_azim = smooth.shape[0]
    nbk = kmax - kmin + 1
    pos = numpy.zeros((nbk, nb_azim))
    val = numpy.zeros((nbk, nb_azim))
    ok = numpy.zeros((nbk, nb_azim), dtype=bool)
    nrad = radial.size
    step = (radial[-1] - radial[0]) / (nrad - 1)
    for k in range(kmin, kmax + 1):
        row = k - kmin
        if k == 0 or k == rings.size:
            # fixed position: the point must exist in the data
            idx = round((bounds[k] - radial[0]) / step)
            if idx < 0 or idx >= nrad:
                continue
            good = support[:, idx] >= min_support
            pos[row] = radial[idx]
            val[row] = smooth[:, idx]
            ok[row] = good & numpy.isfinite(val[row])
        else:
            gap = rings[k] - rings[k - 1]
            lo = int(numpy.ceil((rings[k - 1] + margin * gap - radial[0]) / step))
            hi = int(numpy.floor((rings[k] - margin * gap - radial[0]) / step))
            if lo < 0 or hi >= nrad or hi - lo < 2:
                continue
            sub = numpy.where(support[:, lo:hi + 1] >= min_support, smooth[:, lo:hi + 1], numpy.inf)
            sub = numpy.where(numpy.isfinite(sub), sub, numpy.inf)
            arg = sub.argmin(axis=1)
            best = sub[numpy.arange(nb_azim), arg]
            # a minimum on the border of the search interval is not a valley
            inner = (arg > 0) & (arg < hi - lo) & numpy.isfinite(best)
            pos[row] = radial[lo + arg]
            val[row] = numpy.where(inner, best, 0.0)
            ok[row] = inner
    return pos, val, ok


def extract_ring_profiles(image: numpy.ndarray,
                          geometry,
                          calibrant,
                          mask: numpy.ndarray | None = None,
                          ring_numbers: Sequence[int] | None = None,
                          max_rings: int | None = None,
                          pts_per_deg: float = 1.0,
                          progress: Callable[[int, numpy.ndarray], None] | None = None,
                          should_abort: Callable[[], bool] | None = None,
                          min_snr: float = 5.0,
                          smoothing: int = 5,
                          valley_margin: float = 0.25) -> ControlPoints:
    """Extract control points from the radial profile of the rings, in azimuthal sectors.

    The geometry is only used to build the cake and to project the result back on the detector:
    it does not need to be precise (the valleys between rings must stay in the search intervals,
    i.e. rings must be predicted within about a third of their spacing).

    :param image: calibration image
    :param geometry: approximate geometry (`pyFAI.geometry.Geometry` or subclass, which defines the detector and the wavelength)
    :param calibrant: calibrant, with its wavelength set
    :param mask: optional mask (True for masked pixels), added to the mask of the detector
    :param ring_numbers: if set, only extract the rings with these (0-based) indices
    :param max_rings: extract at most this number of rings
    :param pts_per_deg: number of azimuthal sectors per degree (and of points per degree and per ring)
    :param progress: optional callback `progress(ring_index, ring_mask)` called before each ring;
        `ring_mask` is a boolean image of the 2theta range of the ring
    :param should_abort: optional callback returning True to stop (the points already extracted are returned)
    :param min_snr: minimum signal-to-noise ratio of a ring (sum of the signal of its peak over the noise) in a sector
    :param smoothing: width (in radial bins) of the running mean used to locate the valleys
    :param valley_margin: fraction of the distance between two rings ignored on both sides when searching a valley
    :return: `ControlPoints`, the number of the ring is its index in the sorted 2theta of the calibrant
    """
    image = numpy.asarray(image)
    ai = AzimuthalIntegrator()
    ai.set_config(geometry.get_config())
    ai.empty = numpy.nan  # bins without (unmasked) pixel are NaN, not a measured zero
    rings = numpy.unique(numpy.array([i for i in calibrant.get_2th() if i is not None], dtype=numpy.float64))
    control_points = ControlPoints(calibrant=calibrant)
    if rings.size == 0:
        return control_points

    shape = image.shape
    ttha = ai.center_array(shape, unit=units.TTH_RAD, scale=False)
    chia = ai.center_array(shape, unit=units.CHI_RAD, scale=False)
    full_mask = ai.detector.mask.astype(bool) if ai.detector.mask is not None else numpy.zeros(shape, dtype=bool)
    if mask is not None:
        full_mask = numpy.logical_or(full_mask, numpy.asarray(mask, dtype=bool))
    if full_mask.all():
        return control_points
    tth_min, tth_max = ttha[~full_mask].min(), ttha[~full_mask].max()

    # Rings to extract: reachable by the detector, selected, at most `max_rings`
    selected = []
    wanted = None if ring_numbers is None else {int(i) for i in ring_numbers}
    for i, tth in enumerate(rings):
        if wanted is not None and i not in wanted:
            continue
        if not (tth_min <= tth <= tth_max):
            continue
        if max_rings is not None and len(selected) >= max_rings:
            break
        selected.append(i)
    if not selected:
        return control_points

    bounds = _ring_boundaries(rings)
    bin_width = min(ai.detector.pixel1, ai.detector.pixel2) / ai.dist
    width = max(3, int(smoothing) | 1)
    for ring in selected:
        if should_abort is not None and should_abort():
            break
        # The cake covers the two valleys of the ring: the previous (or half) and next (or mirrored) rings
        low = (bounds[0] if ring == 0 else rings[ring - 1]) - 2 * bin_width
        high = (bounds[-1] if ring + 1 == rings.size else rings[ring + 1]) + 2 * bin_width
        low = max(low, bin_width)
        # sectors: at most `pts_per_deg`, and wide enough to hold a few pixels at the radius of the ring
        radius_px = ai.dist * numpy.tan(min(rings[ring], 1.5)) / min(ai.detector.pixel1, ai.detector.pixel2)
        nb_azim = int(max(8, min(round(360.0 * pts_per_deg), 2 * numpy.pi * radius_px / MIN_ARC)))
        nb_rad = int(numpy.ceil((high - low) / bin_width))
        cake = ai.integrate2d(image, nb_rad, nb_azim, unit=units.TTH_RAD, radial_range=(low, high),
                              azimuth_range=(-180, 180), mask=mask, method=_METHOD, error_model="poisson")
        radial = numpy.asarray(cake.radial, dtype=numpy.float64)
        chi_rad = numpy.deg2rad(cake.azimuthal)
        intensity = numpy.asarray(cake.intensity, dtype=numpy.float64)
        sigma = numpy.asarray(cake.sigma, dtype=numpy.float64)
        # with pixel splitting the count is fractional: ignore the bins which only get a sliver of a pixel
        valid = (numpy.asarray(cake.count) >= MIN_COUNT) & numpy.isfinite(intensity)
        smooth, support = _smooth(intensity, valid, width)
        pos, val, ok = _find_valleys(radial, smooth, support, rings, bounds, ring, ring + 1, valley_margin)

        both = ok[0] & ok[1]
        if progress is not None:
            if both.any():
                lo_ring, hi_ring = numpy.median(pos[0][both]), numpy.median(pos[1][both])
            else:
                lo_ring, hi_ring = bounds[ring], bounds[ring + 1]
            progress(ring, numpy.logical_and(ttha >= lo_ring, ttha < hi_ring))
        targets_tth, targets_chi = [], []
        for sector in numpy.flatnonzero(both):
            tth = _centroid(radial, intensity[sector], sigma[sector], valid[sector], pos[:, sector],
                            val[:, sector], ok[:, sector], 0, 1, min_snr, width)
            if tth is not None:
                targets_tth.append(tth)
                targets_chi.append(chi_rad[sector])
        points = []
        if targets_tth:
            band = numpy.logical_and(~full_mask, numpy.logical_and(ttha >= low, ttha <= high))
            points = _back_project(ai, ttha, chia, band, numpy.array(targets_tth), numpy.array(targets_chi),
                                   tolerance=bin_width)
        if len(points):
            control_points.append([(float(y), float(x)) for y, x in points], ring)
        logger.info("Ring %s (2theta = %.2f deg): %i points out of %i sectors",
                    ring, numpy.degrees(rings[ring]), len(points), nb_azim)
    return control_points


def _back_project(ai, ttha, chia, band, tth, chi, tolerance, iterations=3):
    """Pixel coordinates (dim0, dim1) of the positions (2theta, chi) of the detector.

    The closest pixel of `band` (in the plane of the detector) is refined by Newton iterations on
    the exact `tth` and `chi` of the geometry, so that the precision does not depend on the pixel size.

    :param ai: geometry (integrator)
    :param ttha, chia: 2theta and chi of the center of the pixels
    :param band: boolean image of the pixels used to find the closest one
    :param tth, chi: 1D arrays of positions to look for
    :param tolerance: maximum error on 2theta of the result, the other points are dropped
    :return: array of shape (n, 2)
    """
    index = numpy.argwhere(band)
    if index.shape[0] == 0:
        return numpy.empty((0, 2))
    t, c = ttha[band], chia[band]
    tree = cKDTree(numpy.column_stack((t * numpy.cos(c), t * numpy.sin(c))))
    _, nearest = tree.query(numpy.column_stack((tth * numpy.cos(chi), tth * numpy.sin(chi))))
    pos = index[nearest].astype(numpy.float64)
    step = 0.1  # pixel, for the finite differences

    def wrap(delta):
        return (delta + numpy.pi) % (2 * numpy.pi) - numpy.pi

    for _ in range(iterations):
        f_t = ai.tth(pos[:, 0], pos[:, 1]) - tth
        f_c = wrap(ai.chi(pos[:, 0], pos[:, 1]) - chi)
        jac = numpy.empty((pos.shape[0], 2, 2))
        for axis in range(2):
            shifted = pos.copy()
            shifted[:, axis] += step
            jac[:, 0, axis] = (ai.tth(shifted[:, 0], shifted[:, 1]) - tth - f_t) / step
            jac[:, 1, axis] = wrap(ai.chi(shifted[:, 0], shifted[:, 1]) - chi - f_c) / step
        det = jac[:, 0, 0] * jac[:, 1, 1] - jac[:, 0, 1] * jac[:, 1, 0]
        det = numpy.where(numpy.abs(det) < 1e-30, numpy.nan, det)
        delta0 = (jac[:, 1, 1] * f_t - jac[:, 0, 1] * f_c) / det
        delta1 = (-jac[:, 1, 0] * f_t + jac[:, 0, 0] * f_c) / det
        pos[:, 0] -= delta0
        pos[:, 1] -= delta1
    error = numpy.abs(ai.tth(pos[:, 0], pos[:, 1]) - tth)
    good = numpy.isfinite(error) & (error < tolerance)
    return pos[good]


def _centroid(radial, intensity, sigma, valid, pos, val, ok, left, right, min_snr, width=5):
    """Centroid of one ring in one sector, or None when it is not reliable.

    The background is the interpolation of the valleys. The ring is located at the maximum of the
    smoothed background-subtracted signal, and its centroid is calculated on the peak only: the
    contiguous bins above half of the maximum. The measure is rejected when:

    * the maximum is on the border of the window (not a peak),
    * the peak is truncated by a hole (mask, gap) or by the border of the window,
    * the signal-to-noise ratio of the peak is too low.

    :param pos, val, ok: position, value and validity of the valleys of this sector
    :param left, right: indices of the valleys on both sides of the ring
    :param min_snr: minimum signal-to-noise ratio of the peak
    :param width: width (in bins) of the running mean used to find the maximum
    """
    # Background: continuous interpolation of all the valleys of this sector
    sel = numpy.flatnonzero(ok)
    if sel.size < 2 or pos[left] >= pos[right]:
        return None
    x_valley = pos[sel]
    if numpy.any(numpy.diff(x_valley) <= 0):
        sel = sel[numpy.concatenate(([True], numpy.diff(x_valley) > 0))]
        if left not in sel or right not in sel:
            return None
        x_valley = pos[sel]
    background = PchipInterpolator(x_valley, val[sel], extrapolate=False)
    inside = (radial >= pos[left]) & (radial <= pos[right])
    use = inside & valid
    if inside.sum() < 3 or use.sum() < 3:
        return None
    signal = numpy.zeros(radial.size)
    signal[use] = intensity[use] - background(radial[use])
    smooth, support = _smooth(signal, use, width)

    # The maximum of the peak, which must not be on the border of the window
    candidates = numpy.where(use & (support >= 0.5), smooth, -numpy.inf)
    top = int(candidates.argmax())
    maximum = candidates[top]
    window = numpy.flatnonzero(inside)
    if not numpy.isfinite(maximum) or maximum <= 0 or top <= window[0] or top >= window[-1]:
        return None

    # The peak: contiguous bins above half of the maximum, closed on both sides by valid bins below it
    half = maximum / 2.0
    above = use & (smooth > half)
    lo = hi = top
    while lo > 0 and above[lo - 1]:
        lo -= 1
    while hi < radial.size - 1 and above[hi + 1]:
        hi += 1
    for border in (lo - 1, hi + 1):
        if border < 0 or border >= radial.size or not (use[border] and smooth[border] <= half):
            return None  # truncated by a hole or by the window
    if hi - lo + 1 < 3:
        return None
    zone = slice(lo, hi + 1)
    total = signal[zone].sum()
    noise = numpy.sqrt(numpy.sum(numpy.where(numpy.isfinite(sigma[zone]), sigma[zone], 0.0) ** 2))
    if not numpy.isfinite(total) or total <= 0 or (noise > 0 and total / noise < min_snr):
        return None
    return float(numpy.dot(signal[zone], radial[zone]) / total)
