"""Classes and helpers for processing nanoFTIR interferogram data.

This module provides :class:`NeaInterferogram`, a container for raw
interferogram channels and their acquisition parameters, transformations for
interpolation and Fourier processing, and :class:`Tools` utilities for
reshaping data and analysing measurement steps.
"""

import numpy as np
import copy
from enum import Enum
from scipy import signal
from scipy.fft import fft
from scipy.interpolate import CubicSpline, interp1d
from pySNOM.spectra import NeaSpectrum

MeasurementModes = Enum("MeasurementModes", ["None", "nanoFTIR"])
DataTypes = Enum("DataTypes", ["Amplitude", "Phase", "Topography"])
ChannelTypes = Enum("ChannelTypes", ["None", "Optical", "Mechanical"])
ScanTypes = Enum("ScanTypes", ["Point", "LineScan", "HyperScan"])


# INTERFEROGRAMS ------------------------------------------------------------------------------------------------------------------
class NeaInterferogram(NeaSpectrum):
    """Container for raw nanoFTIR interferograms and acquisition parameters.

    Parameters
    ----------
    data : dict
        Dictionary mapping channel names to raw interferogram arrays. For
        line scans and hyperscans, arrays are reshaped to
        ``(PixelArea[0], PixelArea[1], PixelArea[2] * Averaging)``. The
        dictionary itself is copied and does not change, but the arrays can
        share memory with the original ones.
    parameters : dict
        Measurement parameter dictionary containing at least ``"PixelArea"``
        and ``"Averaging"`` entries.
    scantype : str, optional
        Name of a :data:`ScanTypes` member used when parameters do not resolve
        the scan geometry.
    filename : str, optional
        Full path, including name, of the source file.
    mode : str, optional
        Name of a :data:`MeasurementModes` member used when parameters do not
        resolve the measurement mode.

    Attributes
    ----------
    data : dict
        Reshaped interferogram channels.
    filename : str or None
        Source file path.
    mode : str
        Resolved measurement mode name.
    scantype : str
        Resolved scan geometry name.
    parameters : dict
        Measurement parameter dictionary.
    """

    @property
    def data(self):
        """Dictionary containing the measurement channels."""
        return self._data

    @data.setter
    def data(self, value):
        """Data setter to reshape properly"""
        # copy the dictionary, so that the original one does not change
        self._data = Tools.reshape_ifg_data(dict(value), self._parameters)

    def add_channel(self, values, channelname):
        """Add a channel and reshape it to the interferogram layout.

        Parameters
        ----------
        values : array_like
            Flat channel values with a length matching the measurement
            dimensions.
        channelname : str
            Name under which to store the channel.

        Raises
        ------
        ValueError
            If `channelname` already exists in :attr:`data`.
        """
        if channelname not in list(self._data.keys()):
            self._data[channelname] = np.reshape(
                values,
                (
                    int(self.parameters["PixelArea"][0]),
                    int(self.parameters["PixelArea"][1]),
                    int(self.parameters["PixelArea"][2] * self.parameters["Averaging"]),
                ),
            )
        else:
            raise ValueError


INTERPOLATORS = {"spline": CubicSpline, "linear": interp1d}

# Calculate the interferogram to process from amplitude and phase
COMPONENTS = {
    "abs": lambda amp, phi: np.abs(amp * np.exp(1j * phi)),
    "real": lambda amp, phi: np.real(amp * np.exp(1j * phi)),
    "imag": lambda amp, phi: np.imag(amp * np.exp(1j * phi)),
    "complex": lambda amp, phi: amp * np.exp(1j * phi),
    "simple": lambda amp, phi: amp,
}


def _get_option(options, name):
    if name not in options:
        raise ValueError(f"Unknown method {name!r}, use one of: {', '.join(options)}.")
    return options[name]


# TRANSFORMATIONS ------------------------------------------------------------------------------------------------------------------
class Transformation:
    """Base class for interferogram transformations."""

    def transform(self, data):
        """Transform interferogram data.

        Parameters
        ----------
        data : array_like
            Interferogram data to transform.

        Raises
        ------
        NotImplementedError
            Always, unless overridden by a subclass.
        """
        raise NotImplementedError()


class ProcessInterferogram(Transformation):
    """Fourier transform one interpolated interferogram.

    Parameters
    ----------
    apod : bool, optional
        Apply an asymmetric apodization window before the Fourier transform.
    windowtype : str, optional
        Name of the window function in ``scipy.signal.windows``.
    nzeros : int, optional
        Zero-filling factor applied to the interferogram length.
    wlpidx : int, optional
        Index of the white-light position. If omitted, use the largest
        absolute value of each interferogram.
    """

    def __init__(self, apod=True, windowtype="blackmanharris", nzeros=4, wlpidx=None):
        self.apod = apod
        self.nzeros = nzeros
        self.wlpidx = wlpidx
        self.windowtype = windowtype

    def transform(self, ifg, maxis):
        """Calculate the positive-frequency complex spectrum.

        Parameters
        ----------
        ifg : array_like
            One-dimensional, uniformly sampled interferogram.
        maxis : array_like
            Mirror-position axis corresponding to `ifg`, in metres.

        Returns
        -------
        complex ndarray
            Positive-frequency complex spectrum after centering and FFT.
        ndarray
            Wavenumber axis corresponding to the returned spectrum, in
            inverse centimetres. It starts at zero.
        """
        # Find the location index of the WLP
        wlpidx = self.wlpidx
        if wlpidx is None:
            wlpidx = np.argmax(np.abs(ifg))
        # Create apodization window
        if self.apod:
            w = Tools.asymmetric_window(
                npoints=len(ifg), centerindex=wlpidx, windowtype=self.windowtype
            )
        else:
            w = np.ones(np.shape(ifg))
        ifg = ifg - np.mean(ifg)
        # Calculate FFT, only with zero and positive frequencies
        npoints = self.nzeros * len(ifg)
        complex_spectrum = fft(ifg * w, npoints)[: npoints - npoints // 2]
        # Calculate frequency axis
        stepsize = np.median(np.diff(maxis * 1e6))
        # the optical path difference is twice the mirror displacement
        faxis = np.arange(len(complex_spectrum)) / (npoints * stepsize) * 10000 / 2
        return complex_spectrum, faxis


class InterpolateInterferogram(Transformation):
    """Reinterpolate raw interferograms to a uniform mirror-position grid.

    Parameters
    ----------
    method : {"spline", "linear"}, optional
        Interpolation method. ``"spline"`` uses
        :class:`scipy.interpolate.CubicSpline`; ``"linear"`` uses
        :func:`scipy.interpolate.interp1d`.
    """

    def __init__(self, method="spline"):
        self.method = method

    def _interpolate(self, maxis, ifg, newmaxis):
        """Interpolate a single run, which can have unknown values and positions in any
        order."""
        interpolator = _get_option(INTERPOLATORS, self.method)
        valid = np.isfinite(maxis) & np.isfinite(ifg)
        maxis, indices = np.unique(maxis[valid], return_index=True)  # also sorts
        if len(maxis) < 2:
            return np.full(len(newmaxis), np.nan)
        # Runs can be shorter than the common axis: hold their first or last value
        # there, because extrapolated splines diverge
        newmaxis = np.clip(newmaxis, maxis[0], maxis[-1])
        return interpolator(maxis, ifg[valid][indices])(newmaxis)

    def transform(self, ifg, maxis):
        """Interpolate one or more interferograms.

        Parameters
        ----------
        ifg : ndarray
            One- or two-dimensional interferogram data. Rows in a 2-D array
            represent separate interferograms.
        maxis : ndarray
            Mirror-position axis or axes corresponding to `ifg`.

        Returns
        -------
        tuple of ndarray
            Interpolated interferograms and their uniform mirror-position
            axis. Where a row of a 2-D array does not reach the ends of the
            common axis, its first or last value is used. Inputs with
            unsupported dimensionality are returned unchanged.

        Raises
        ------
        ValueError
            If the interpolation method is not known.

        Notes
        -----
        The mirror positions can be in any order; the returned axis is increasing.
        Values that are NaN, or have an unknown position, are ignored and
        interpolated from their neighbours. Interferograms with less than two known
        values are NaN.
        """
        if ifg.ndim not in (1, 2):
            return ifg, maxis

        # a single interferogram is handled as an array with one row
        runs, positions = np.atleast_2d(ifg), np.atleast_2d(maxis)

        # sometimes the point locations have large jumps at the beginning (neaspec
        # machine artifact), so the common axis is based on the median of the runs,
        # which can be measured in different directions
        median = np.nanmedian(np.sort(positions, axis=1), axis=0)
        newmaxis = np.linspace(np.nanmin(median), np.nanmax(median), num=len(median))

        newifg = np.array(
            [self._interpolate(x, y, newmaxis) for x, y in zip(positions, runs)]
        )
        newmaxis = np.tile(newmaxis, (len(runs), 1))
        return newifg.reshape(ifg.shape), newmaxis.reshape(ifg.shape)


def _optical_orders(data):
    """Return demodulation orders that have both amplitude and phase."""
    orders = []
    for order in range(10):
        available = [f"O{order}{part}" in data for part in "AP"]
        if all(available):
            orders.append(order)
        elif any(available):
            print(f"Skipped processing for order: {order}, since A or P is missing!")
    return orders


def _point_spectrum(data, neaifg):
    """Create a spectrum of a single point with the parameters of its interferogram."""
    parameters = copy.deepcopy(neaifg.parameters)
    return NeaSpectrum(data, parameters, filename=neaifg.filename)


class ProcessSingleChannel(Transformation):
    """Process one optical demodulation channel into a spectrum.

    Parameters
    ----------
    order : int
        Optical demodulation order. Channels ``O{order}A`` and ``O{order}P``
        are read from the interferogram.
    method : {"abs", "real", "imag", "complex", "simple"}, optional
        Representation used to combine amplitude and phase channels.
    apod : bool, optional
        Apply asymmetric apodization before the Fourier transform.
    windowtype : str, optional
        Name of the SciPy window function used for apodization.
    nzeros : int, optional
        Zero-filling factor for the Fourier transform.
    interpmethod : {"spline", "linear"}, optional
        Method used to make the mirror-position grid uniform.
    simpleoutput : bool, optional
        If true, return arrays instead of a :class:`NeaSpectrum`.
    """

    def __init__(
        self,
        order,
        method="complex",
        apod=True,
        windowtype="blackmanharris",
        nzeros=4,
        interpmethod="spline",
        simpleoutput=False,
    ):
        self.order = order
        self.method = method
        self.windowtype = windowtype
        self.apod = apod
        self.nzeros = nzeros
        self.interpmethod = interpmethod
        self.simpleoutput = simpleoutput

    def transform(self, neaifg):  # Load amplitude and phase of the given channel
        """Process the selected channel of `neaifg`.

        Parameters
        ----------
        neaifg : NeaInterferogram
            Interferogram containing amplitude, phase, and mirror-position
            channels for the requested order.

        Returns
        -------
        tuple of ndarray or NeaSpectrum
            If `simpleoutput` is true, return ``(amplitude, phase,
            wavenumber)``. Otherwise return the processed data as a
            :class:`pySNOM.spectra.NeaSpectrum`.
        """
        channelA, channelP = f"O{self.order}A", f"O{self.order}P"
        shape = (neaifg.parameters["Averaging"], neaifg.parameters["PixelArea"][2])
        ifgA, ifgP, maxis = (
            np.reshape(neaifg.data[name], shape) for name in (channelA, channelP, "M")
        )

        ifg = _get_option(COMPONENTS, self.method)(ifgA, ifgP)
        ifg, maxis = InterpolateInterferogram(method=self.interpmethod).transform(
            ifg, maxis
        )

        # Ignore runs without values, except if there are no others
        valid = ~np.isnan(ifg).any(axis=1)
        if valid.any():
            ifg, maxis = ifg[valid], maxis[valid]

        # Process the runs separately and average their complex spectra
        spectra, wavenumbers = zip(
            *(
                ProcessInterferogram(
                    apod=self.apod, windowtype=self.windowtype, nzeros=self.nzeros
                ).transform(run, run_maxis)
                for run, run_maxis in zip(ifg, maxis)
            )
        )
        spectrum = np.mean(spectra, axis=0)
        amp, phi, f = np.abs(spectrum), np.angle(spectrum), np.mean(wavenumbers, axis=0)

        if self.simpleoutput:
            return amp, phi, f
        return _point_spectrum({channelA: amp, channelP: phi, "Wavenumber": f}, neaifg)


class ProcessMultiChannels(Transformation):
    """Process optical channels of all available demodulation orders.

    Parameters
    ----------
    method : {"abs", "real", "imag", "complex", "simple"}, optional
        Representation used for each amplitude/phase channel pair.
    apod : bool, optional
        Apply asymmetric apodization before each Fourier transform.
    windowtype : str, optional
        Name of the SciPy window function used for apodization.
    nzeros : int, optional
        Zero-filling factor for each Fourier transform.
    interpmethod : {"spline", "linear"}, optional
        Method used to make the mirror-position grid uniform.
    simpleoutput : bool, optional
        If true, return a dictionary of arrays instead of a
        :class:`NeaSpectrum`.
    """

    def __init__(
        self,
        method="complex",
        apod=True,
        windowtype="blackmanharris",
        nzeros=4,
        interpmethod="spline",
        simpleoutput=False,
    ):
        self.method = method
        self.apod = apod
        self.windowtype = windowtype
        self.nzeros = nzeros
        self.interpmethod = interpmethod
        self.simpleoutput = simpleoutput

    def transform(self, neaifg):
        """Process all optical channels in `neaifg`.

        Orders without amplitude or phase are skipped.

        Parameters
        ----------
        neaifg : NeaInterferogram
            Interferogram containing optical amplitude and phase channels.

        Returns
        -------
        NeaSpectrum or dict
            Amplitude and phase channels and a ``"Wavenumber"`` axis.
        """
        data = {}
        for order in _optical_orders(neaifg.data):
            amp, phi, f = ProcessSingleChannel(
                order,
                method=self.method,
                apod=self.apod,
                windowtype=self.windowtype,
                nzeros=self.nzeros,
                interpmethod=self.interpmethod,
                simpleoutput=True,
            ).transform(neaifg)
            data[f"O{order}A"] = amp
            data[f"O{order}P"] = phi
            data["Wavenumber"] = f

        if self.simpleoutput:
            return data
        return _point_spectrum(data, neaifg)


class ProcessAllPoints(Transformation):
    """Process every spatial point in an interferogram scan.

    Parameters
    ----------
    method : {"abs", "real", "imag", "complex", "simple"}, optional
        Representation used to combine amplitude and phase channels.
    apod : bool, optional
        Apply asymmetric apodization before each Fourier transform.
    windowtype : str, optional
        Name of the SciPy window function used for apodization.
    nzeros : int, optional
        Zero-filling factor for each Fourier transform.
    interpmethod : {"spline", "linear"}, optional
        Method used to make the mirror-position grid uniform.
    """

    def __init__(
        self,
        method="complex",
        apod=True,
        windowtype="blackmanharris",
        nzeros=4,
        interpmethod="spline",
    ):
        self.method = method
        self.apod = apod
        self.windowtype = windowtype
        self.nzeros = nzeros
        self.interpmethod = interpmethod

    def transform(self, neaifg):
        """Process all available optical channels at every scan point.

        Parameters
        ----------
        neaifg : NeaInterferogram
            Point, line-scan, or hyperscan interferogram.

        Returns
        -------
        NeaSpectrum
            Spectrum data with spatial dimensions preserved and processed
            amplitude, phase, and wavenumber channels. The parameters are the
            same as of the interferogram: ``PixelArea[2]`` is the number of
            points in a single interferogram, also in spectra saved by neaspec.
        """
        rows, columns, depth = neaifg.parameters["PixelArea"]
        single_point = rows == 1 and columns == 1
        process = ProcessMultiChannels(
            method=self.method,
            apod=self.apod,
            windowtype=self.windowtype,
            nzeros=self.nzeros,
            interpmethod=self.interpmethod,
            simpleoutput=not single_point,
        )
        if single_point:
            return process.transform(neaifg)

        orders = _optical_orders(neaifg.data)
        channels = ["M"] + [f"O{order}{part}" for order in orders for part in "AP"]
        point_params = {
            "Scan": "Fourier Scan",
            "PixelArea": [1, 1, depth],
            "Averaging": neaifg.parameters["Averaging"],
        }
        points = [
            process.transform(
                NeaInterferogram(
                    {name: neaifg.data[name][i, k] for name in channels}, point_params
                )
            )
            for i, k in np.ndindex(rows, columns)
        ]

        spectra = NeaSpectrum(
            {}, copy.deepcopy(neaifg.parameters), filename=neaifg.filename
        )
        for name in points[0]:
            values = np.array([point[name] for point in points])
            spectra.data[name] = values.reshape(rows, columns, -1)
        return spectra


# TOOLS ------------------------------------------------------------------------------------------------------------------
class Tools:
    """Utility methods for interferogram reshaping and analysis."""

    def __init__(self):
        pass

    @staticmethod
    def reshape_ifg_data(data, params):
        """Reshape raw interferogram channels for spatial scans.

        Parameters
        ----------
        data : dict
            Channel names mapped to flat arrays. The dictionary is modified
            in place for multi-point data.
        params : dict
            Measurement parameters containing ``"PixelArea"`` and
            ``"Averaging"``.

        Returns
        -------
        dict
            The input dictionary, with multi-point channels reshaped to
            ``(PixelArea[0], PixelArea[1], PixelArea[2] * Averaging)``.
        """
        if params["PixelArea"][1] != 1 or params["PixelArea"][0] != 1:
            for channel in list(data.keys()):
                data[channel] = np.reshape(
                    data[channel],
                    (
                        int(params["PixelArea"][0]),
                        int(params["PixelArea"][1]),
                        int(params["PixelArea"][2] * params["Averaging"]),
                    ),
                )
            return data
        else:
            return data

    @staticmethod
    def reshape_linescan_interferogram(data, parameters):
        """Reshape line-scan data into spatial points and interferogram depth.

        Parameters
        ----------
        data : array_like
            Raw line-scan values.
        parameters : dict
            Measurement parameters containing ``"PixelArea"``.

        Returns
        -------
        ndarray
            Array with shape ``(PixelArea[0], PixelArea[2])``.
        """
        return np.reshape(
            np.ravel(data), (parameters["PixelArea"][0], parameters["PixelArea"][2])
        )

    @staticmethod
    def asymmetric_window(npoints, centerindex=None, windowtype="blackmanharris"):
        """Construct an asymmetric window centered at a white-light position.

        Parameters
        ----------
        npoints : int
            Number of samples in the output window.
        centerindex : int, optional
            Index of the window center. Defaults to the midpoint.
        windowtype : str, optional
            Name of a window function in ``scipy.signal.windows``.

        Returns
        -------
        ndarray
            Window with `npoints` samples.
        """
        if centerindex is None:
            centerindex = npoints // 2

        # Calculate the length of the two sides
        length1 = (centerindex) * 2
        length2 = (npoints - centerindex) * 2

        # Generate the two parts of the window

        windowfunc = getattr(signal.windows, windowtype)
        windowPart1 = windowfunc(length1)
        windowPart2 = windowfunc(length2)

        # Construct the asymetric window from the two sides
        asymWindow1 = windowPart1[0 : int(len(windowPart1) / 2)]
        asymWindow2 = windowPart2[int(len(windowPart2) / 2) :]

        return np.concatenate((asymWindow1, asymWindow2))

    @staticmethod
    def analyse_steps(maxis):
        """Calculate mean step sizes and their spread for mirror positions.

        Parameters
        ----------
        maxis : ndarray
            Two-dimensional array whose rows contain mirror-position axes.

        Returns
        -------
        tuple of ndarray
            Mean step sizes and standard deviations of the step sizes, each
            with shape ``(number_of_rows, 1)``.
        """
        stepsize = np.zeros((np.shape(maxis)[0], 1))
        stepspread = np.zeros((np.shape(maxis)[0], 1))
        for i in range(np.shape(maxis)[0]):
            stepsize[i] = np.mean(np.diff(maxis[i, :]))
            stepspread[i] = np.std(np.diff(maxis[i, :]))

        return stepsize, stepspread
