import copy
import unittest
import os

import numpy as np

import pySNOM
from pySNOM import readers
from pySNOM.interferograms import (
    InterpolateInterferogram,
    NeaInterferogram,
    ProcessSingleChannel,
    ProcessMultiChannels,
    ProcessAllPoints,
    ProcessInterferogram,
    Tools,
)
from pySNOM.spectra import NeaSpectrum


class test_Neaspectrum(unittest.TestCase):
    def __init__(self, methodName: str = "runTest") -> None:
        super().__init__(methodName)
        fdata = "datasets/testifg_singlepoint.txt"
        data_reader = readers.NeaSpectralReader(os.path.join(pySNOM.__path__[0], fdata))
        data, measparams = data_reader.read()
        self.ifg = NeaInterferogram(data, measparams, filename=fdata)

        f = "datasets/testifg_multipoints.txt"
        file_reader = readers.NeaSpectralReader(os.path.join(pySNOM.__path__[0], f))
        data, params = file_reader.read()
        self.multi_ifg = NeaInterferogram(data, params)

    def test_pointinterferogram_object(self):
        np.testing.assert_almost_equal(self.ifg.data["O2A"][100], 9.564073)
        np.testing.assert_string_equal(self.ifg.parameters["Scan"], "Fourier Scan")
        np.testing.assert_string_equal(self.ifg.scantype, "Point")
        np.testing.assert_equal(np.shape(self.ifg.data["O2A"])[0], 2048)

    def test_multipointinterferogram_object(self):
        np.testing.assert_array_equal(
            self.multi_ifg.data["Run"][1, 0], np.asarray([0, 0, 0, 1, 1, 1])
        )

    def test_original_data_is_kept(self):
        f = "datasets/testifg_multipoints.txt"
        file_reader = readers.NeaSpectralReader(os.path.join(pySNOM.__path__[0], f))
        data, params = file_reader.read()
        original = dict(data)

        s = NeaInterferogram(data, params)
        self.assertEqual(s.data["O2A"].ndim, 3)
        s.data["new"] = s.data["O2A"]
        s.data = data  # also if it is set later

        self.assertEqual(data.keys(), original.keys())
        for name, values in data.items():
            self.assertIs(values, original[name])
            self.assertEqual(np.ndim(values), 1)

    def test_singlechannel_process(self):
        a2, p2, wn2 = ProcessSingleChannel(order=2, simpleoutput=True).transform(
            self.ifg
        )

        np.testing.assert_almost_equal(a2[500], 62.18682449597315)
        np.testing.assert_almost_equal(p2[500], 2.7921248371008596)
        np.testing.assert_almost_equal(wn2[500], 1274.632111909)

    def test_multichannel_process(self):
        s_multichannel = ProcessMultiChannels(apod=True).transform(self.ifg)

        np.testing.assert_almost_equal(
            s_multichannel.data["O3A"][500], 23.374168641358338
        )
        np.testing.assert_almost_equal(
            s_multichannel.data["O3P"][500], -0.9999766071179981
        )
        np.testing.assert_almost_equal(
            s_multichannel.data["Wavenumber"][500], 1274.632111909
        )

    def test_fullauto_process(self):
        s_allpoints = ProcessAllPoints().transform(self.ifg)

        np.testing.assert_almost_equal(s_allpoints.data["O3A"][500], 23.374168641358338)
        np.testing.assert_almost_equal(
            s_allpoints.data["O3P"][500], -0.9999766071179981
        )
        np.testing.assert_almost_equal(
            s_allpoints.data["Wavenumber"][500], 1274.632111909
        )

    def test_multichannel_simple_output(self):
        data = ProcessMultiChannels(simpleoutput=True).transform(self.ifg)
        spectrum = ProcessMultiChannels().transform(self.ifg)
        self.assertEqual(data.keys(), spectrum.data.keys())
        for name, values in data.items():
            np.testing.assert_array_equal(values, spectrum.data[name])

    def test_add_channel(self):
        for f in ("testifg_singlepoint.txt", "testifg_multipoints.txt"):
            path = os.path.join(pySNOM.__path__[0], "datasets", f)
            data, params = readers.NeaSpectralReader(path).read()
            with self.subTest(f=f):
                ifg = NeaInterferogram(data, params)
                ifg.add_channel(data["O2A"], "new")
                np.testing.assert_array_equal(ifg.data["new"], ifg.data["O2A"])
                with self.assertRaisesRegex(ValueError, "new"):
                    ifg.add_channel(data["O2A"], "new")
                with self.assertRaises(ValueError):
                    ifg.add_channel(data["O2A"][:-1], "short")

                empty = NeaInterferogram({}, params)
                empty.add_channel(data["O2A"], "O2A")
                np.testing.assert_array_equal(empty.data["O2A"], ifg.data["O2A"])

    def test_parameters_are_kept(self):
        original = copy.deepcopy(self.ifg.parameters)
        for process in (
            ProcessSingleChannel(2),
            ProcessMultiChannels(),
            ProcessAllPoints(),
        ):
            spectrum = process.transform(self.ifg)
            self.assertEqual(spectrum.parameters, original)
            self.assertEqual(spectrum.filename, self.ifg.filename)
            # the same convention as for spectra saved by neaspec
            spectrum.add_channel(spectrum.data["O2A"], "new", zerofilling=2)

    def test_unknown_method(self):
        for kwargs in ({"method": "unknown"}, {"interpmethod": "unknown"}):
            with self.subTest(kwargs), self.assertRaisesRegex(ValueError, "unknown"):
                ProcessSingleChannel(2, **kwargs).transform(self.ifg)

    def test_unknown_values(self):
        def process():
            return ProcessSingleChannel(2, simpleoutput=True).transform(self.ifg)

        expected, _, _ = process()
        self.ifg.data["O2A"][100] = np.nan
        self.ifg.data["O2P"][200] = np.nan
        self.ifg.data["M"][[0, 300, 1023]] = np.nan
        amp, _, _ = process()
        np.testing.assert_allclose(amp, expected, atol=0.01 * np.max(expected))

        # a run without values is ignored
        self.ifg.data["O2A"][:1024] = np.nan
        amp, _, _ = process()
        self.assertTrue(np.all(np.isfinite(amp)))
        self.ifg.data["O2A"][:] = np.nan
        amp, _, wn = process()
        self.assertTrue(np.all(np.isnan(amp)))
        self.assertTrue(np.all(np.isfinite(wn)))

    def test_missing_channels(self):
        del self.ifg.data["O1A"], self.ifg.data["O1P"], self.ifg.data["O5A"]
        expected = {f"O{order}{part}" for order in (0, 2, 3, 4) for part in "AP"}
        for process in (ProcessMultiChannels(), ProcessAllPoints()):
            spectrum = process.transform(self.ifg)
            self.assertEqual(set(spectrum.data), expected | {"Wavenumber"})

    def test_fullauto_process_linescan(self):
        # Two identical points: each order has to match the single point result
        params = copy.deepcopy(self.ifg.parameters)
        params["PixelArea"] = [2, 1, params["PixelArea"][2]]
        data = {name: np.tile(values, 2) for name, values in self.ifg.data.items()}
        linescan = NeaInterferogram(data, params)

        s_linescan = ProcessAllPoints().transform(linescan)
        s_point = ProcessMultiChannels().transform(self.ifg)

        for order in range(6):
            for channel in (f"O{order}A", f"O{order}P"):
                for point in range(2):
                    np.testing.assert_allclose(
                        s_linescan.data[channel][point, 0], s_point.data[channel]
                    )

    def test_interpolation_shorter_run(self):
        # The first position jumps in most runs, so the common axis starts before the last run
        maxis = np.tile(np.arange(10, 60, dtype=float), (3, 1))
        maxis[:2, 0] = 4
        real = 1 + 0.1 * (-1) ** np.arange(50) * np.ones((3, 1))

        for method in ("spline", "linear"):
            for ifg in (real, real * np.exp(1.5j)):
                newifg, newmaxis = InterpolateInterferogram(method=method).transform(
                    ifg, maxis
                )
                outside = newmaxis[2] < maxis[2, 0]
                self.assertTrue(outside.any())
                np.testing.assert_allclose(newifg[2, outside], ifg[2, 0])
                np.testing.assert_allclose(newifg[2, -1], ifg[2, -1])


class TestInterpolateInterferogram(unittest.TestCase):
    def setUp(self):
        # not uniform, but the ends are the same as of the uniform axis
        self.uniform = np.linspace(0, 10, 21)
        self.maxis = self.uniform + 0.2 * np.sin(np.pi * self.uniform / 5)

    def test_single_interferogram(self):
        for method in ("spline", "linear"):
            for factor in (1, 1 + 2j):
                with self.subTest(method=method, factor=factor):
                    ifg, maxis = InterpolateInterferogram(method).transform(
                        factor * (3 * self.maxis + 1), self.maxis
                    )
                    np.testing.assert_allclose(maxis, self.uniform, atol=1e-12)
                    np.testing.assert_allclose(ifg, factor * (3 * self.uniform + 1))

    def test_same_as_single_run(self):
        ifg = np.cos(self.maxis) + 1j * np.sin(self.maxis)
        single, single_maxis = InterpolateInterferogram().transform(ifg, self.maxis)
        runs, runs_maxis = InterpolateInterferogram().transform(
            ifg[np.newaxis], self.maxis[np.newaxis]
        )
        np.testing.assert_allclose(single, runs[0])
        np.testing.assert_allclose(single_maxis, runs_maxis[0])

    def test_short_run(self):
        # the last run covers only the positions from 2 to 8
        maxis = np.stack([self.uniform] * 2 + [np.linspace(2, 8, 21)])
        expected = np.clip(self.uniform, 2, 8)
        for method in ("spline", "linear"):
            for factor in (1, 1 + 2j):
                with self.subTest(method=method, factor=factor):
                    ifg, newmaxis = InterpolateInterferogram(method).transform(
                        factor * maxis, maxis
                    )
                    np.testing.assert_allclose(newmaxis, [self.uniform] * 3)
                    np.testing.assert_allclose(
                        ifg[:2], [factor * self.uniform] * 2, atol=1e-12
                    )
                    np.testing.assert_allclose(ifg[2], factor * expected)


    def test_order_of_positions(self):
        ifg = np.cos(self.maxis) + 1j * np.sin(self.maxis)
        for method in ("spline", "linear"):
            interpolate = InterpolateInterferogram(method).transform
            expected, expected_maxis = interpolate(ifg, self.maxis)
            backward, maxis = interpolate(ifg[::-1], self.maxis[::-1])
            np.testing.assert_allclose(backward, expected)
            np.testing.assert_allclose(maxis, expected_maxis)
            # runs measured in both directions
            both, maxis = interpolate(
                np.stack((ifg, ifg[::-1])), np.stack((self.maxis, self.maxis[::-1]))
            )
            np.testing.assert_allclose(both, [expected] * 2)
            np.testing.assert_allclose(maxis, [expected_maxis] * 2)

    def test_unknown_values(self):
        for method in ("spline", "linear"):
            ifg, maxis = 3 * self.maxis + 1, self.maxis.copy()
            ifg[[0, 5]] = np.nan
            maxis[8] = np.nan
            out, newmaxis = InterpolateInterferogram(method).transform(ifg, maxis)
            np.testing.assert_allclose(newmaxis, self.uniform, atol=1e-12)
            # the first known value is held
            expected = 3 * np.maximum(self.uniform, self.maxis[1]) + 1
            np.testing.assert_allclose(out, expected)

    def test_repeated_position(self):
        self.maxis[5] = self.maxis[4]
        for method in ("spline", "linear"):
            out, _ = InterpolateInterferogram(method).transform(
                3 * self.maxis + 1, self.maxis
            )
            np.testing.assert_allclose(out, 3 * self.uniform + 1)


class TestProcessInterferogram(unittest.TestCase):
    def test_reused(self):
        # the white-light position of the first interferogram must not be kept
        maxis = np.linspace(0, 800e-6, 1024)

        def ifg(center):
            x = (maxis - center) / 1e-6
            return np.exp(-((x / 20) ** 2)) * np.cos(2 * np.pi * x / 5)

        process = ProcessInterferogram()
        process.transform(ifg(200e-6), maxis)
        spectrum, _ = process.transform(ifg(600e-6), maxis)
        expected, _ = ProcessInterferogram().transform(ifg(600e-6), maxis)
        np.testing.assert_array_equal(spectrum, expected)

    def test_wavenumbers(self):
        step = 0.4e-6
        for npoints in (256, 255):
            maxis = np.arange(npoints) * step
            for nzeros in (1, 3, 4):
                # periods are exactly in the interferogram, so the peak is in one point
                for periods in (10, 100):
                    ifg = np.cos(2 * np.pi * periods * np.arange(npoints) / npoints)
                    spectrum, wn = ProcessInterferogram(
                        apod=False, nzeros=nzeros
                    ).transform(ifg, maxis)
                    self.assertEqual(wn[0], 0)
                    self.assertEqual(len(wn), len(spectrum))
                    # the optical path difference is twice the mirror displacement
                    wavelength = 2 * npoints * step / periods
                    with self.subTest(npoints=npoints, nzeros=nzeros, periods=periods):
                        np.testing.assert_allclose(
                            wn[periods * nzeros], 0.01 / wavelength
                        )
                        np.testing.assert_allclose(
                            np.abs(spectrum[periods * nzeros]), npoints / 2, rtol=0.01
                        )

    def test_window_default_center(self):
        for npoints in (100, 101):
            window = Tools.asymmetric_window(npoints)
            self.assertEqual(len(window), npoints)
            np.testing.assert_array_equal(
                window, Tools.asymmetric_window(npoints, npoints // 2)
            )


class TestProcessAllPoints(unittest.TestCase):
    def test_orders_are_independent(self):
        points, averaging, depth = 2, 2, 64
        maxis = np.tile(np.linspace(0, 100e-6, depth), (points, averaging))
        position = maxis - 40e-6
        data = {"M": maxis}
        for order, period in ((2, 10e-6), (3, 15e-6)):
            scale = order * np.array([[1], [2]])  # each point is different
            data[f"O{order}A"] = scale * (2 + np.cos(2 * np.pi * position / period))
            data[f"O{order}P"] = 0.1 * scale * np.exp(-((position / 20e-6) ** 2))
        params = {
            "Scan": "Fourier Scan",
            "PixelArea": [points, 1, depth],
            "ScanArea": [5.0, 0.0, 0.0],
            "Averaging": averaging,
        }
        spectra = ProcessAllPoints().transform(
            NeaInterferogram(dict(data), params, filename="map.txt")
        )
        self.assertEqual(spectra.parameters, params)
        # the same convention as for spectra saved by neaspec
        self.assertEqual(spectra.data["O2A"].shape, (points, 1, 2 * depth))
        spectra.add_channel(spectra.data["O2A"].ravel(), "new", zerofilling=2)
        self.assertEqual(spectra.filename, "map.txt")

        # processed maps can be loaded again with any zero filling
        for nzeros in (1, 2, 4):
            processed = ProcessAllPoints(nzeros=nzeros).transform(
                NeaInterferogram(dict(data), params)
            )
            loaded = NeaSpectrum(
                {c: d.ravel() for c, d in processed.data.items()}, params
            )
            for name, values in processed.data.items():
                np.testing.assert_array_equal(loaded.data[name], values)

        point_params = {**params, "PixelArea": [1, 1, depth]}
        for i in range(points):
            point = NeaInterferogram({c: d[i] for c, d in data.items()}, point_params)
            for order in (2, 3):
                with self.subTest(point=i, order=order):
                    amp, phi, wn = ProcessSingleChannel(
                        order, simpleoutput=True
                    ).transform(point)
                    np.testing.assert_allclose(spectra.data[f"O{order}A"][i, 0], amp)
                    np.testing.assert_allclose(spectra.data[f"O{order}P"][i, 0], phi)
                    np.testing.assert_allclose(spectra.data["Wavenumber"][i, 0], wn)
        self.assertFalse(np.allclose(spectra.data["O2A"], spectra.data["O3A"]))


if __name__ == "__main__":
    unittest.main()
