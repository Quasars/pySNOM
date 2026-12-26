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
)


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

    def test_singlechannel_process(self):
        a2, p2, wn2 = ProcessSingleChannel(order=2, simpleoutput=True).transform(
            self.ifg
        )

        np.testing.assert_almost_equal(a2[500], 62.18682449597315)
        np.testing.assert_almost_equal(p2[500], 2.7921248371008596)
        np.testing.assert_almost_equal(wn2[500], 1276.2183207594132)

    def test_multichannel_process(self):
        s_multichannel = ProcessMultiChannels(apod=True).transform(self.ifg)

        np.testing.assert_almost_equal(
            s_multichannel.data["O3A"][500], 23.374168641358338
        )
        np.testing.assert_almost_equal(
            s_multichannel.data["O3P"][500], -0.9999766071179981
        )
        np.testing.assert_almost_equal(
            s_multichannel.data["Wavenumber"][500], 1276.2183207594132
        )

    def test_fullauto_process(self):
        s_allpoints = ProcessAllPoints().transform(self.ifg)

        np.testing.assert_almost_equal(s_allpoints.data["O3A"][500], 23.374168641358338)
        np.testing.assert_almost_equal(
            s_allpoints.data["O3P"][500], -0.9999766071179981
        )
        np.testing.assert_almost_equal(
            s_allpoints.data["Wavenumber"][500], 1276.2183207594132
        )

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


if __name__ == "__main__":
    unittest.main()
