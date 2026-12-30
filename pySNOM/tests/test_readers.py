import unittest
from importlib.util import find_spec
import os
import tempfile

import numpy as np

import pySNOM
from pySNOM import readers


class TestReaders(unittest.TestCase):
    def test_gwyread(self):
        f = "datasets/testPsHetData.gwy"
        file_reader = readers.GwyReader(
            fullfilepath=os.path.join(pySNOM.__path__[0], f), channelname="O3A raw"
        )
        gwy_image = file_reader.read()

        np.testing.assert_almost_equal(gwy_image.data[7][7], 15.213262557983398)
        np.testing.assert_almost_equal(gwy_image.data[8][8], 15.736936569213867)
        np.testing.assert_almost_equal(gwy_image.data[9][9], 13.609171867370605)

    @unittest.skipIf(find_spec("gsffile") is None, "gsffile is not installed")
    def test_readgsf(self):
        f = "datasets/testPsHet O3A raw.gsf"
        file_reader = readers.GsfReader(os.path.join(pySNOM.__path__[0], f))
        gwy_image = file_reader.read()

        np.testing.assert_almost_equal(gwy_image.data[7][7], 15.213262557983398)
        np.testing.assert_almost_equal(gwy_image.data[8][8], 15.736936569213867)
        np.testing.assert_almost_equal(gwy_image.data[9][9], 13.609171867370605)

    def test_inforead(self):
        f = "datasets/testinfofile.txt"
        file_reader = readers.NeaInfoReader(os.path.join(pySNOM.__path__[0], f))
        data = file_reader.read()

        np.testing.assert_approx_equal(data["ScanArea"][0], 5.000)
        np.testing.assert_almost_equal(data["TargetWavelength"], 6.006)
        np.testing.assert_string_equal(data["DemodulationMode"], "PsHet")

    def test_general_reader_ifg(self):
        f = "datasets/testifg_singlepoint.txt"
        file_reader = readers.NeaSpectralReader(os.path.join(pySNOM.__path__[0], f))
        data, params = file_reader.read()

        np.testing.assert_almost_equal(data["O2A"][0], 9.580825)
        np.testing.assert_almost_equal(params["Regulator"][0], 3.767854)
        np.testing.assert_string_equal(params["Scan"], "Fourier Scan")

    def test_general_reader_spectrum(self):
        f = "datasets/testspectrum_singlepoint.txt"
        file_reader = readers.NeaSpectralReader(os.path.join(pySNOM.__path__[0], f))
        data, params = file_reader.read()

        np.testing.assert_almost_equal(data["O2A"][0], 0.1600194)
        np.testing.assert_string_equal(params["Scan"], "Fourier Scan")

    def test_general_reader_nanoraman(self):
        f = "datasets/testspectrum_nanoraman.txt"
        file_reader = readers.NeaSpectralReader(os.path.join(pySNOM.__path__[0], f))
        data, params = file_reader.read()

        np.testing.assert_almost_equal(data["Data"][0], 11.0)
        np.testing.assert_string_equal(
            params["Scan"], "AFM-Raman/PL Scan (Tapping Mode)"
        )

    def test_spectral_reader_preserves_all_nan_channels(self):
        contents = (
            "www.neaspec.com\n"
            "# Scan:\t\tFourier Scan\n"
            "Row\tColumn\tO1A\tO1P\tO2A\n"
            "0\t0\tNaN\tNaN\t1.0\n"
            "0\t0\tNaN\tNaN\t2.0\n"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            filepath = os.path.join(temp_dir, "all_nan_channels.txt")
            with open(filepath, "w", encoding="utf-8") as file:
                file.write(contents)

            data, _ = readers.NeaSpectralReader(filepath).read()

        self.assertIn("O1A", data)
        self.assertIn("O1P", data)
        self.assertTrue(np.isnan(data["O1A"]).all())
        self.assertTrue(np.isnan(data["O1P"]).all())
        np.testing.assert_array_equal(data["O2A"], [1.0, 2.0])

    def test_legacy_nea_reader(self):
        f = "datasets/neafile_test_ifg.nea"
        file_reader = readers.NeaFileLegacyReader(os.path.join(pySNOM.__path__[0], f))
        data, params = file_reader.read()

        np.testing.assert_almost_equal(data["O2A"][0], 0.8251932)
        np.testing.assert_array_equal(list(data.keys())[-1], "M")
        np.testing.assert_string_equal(params["Scan"], "Fourier Scan")

    def test_xyz_reader(self):
        f = "datasets/test_xyz_read.xyz"
        file_reader = readers.ImageStackXYZReader(os.path.join(pySNOM.__path__[0], f))
        data, wn = file_reader.read()

        np.testing.assert_array_equal(wn, np.array([225, 225.818, 226.636]))
        np.testing.assert_equal(np.shape(data), (3, 1, 5))
        np.testing.assert_array_equal(data[2], [[36.7867, 37.7868, 34.9154, 36.6104, 35.8703]])


if __name__ == "__main__":
    unittest.main()
