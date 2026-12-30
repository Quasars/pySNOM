import unittest
import os

import numpy as np

import pySNOM
from pySNOM import images, interferograms, readers, spectra


class test_Neaspectrum(unittest.TestCase):
    def test_pointspectrum_object(self):
        f = "datasets/testspectrum_singlepoint.txt"
        file_reader = readers.NeaSpectralReader(os.path.join(pySNOM.__path__[0], f))
        data, params = file_reader.read()

        s = spectra.NeaSpectrum(data, params)

        np.testing.assert_almost_equal(s.data["O2A"][0], 0.1600194)
        np.testing.assert_string_equal(s.parameters["Scan"], "Fourier Scan")
        np.testing.assert_string_equal(s.scantype, "Point")
        np.testing.assert_equal(np.shape(s.data["O2A"])[0], 2048)

    def test_add_channel(self):
        for f in ("testspectrum_singlepoint.txt", "testspectrum_multipoint.txt"):
            path = os.path.join(pySNOM.__path__[0], "datasets", f)
            data, params = readers.NeaSpectralReader(path).read()
            for kwargs in ({}, {"zerofilling": 2}):
                with self.subTest(f=f, kwargs=kwargs):
                    s = spectra.NeaSpectrum(data, params)
                    s.add_channel(data["O3A"], "O6A", **kwargs)
                    np.testing.assert_array_equal(s.data["O6A"], s.data["O3A"])
                    with self.assertRaisesRegex(ValueError, "O6A"):
                        s.add_channel(data["O3A"], "O6A", **kwargs)
                    with self.assertRaises(ValueError):
                        s.add_channel(data["O3A"][:-1], "O7A", **kwargs)
                    self.assertNotIn("O7A", s.data)

    def test_add_channel_without_parameters(self):
        s = spectra.NeaSpectrum({"O2A": np.arange(4.0)}, None)
        s.add_channel([1, 2, 3, 4], "new")
        np.testing.assert_array_equal(s.data["new"], [1, 2, 3, 4])

    def test_add_channel_to_empty_spectrum(self):
        for area, shape in (([1, 1, 2], (8,)), ([2, 1, 2], (2, 1, 4))):
            params = {"Scan": "Fourier Scan", "PixelArea": area}
            s = spectra.NeaSpectrum({}, params)
            s.add_channel(np.arange(8), "O2A")
            self.assertEqual(s.data["O2A"].shape, shape)

    def test_original_data_is_kept(self):
        f = "datasets/testspectrum_multipoint.txt"
        file_reader = readers.NeaSpectralReader(os.path.join(pySNOM.__path__[0], f))
        data, params = file_reader.read()
        original = dict(data)

        s = spectra.NeaSpectrum(data, params)
        self.assertEqual(s.data["O2A"].ndim, 3)
        s.data["new"] = s.data["O2A"]
        s.data = data  # also if it is set later

        self.assertEqual(data.keys(), original.keys())
        for name, values in data.items():
            self.assertIs(values, original[name])
            self.assertEqual(np.ndim(values), 1)

    def test_without_parameters(self):
        for params in (None, {}):
            s = spectra.NeaSpectrum({"O2A": np.arange(4)}, params, mode="PTE")
            np.testing.assert_array_equal(s.data["O2A"], np.arange(4))
            self.assertEqual((s.mode, s.scantype), ("PTE", "Point"))

    def test_invalid_mode_and_scantype(self):
        data = {"O2A": np.arange(4)}
        with self.assertRaisesRegex(ValueError, "'FTIR' is not a measurement mode.*PTE"):
            spectra.NeaSpectrum(data, None, mode="FTIR")
        with self.assertRaisesRegex(ValueError, "'Map' is not a scan type.*LineScan"):
            spectra.NeaSpectrum(data, None, scantype="Map")

        # they are not used if there are parameters
        params = {"Scan": "Fourier Scan", "PixelArea": [1, 1, 2]}
        s = spectra.NeaSpectrum(data, params, scantype="Map", mode="FTIR")
        self.assertEqual((s.mode, s.scantype), ("nanoFTIR", "Point"))

    def test_invalid_parameters(self):
        data = {"O2A": np.arange(4)}
        valid = {"Scan": "Fourier Scan", "PixelArea": [1, 1, 2]}
        for params, message in (
            ({"PixelArea": [1, 1, 2]}, "Missing.*: Scan"),
            ({"Scan": "Fourier Scan"}, "Missing.*: PixelArea"),
            ({"Averaging": 1}, "Missing.*: Scan, PixelArea"),
            ({**valid, "Scan": "XYZ"}, "'XYZ' is not a known spectral scan.*Fourier"),
            ({**valid, "PixelArea": 1.0}, "PixelArea is not valid: 1.0"),
            ({**valid, "PixelArea": [1]}, "PixelArea is not valid"),
        ):
            with self.subTest(params=params):
                with self.assertRaisesRegex(ValueError, message):
                    spectra.NeaSpectrum(data, params)

    def test_unknown_channel(self):
        with self.assertRaisesRegex(ValueError, "'Data' is not known"):
            spectra.SingleChannelSpectrum(
                {"Data": np.arange(4)}, np.arange(4), channelname="Data"
            )

        s = spectra.SingleChannelSpectrum({"O3P": np.arange(4)}, np.arange(4))
        s.channel = "O3P"
        with self.assertRaises(ValueError):
            s.channel = "Wavenumber"
        self.assertEqual((s.channel, s.order), ("O3P", 3))  # the valid one is kept

    def test_singlechannelspectrum_object(self):
        for f, scantype, shape in (
            ("datasets/testspectrum_singlepoint.txt", "Point", (2048,)),
            ("datasets/testspectrum_multipoint.txt", "LineScan", (2, 1, 4)),
        ):
            file_reader = readers.NeaSpectralReader(os.path.join(pySNOM.__path__[0], f))
            data, params = file_reader.read()
            wn = np.unique(data["Wavenumber"])
            channel = {"O3P": data["O3P"]}

            s = spectra.SingleChannelSpectrum(
                channel, wn, filename=f, parameters=params, channelname="O3P"
            )

            self.assertEqual(s.data["O3P"].shape, shape)
            self.assertIs(s.wndata, wn)
            self.assertEqual(s.filename, f)
            self.assertEqual(s.parameters, params)
            self.assertEqual((s.mode, s.scantype), ("nanoFTIR", scantype))
            self.assertEqual((s.channel, s.order), ("O3P", 3))
            self.assertEqual(s.channeltype.name, "Optical")
            self.assertEqual(s.datatype.name, "Phase")

    def test_singlechannelspectrum_defaults(self):
        s = spectra.SingleChannelSpectrum({"O2A": np.ones(4)}, np.arange(4), mode="PTE")
        self.assertEqual((s.mode, s.scantype), ("PTE", "Point"))
        self.assertIsNone(s.filename)
        self.assertEqual((s.channel, s.order), ("O2A", 2))
        self.assertEqual(s.datatype.name, "Amplitude")

        s.channel = "M1P"
        self.assertEqual((s.order, s.channeltype.name), (1, "Mechanical"))
        self.assertEqual(s.datatype.name, "Phase")

    def test_shared_types(self):
        for module in (spectra, interferograms):
            self.assertIs(module.DataTypes, images.DataTypes)
            self.assertIs(module.ChannelTypes, images.ChannelTypes)

    def test_transformations_with_datatype_of_channel(self):
        wn = np.array([1000.0, 1500.0, 2000.0])
        amplitude, phase = (
            spectra.SingleChannelSpectrum({name: values}, wn, channelname=name)
            for name, values in (
                ("O2A", np.array([2.0, 4.0, 8.0])),
                ("O2P", np.array([1.0, 2.0, 3.0])),
            )
        )

        out = spectra.ConstantNormalize(2.0, datatype=amplitude.datatype).transform(
            amplitude.data["O2A"], wn
        )
        np.testing.assert_allclose(out, [1.0, 2.0, 4.0])

        out = spectra.LinearNormalize(1000, 2000, amplitude.datatype).transform(
            amplitude.data["O2A"], wn
        )
        np.testing.assert_allclose(out, [1.0, 0.8, 1.0])

        out = spectra.NormalizeSpectrum(phase.datatype).transform(
            phase.data["O2P"], np.ones(3)
        )
        np.testing.assert_allclose(out, [0.0, 1.0, 2.0], atol=1e-12)

        out = spectra.Scale(2.0, phase.datatype).transform(phase.data["O2P"])
        np.testing.assert_allclose(out, [2.0, 4.0 - 2 * np.pi, 6.0 - 2 * np.pi])

    def test_spectral_length(self):
        params = {"Scan": "Fourier Scan", "PixelArea": [2, 1, 2]}
        point_params = {**params, "PixelArea": [1, 1, 2]}
        values = np.arange(8.0)
        # the axis can be different at each point
        wn = np.array([0.0, 1.0, 2.0, 3.0, 0.0, 1.01, 2.02, 3.03])

        s = spectra.NeaSpectrum({"O2A": values, "Wavenumber": wn}, params)
        np.testing.assert_array_equal(s.data["O2A"], values.reshape(2, 1, 4))
        np.testing.assert_array_equal(s.data["Wavenumber"], wn.reshape(2, 1, 4))

        s = spectra.NeaSpectrum({"O2A": values, "Wavenumber": wn}, point_params)
        self.assertEqual(s.data["O2A"].shape, (8,))

        s = spectra.NeaSpectrum({"O2A": values, "Wavenumber": wn * np.nan}, params)
        self.assertEqual(s.data["O2A"].shape, (2, 1, 4))

        s = spectra.SingleChannelSpectrum({"O2A": values[:6]}, wn, parameters=params)
        self.assertEqual(s.data["O2A"].shape, (2, 1, 3))

    def test_spectral_length_invalid(self):
        params = {"Scan": "Fourier Scan", "PixelArea": [2, 2, 2]}
        values = np.arange(8.0)
        # only two of the four points were measured
        for counter in ("Depth", "Index", "Omega"):
            data = {"O2A": values, counter: np.tile(np.arange(4), 2)}
            with self.subTest(counter=counter), self.assertRaises(ValueError):
                spectra.NeaSpectrum(data, params)
        with self.assertRaises(ValueError):
            spectra.NeaSpectrum({"O2A": values[:7]}, params)
        with self.assertRaisesRegex(ValueError, "same number"):
            spectra.NeaSpectrum({"O2A": values, "Wavenumber": values[:4]}, params)

    def test_multipointspectrum_object(self):
        f = "datasets/testspectrum_multipoint.txt"
        file_reader = readers.NeaSpectralReader(os.path.join(pySNOM.__path__[0], f))
        data, params = file_reader.read()

        s = spectra.NeaSpectrum(data, params)

        np.testing.assert_almost_equal(s.data["O2A"][1, 0, 0], 0.1600194)
        np.testing.assert_string_equal(s.parameters["Scan"], "Fourier Scan")
        np.testing.assert_string_equal(s.scantype, "LineScan")
        np.testing.assert_equal(np.shape(s.data["O2A"])[2], 4)

    def test_transfromations(self):
        f = "datasets/testspectrum_singlepoint.txt"
        file_reader = readers.NeaSpectralReader(os.path.join(pySNOM.__path__[0], f))
        data, params = file_reader.read()
        fref = "datasets/testspectrum_singlepoint_ref.txt"
        file_reader_ref = readers.NeaSpectralReader(
            os.path.join(pySNOM.__path__[0], fref)
        )
        data_ref, params_ref = file_reader_ref.read()

        s = spectra.NeaSpectrum(data, params)
        r = spectra.NeaSpectrum(data_ref, params_ref)

        channel = "O2A"
        normdata = spectra.NormalizeSpectrum(spectra.DataTypes.Amplitude).transform(
            s.data[channel], r.data[channel]
        )
        corrdata = spectra.LinearNormalize(
            wavenumber1=1000, wavenumber2=2200, datatype=spectra.DataTypes.Amplitude
        ).transform(normdata, s.data["Wavenumber"])

        np.testing.assert_almost_equal(normdata[1000], 0.7278023)
        np.testing.assert_almost_equal(corrdata[1000], 0.9795999)

    def test_constant_normalize_from_spectrum_amplitude(self):
        spectrum = np.array([2.0, 4.0, 8.0])
        wnaxis = np.array([900.0, 1000.0, 1100.0])

        # value=1005 selects the nearest wavenumber point at 1000 (index 1).
        normalized = spectra.ConstantNormalize(
            value=1005.0,
            from_spectrum=True,
            datatype=spectra.DataTypes.Amplitude,
        ).transform(spectrum, wnaxis)

        np.testing.assert_allclose(normalized, np.array([0.5, 1.0, 2.0]))

    def test_constant_normalize_from_spectrum_phase(self):
        spectrum = np.array([0.2, 0.5, 1.1])
        wnaxis = np.array([900.0, 1000.0, 1100.0])

        # value=1002 selects the nearest wavenumber point at 1000 (index 1).
        normalized = spectra.ConstantNormalize(
            value=1002.0,
            from_spectrum=True,
            datatype=spectra.DataTypes.Phase,
        ).transform(spectrum, wnaxis)

        np.testing.assert_allclose(normalized, np.array([-0.3, 0.0, 0.6]))

    def test_normalize_spectrum_phase(self):
        reference = np.array([0.5, -3.0, 3.0, 1.0, -1.0])
        difference = np.array([2.0, 3.0, 4.0, 5.0, 6.0])
        spectrum = np.angle(np.exp(1j * (reference + difference)))
        wrapped = np.array([2.0, 3.0, 4.0 - 2 * np.pi, 5.0 - 2 * np.pi, 6.0 - 2 * np.pi])

        out = spectra.NormalizeSpectrum().transform(spectrum, reference)
        np.testing.assert_allclose(out, wrapped)

        unwrap = spectra.NormalizeSpectrum(dounwrap=True)
        np.testing.assert_allclose(unwrap.transform(spectrum, reference), difference)

        # each spectrum of a 2D array is unwrapped separately
        out = unwrap.transform(np.array([spectrum, spectrum]), reference)
        np.testing.assert_allclose(out, [difference, difference])

    def test_normalize_spectrum_unwrap_unknown_values(self):
        # known neighbours always differ by less than pi
        phase = np.array([2.0, 3.0, 4.0, 5.0, 6.0])
        unwrap = spectra.NormalizeSpectrum(dounwrap=True)
        for unknown in ([0], [1], [2, 3], [4], [0, 1, 2, 3, 4]):
            with self.subTest(unknown=unknown):
                spectrum = phase.copy()
                spectrum[unknown] = np.nan
                out = unwrap.transform(spectrum, np.zeros(5))
                np.testing.assert_allclose(out, spectrum)

    def test_shift_phase_to_zero_linear_phase(self):
        wnaxis = np.array([900.0, 1000.0, 1100.0, 1200.0])
        # Linear phase with offset and slope; ShiftPhaseToZero should remove both.
        spectrum = np.array([0.0, 0.1, 0.2, 0.3])

        shifted = spectra.ShiftPhaseToZero(
            wavenumber1=1000.0,
            wavenumber2=1200.0,
        ).transform(spectrum, wnaxis)

        np.testing.assert_allclose(shifted, np.zeros_like(shifted), atol=1e-12)

    def test_shift_phase_to_zero_unwrap(self):
        wnaxis = np.linspace(800.0, 2400.0, 161)
        peak = 0.3 * np.exp(-(((wnaxis - 1600.0) / 40.0) ** 2))

        for change in (0.5, 1.5, -4.0, 60.0):
            line = change * np.pi * (wnaxis - 1000.0) / 1200.0 + 0.7
            phase = np.angle(np.exp(1j * (line + peak)))
            for wn1, wn2 in ((1000.0, 2200.0), (2200.0, 1000.0)):
                with self.subTest(change=change, wn1=wn1):
                    shift = spectra.ShiftPhaseToZero(wn1, wn2, dounwrap=True)
                    out = shift.transform(phase, wnaxis)
                    np.testing.assert_allclose(out, peak, atol=1e-9)
                    out = shift.transform(phase[::-1], wnaxis[::-1])
                    np.testing.assert_allclose(out, peak[::-1], atol=1e-9)

                    # by default, only changes smaller than pi are removed
                    out = spectra.ShiftPhaseToZero(wn1, wn2).transform(phase, wnaxis)
                    flat = np.allclose(out, peak, atol=1e-9)
                    self.assertEqual(flat, abs(change) < 1)

    def test_shift_phase_to_zero_unknown_values(self):
        wnaxis = np.linspace(1000.0, 2000.0, 11)
        for dounwrap, change in ((False, 0.5), (True, 4.0)):
            for unknown in (0, 5, 10):  # also at the references
                phase = change * np.pi * (wnaxis - 1000.0) / 1000.0
                phase[unknown] = np.nan
                out = spectra.ShiftPhaseToZero(1000.0, 2000.0, dounwrap).transform(
                    phase, wnaxis
                )
                np.testing.assert_allclose(out, 0 * phase, atol=1e-12)

    def test_shift_phase_to_zero_same_reference(self):
        wnaxis = np.array([500.0, 700.0, 900.0])
        for dounwrap in (False, True):
            with self.assertRaisesRegex(ValueError, "two different"):
                spectra.ShiftPhaseToZero(dounwrap=dounwrap).transform(
                    np.zeros(3), wnaxis
                )

    def test_rotate_phase_wavenumber_scaled_shift(self):
        wnaxis = np.array([500.0, 1000.0, 1500.0])
        spectrum = np.array([0.0, 0.0, 0.0])

        rotated = spectra.RotatePhase(
            degree=90.0,
            wn_ref=1000.0,
            constant_shift=False,
        ).transform(spectrum, wnaxis)

        expected = np.array([np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0])
        np.testing.assert_allclose(rotated, expected, atol=1e-12)

    def test_linear_normalize_phase(self):
        wnaxis = np.array([1000.0, 1500.0, 2000.0])
        # Exactly linear phase; removing the fitted line should return zeros.
        spectrum = np.array([1.0, 1.5, 2.0])

        normalized = spectra.LinearNormalize(
            wavenumber1=1000.0,
            wavenumber2=2000.0,
            datatype=spectra.DataTypes.Phase,
        ).transform(spectrum, wnaxis)

        np.testing.assert_allclose(normalized, np.zeros_like(spectrum), atol=1e-12)

    def test_linear_normalize_amplitude(self):
        wnaxis = np.array([1000.0, 1500.0, 2000.0])
        # Exactly linear amplitude; division by the fitted line should return ones.
        spectrum = np.array([2.0, 3.0, 4.0])

        normalized = spectra.LinearNormalize(
            wavenumber1=1000.0,
            wavenumber2=2000.0,
            datatype=spectra.DataTypes.Amplitude,
        ).transform(spectrum, wnaxis)

        np.testing.assert_allclose(normalized, np.ones_like(spectrum), atol=1e-12)

    def test_linear_normalize_same_reference(self):
        wnaxis = np.array([1000.0, 1500.0, 2000.0])
        spectrum = np.array([1.0, 2.0, 4.0])
        for datatype in (spectra.DataTypes.Phase, spectra.DataTypes.Amplitude):
            for wavenumbers in ((0.0, 1000.0), (1500.0, 1510.0), (3000.0, 4000.0)):
                with self.subTest(datatype=datatype, wavenumbers=wavenumbers):
                    normalize = spectra.LinearNormalize(*wavenumbers, datatype)
                    with self.assertRaisesRegex(ValueError, "two different"):
                        normalize.transform(spectrum, wnaxis)

    def test_cut_transformation(self):
        spectrum = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        wnaxis = np.array([900.0, 1000.0, 1100.0, 1200.0, 1300.0])

        cut_spectrum, cut_wnaxis = spectra.Cut(
            wavenumber1=1000.0,
            wavenumber2=1300.0,
        ).transform(spectrum, wnaxis)

        np.testing.assert_allclose(cut_spectrum, np.array([20.0, 30.0, 40.0, 50.0]))
        np.testing.assert_allclose(
            cut_wnaxis, np.array([1000.0, 1100.0, 1200.0, 1300.0])
        )

    def test_cut_range(self):
        spectrum = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        wnaxis = np.array([900.0, 1000.0, 1100.0, 1200.0, 1300.0])

        for limits, expected in (
            ((0, 5000), [10, 20, 30, 40, 50]),
            ((1000, 1200), [20, 30, 40]),
            ((1200, 1000), [20, 30, 40]),
            ((1040, 1200), [30, 40]),  # 1000 is the closest, but it is outside
            ((3000, 4000), []),
        ):
            with self.subTest(limits=limits):
                cut = spectra.Cut(*limits)
                out, wn = cut.transform(spectrum, wnaxis)
                np.testing.assert_array_equal(out, expected)
                np.testing.assert_array_equal(wn, wnaxis[np.isin(spectrum, expected)])

                # a decreasing axis selects the same points and keeps their order
                out_reversed, wn_reversed = cut.transform(spectrum[::-1], wnaxis[::-1])
                np.testing.assert_array_equal(out_reversed, out[::-1])
                np.testing.assert_array_equal(wn_reversed, wn[::-1])

    def test_cut_unknown_wavenumber(self):
        out, wn = spectra.Cut(1000, 1200).transform(
            [10.0, 20.0, 30.0, 40.0], [1000.0, np.nan, 1200.0, 1300.0]
        )
        np.testing.assert_array_equal(out, [10, 30])
        np.testing.assert_array_equal(wn, [1000, 1200])

    def test_cut_returns_copies(self):
        spectrum, wnaxis = np.arange(3.0), np.arange(3.0)
        out, wn = spectra.Cut(0, 2).transform(spectrum, wnaxis)
        out[:], wn[:] = -1, -1
        np.testing.assert_array_equal(spectrum, [0, 1, 2])
        np.testing.assert_array_equal(wnaxis, [0, 1, 2])

    def test_cut_invalid_shape(self):
        wnaxis = np.arange(5.0)
        for spectrum, wn in (
            (np.ones((2, 1, 5)), wnaxis),
            (np.ones((2, 1, 5)), np.ones((2, 1, 5))),
            (np.ones(4), wnaxis),
        ):
            with self.assertRaises(ValueError):
                spectra.Cut(0, 5).transform(spectrum, wn)

    def test_scale_transformation_phase(self):
        spectrum = np.array([0.0, np.pi / 4.0])

        scaled = spectra.Scale(
            factor=2.0,
            datatype=spectra.DataTypes.Phase,
        ).transform(spectrum)

        np.testing.assert_allclose(scaled, np.array([0.0, np.pi / 2.0]), atol=1e-12)

    def test_scale_transformation_amplitude(self):
        spectrum = np.array([1.0, 2.0, 3.0])

        scaled = spectra.Scale(
            factor=3.0,
            datatype=spectra.DataTypes.Amplitude,
        ).transform(spectrum)

        np.testing.assert_allclose(scaled, np.array([3.0, 6.0, 9.0]), atol=1e-12)

    def test_phase_needs_to_be_real(self):
        wnaxis = np.array([1000.0, 1500.0, 2000.0])
        phase = np.array([0.1, 0.2, 0.3])
        normalize = spectra.NormalizeSpectrum()

        for spectrum in (
            np.exp(1j * phase),
            phase.astype(complex),  # without imaginary parts
        ):
            for transform, args in (
                (spectra.Scale(2.0).transform, (spectrum,)),
                (spectra.RotatePhase(10.0).transform, (spectrum, wnaxis)),
                (spectra.ShiftPhaseToZero().transform, (spectrum, wnaxis)),
                (normalize.transform, (spectrum, phase)),
                (normalize.transform, (phase, spectrum)),
            ):
                with self.assertRaisesRegex(ValueError, "np.angle"):
                    transform(*args)

    def test_complex_data(self):
        spectrum = np.array([1 + 1j, 2 - 1j])
        datatype = spectra.DataTypes.Complex

        out = spectra.Scale(2.0, datatype).transform(spectrum)
        np.testing.assert_allclose(out, 2 * spectrum)

        out = spectra.NormalizeSpectrum(datatype).transform(spectrum, spectrum)
        np.testing.assert_allclose(out, [1, 1])

    def test_rotate_phase_constant_shift(self):
        wnaxis = np.array([1000.0, 2000.0, 3000.0])
        phase = np.array([[0.0, 0.1, 3.0], [np.nan, -3.0, 0.0]])

        # the Rotate Phase preprocessor of orange-spectroscopy uses 2D arrays
        out = spectra.RotatePhase(90.0, constant_shift=True).transform(phase, wnaxis)
        expected = phase + np.pi / 2
        expected[0, 2] -= 2 * np.pi
        np.testing.assert_allclose(out, expected, atol=1e-12)

        out = spectra.RotatePhase(10.0, wn_ref=1000.0).transform(phase, wnaxis)
        expected = phase + np.deg2rad([10, 20, 30])
        expected[0, 2] -= 2 * np.pi
        np.testing.assert_allclose(out, expected, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
