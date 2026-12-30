import os
import unittest

import numpy as np

import pySNOM
from pySNOM import readers
from pySNOM.images import (
    GwyImage,
    Image,
    LineLevel,
    BackgroundPolyFit,
    MaskedBackgroundPolyFit,
    SimpleNormalize,
    DataTypes,
    AlignImageStack,
    RemoveSpikes,
    ValueFillIn,
    ScarRemoval,
    mask_from_datacondition,
    dict_from_imagestack,
    type_from_channelname,
    Measurement,
)


class TestMeasurement(unittest.TestCase):
    def test_mode(self):
        measurement = Measurement({}, mode="PTE")
        self.assertEqual(measurement.mode.name, "PTE")
        with self.assertRaisesRegex(ValueError, "'XYZ' is not a measurement mode.*AFM"):
            measurement.mode = "XYZ"
        self.assertEqual(measurement.mode.name, "PTE")  # the valid one is kept
        with self.assertRaises(ValueError):
            Measurement({}, mode="XYZ")

    def test_unknown_scan(self):
        with self.assertRaisesRegex(ValueError, "'XYZ' is not a known image scan.*AFM"):
            Measurement({}, info={"Scan": "XYZ"})

    def test_image_from_channel(self):
        path = os.path.join(pySNOM.__path__[0], "datasets/testPsHetData.gwy")
        field = readers.GwyReader(path).read()["O3A raw"]
        data = {"O3A raw": field, "O2P raw": field, "Z raw": field}

        for kwargs in ({"mode": "PsHet"}, {"info": {"Scan": "2D (PsHet)"}}):
            measurement = Measurement(data, filename=path, **kwargs)
            for name, channeltype, order, datatype in (
                ("O3A raw", "Optical", 3, "Amplitude"),
                ("O2P raw", "Optical", 2, "Phase"),
                ("Z raw", "None", 0, "Topography"),
            ):
                with self.subTest(name=name, kwargs=kwargs):
                    image = measurement.image_from_channel(name)
                    np.testing.assert_array_equal(image.data, field.data)
                    self.assertEqual((image.xreal, image.yreal), (field.xreal, field.yreal))
                    self.assertEqual((image.filename, image.channel), (path, name))
                    self.assertEqual(image.mode, measurement.mode)
                    self.assertEqual(image.mode.name, "PsHet")
                    self.assertEqual(image.info, measurement.info)
                    self.assertEqual(image.channeltype.name, channeltype)
                    self.assertEqual((image.order, image.datatype.name), (order, datatype))


class TestImage(unittest.TestCase):
    def setUp(self):
        path = os.path.join(pySNOM.__path__[0], "datasets/testPsHetData.gwy")
        self.field = readers.GwyReader(path).read()["O3A raw"]

    def images(self, **kwargs):
        yield Image(self.field.data, **kwargs)
        yield GwyImage(self.field, **kwargs)

    def test_labels_from_channelname(self):
        for name, order, datatype in (
            ("O3A raw", 3, DataTypes.Amplitude),
            ("O2P raw", 2, DataTypes.Phase),
            ("M1A raw", 1, DataTypes.Amplitude),
            ("Z raw", 0, DataTypes.Topography),
        ):
            for image in self.images(channelname=name):
                with self.subTest(name=name, image=type(image).__name__):
                    self.assertEqual((image.order, image.datatype), (order, datatype))

        for image in self.images():
            self.assertEqual(image.channel, "Z raw")
            self.assertEqual((image.order, image.datatype), (0, DataTypes.Topography))

    def test_type_from_channelname(self):
        for name, expected in (
            ("O2A", ("Optical", 2, "Amplitude")),
            ("R-O3P raw", ("Optical", 3, "Phase")),
            ("M1A raw", ("Mechanical", 1, "Amplitude")),
            ("M0P", ("Mechanical", 0, "Phase")),
            ("Z C", ("None", 0, "Topography")),
            ("Z raw", ("None", 0, "Topography")),
        ):
            with self.subTest(name=name):
                channeltype, order, datatype = type_from_channelname(name)
                self.assertEqual((channeltype.name, order, datatype.name), expected)

        for name in ("Data", "Wavenumber", "O2", "OA", "O10A", ""):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, f"'{name}' is not known"):
                    type_from_channelname(name)

    def test_given_labels(self):
        for image in self.images(channelname="O3A raw", order=0):
            self.assertEqual((image.order, image.datatype), (0, DataTypes.Amplitude))
        for image in self.images(channelname="O3A raw", datatype=DataTypes.Phase):
            self.assertEqual((image.order, image.datatype), (3, DataTypes.Phase))


class TestLineLevel(unittest.TestCase):
    def test_median(self):
        d = np.arange(12).reshape(3, -1)[:, [0, 1, 3]]
        l = LineLevel(method="median", datatype=DataTypes.Phase)
        out = l.transform(d)
        np.testing.assert_almost_equal(
            out, [[-1.0, 0.0, 2.0], [-1.0, 0.0, 2.0], [-1.0, 0.0, 2.0]]
        )
        l = LineLevel(method="median", datatype=DataTypes.Amplitude)
        out = l.transform(d)
        np.testing.assert_almost_equal(
            out, [[0.0, 1.0, 3.0], [0.8, 1.0, 1.4], [0.8888889, 1.0, 1.2222222]]
        )

    def test_mean(self):
        d = np.arange(12).reshape(3, -1)[:, [0, 1, 3]]
        l = LineLevel(method="mean", datatype=DataTypes.Phase)
        out = l.transform(d)
        np.testing.assert_almost_equal(
            out,
            [
                [-1.3333333, -0.3333333, 1.6666667],
                [-1.3333333, -0.3333333, 1.6666667],
                [-1.3333333, -0.3333333, 1.6666667],
            ],
        )
        l = LineLevel(method="mean", datatype=DataTypes.Amplitude)
        out = l.transform(d)
        np.testing.assert_almost_equal(
            out,
            [
                [0.0, 0.75, 2.25],
                [0.75, 0.9375, 1.3125],
                [0.8571429, 0.9642857, 1.1785714],
            ],
        )

    def test_difference(self):
        d = np.arange(12).reshape(3, -1)[:, [0, 1, 3]]
        l = LineLevel(method="difference", datatype=DataTypes.Phase)
        out = l.transform(d)
        np.testing.assert_almost_equal(
            out, [[0.0, 1.0, 3.0], [0.0, 1.0, 3.0], [0.0, 1.0, 3.0]]
        )
        l = LineLevel(method="difference", datatype=DataTypes.Amplitude)
        out = l.transform(d)
        np.testing.assert_almost_equal(
            out, [[0.0, 1.0, 3.0], [0.8, 1.0, 1.4], [0.88888889, 1.0, 1.22222222]]
        )

    def test_masking_mean(self):
        d = np.zeros([8, 10])
        d[2:6, 3:7] = 1
        mask = np.ones([8, 10])
        mask[2:6, 3:7] = np.nan

        l = LineLevel(method="mean", datatype=DataTypes.Phase)

        out = l.transform(d)
        np.testing.assert_almost_equal(out[5, 0], -0.4)
        out = l.transform(d, mask=mask)
        np.testing.assert_almost_equal(out[5, 0], 0.0)

    def test_masking_median(self):
        d = np.zeros([8, 10])
        d[2:6, 2:9] = 1
        mask = np.ones([8, 10])
        mask[2:6, 2:9] = np.nan

        l = LineLevel(method="median", datatype=DataTypes.Phase)

        out = l.transform(d)
        np.testing.assert_almost_equal(out[5, 0], -1.0)
        out = l.transform(d, mask=mask)
        np.testing.assert_almost_equal(out[5, 0], 0.0)

    def test_difference_masking(self):
        d = np.zeros([8, 10])
        d[2:6, 2:9] = 1
        mask = np.ones([8, 10])
        mask[2:6, 2:9] = np.nan

        l = LineLevel(method="difference", datatype=DataTypes.Phase)
        out = l.transform(d)
        np.testing.assert_almost_equal(out[5, 0], -1.0)
        np.testing.assert_almost_equal(out[1, 0], 0.0)
        np.testing.assert_almost_equal(out[5, 2], 0.0)


class TestBackgroundPolyFit(unittest.TestCase):
    def test_withmask(self):
        d = np.ones([10, 10])
        d[4:8, 4:8] = 10
        mask = np.ones([10, 10])
        mask[4:8, 4:8] = np.nan

        t = MaskedBackgroundPolyFit(xorder=1, yorder=1, datatype=DataTypes.Phase)
        out = t.transform(d, mask=mask)
        np.testing.assert_almost_equal(out[0, 0], 0.0)
        np.testing.assert_almost_equal(out[9, 9], 0.0)

        t = MaskedBackgroundPolyFit(xorder=1, yorder=1, datatype=DataTypes.Amplitude)
        out = t.transform(d, mask=mask)
        np.testing.assert_almost_equal(out[0, 0], 1.0)
        np.testing.assert_almost_equal(out[9, 9], 1.0)

    def test_withoutmask(self):
        d = np.ones([10, 10])
        d[4:8, 4:8] = 10
        mask = np.ones([10, 10])
        mask[4:8, 4:8] = np.nan

        t = MaskedBackgroundPolyFit(xorder=1, yorder=1, datatype=DataTypes.Phase)
        out = t.transform(d)
        np.testing.assert_almost_equal(out[0, 0], -0.2975206611570238)
        np.testing.assert_almost_equal(out[9, 9], -3.439338842975202)

        t = MaskedBackgroundPolyFit(xorder=1, yorder=1, datatype=DataTypes.Amplitude)
        out = t.transform(d)
        np.testing.assert_almost_equal(out[0, 0], 0.7707006369426758)
        np.testing.assert_almost_equal(out[9, 9], 0.22525876833718098)

    def test_old_version(self):
        d = np.ones([10, 10])
        d[4:8, 4:8] = 10
        mask = np.ones([10, 10])
        mask[4:8, 4:8] = np.nan

        t = BackgroundPolyFit(xorder=1, yorder=1, datatype=DataTypes.Phase)
        out, _ = t.transform(d)
        np.testing.assert_almost_equal(out[0, 0], -0.2975206611570238)
        np.testing.assert_almost_equal(out[9, 9], -3.439338842975202)

        t = BackgroundPolyFit(xorder=1, yorder=1, datatype=DataTypes.Amplitude)
        out, _ = t.transform(d)
        np.testing.assert_almost_equal(out[0, 0], 0.7707006369426758)
        np.testing.assert_almost_equal(out[9, 9], 0.22525876833718098)


class TestScarRemoval(unittest.TestCase):
    def test_scarremove(self):
        data = np.tile(np.linspace(0, 0.5, 6), (5, 1)).T
        data[3, 1:-1] = 0.9
        t = ScarRemoval(threshold=0.5)
        out = t.transform(data)

        np.testing.assert_almost_equal(out[3, 2], 0.30000000000000004)
        np.testing.assert_almost_equal(data[3, 2], 0.9)


class TestHelperFunction(unittest.TestCase):
    def test_mask_from_condition(self):
        d = np.ones([2, 2])
        d[0, 0] = 0
        out = mask_from_datacondition(d < 1)

        np.testing.assert_equal(out[0, 0], np.nan)


class TestSimpleNormalize(unittest.TestCase):
    def test_median(self):
        d = np.zeros([8, 10])
        d[2:9, 1:9] = 1
        mask = np.ones([8, 10])
        mask[2:9, 1:9] = np.nan

        l = SimpleNormalize(method="median", datatype=DataTypes.Phase)

        out = l.transform(d)
        np.testing.assert_almost_equal(out[0, 0], -1.0)
        out = l.transform(d, mask=mask)
        np.testing.assert_almost_equal(out[0, 0], 0.0)

    def test_mean(self):
        d = np.zeros([8, 10])
        d[2:9, 1:9] = 1
        mask = np.ones([8, 10])
        mask[2:9, 1:9] = np.nan

        l = SimpleNormalize(method="mean", datatype=DataTypes.Phase)

        out = l.transform(d)
        np.testing.assert_almost_equal(out[0, 0], -0.6)
        out = l.transform(d, mask=mask)
        np.testing.assert_almost_equal(out[0, 0], 0.0)

    def test_min(self):
        d = np.asarray([1.0, 2.0, 3.0])
        mask = np.asarray([np.nan, 1, 1])

        l = SimpleNormalize(method="min", datatype=DataTypes.Phase)

        out = l.transform(d)
        np.testing.assert_almost_equal(out, [0.0, 1.0, 2.0])
        out = l.transform(d, mask=mask)
        np.testing.assert_almost_equal(out, [-1.0, 0.0, 1.0])

class TestFillIn(unittest.TestCase):
    def test_value_fillin(self):
        d = np.ones([9, 9])
        mask = np.random.rand(9,9)
        mask[4,4] = np.nan

        l = ValueFillIn(mask=mask,value=np.inf)

        out = l.transform(d)
        np.testing.assert_equal(out[4,4],np.inf)
        
class TestRemoveSpikes(unittest.TestCase):
    def test_remove_laplace(self):
        d = np.ones([9, 9])
        d[4, 4] = 0.8

        l = RemoveSpikes(threshold=0.9,method='laplace')

        out = l.transform(d)
        np.testing.assert_almost_equal(out[4,4],1.0)

    def test_remove_higher_laplace(self):
        d = np.ones([9, 9])
        d[4, 4] = 1.2

        l = RemoveSpikes(threshold=1.1,method='laplace',higher=True)

        out = l.transform(d)
        np.testing.assert_almost_equal(out[4,4],1.0)

    def test_remove_manual(self):
        d = np.ones([9, 9])
        d[4, 4] = 0.8

        l = RemoveSpikes(threshold=0.9,method='manual',value=1.11111)

        out = l.transform(d)
        np.testing.assert_almost_equal(out[4,4],1.11111)

    def test_remove_median(self):
        d = np.ones([9, 9])
        d[4, 4] = 0.8

        l = RemoveSpikes(threshold=0.9,method='median')

        out = l.transform(d)
        np.testing.assert_almost_equal(out[4,4],1.0)

    def test_remove_nan(self):
        d = np.ones([9, 9])
        d[4, 4] = 0.8

        l = RemoveSpikes(threshold=0.9,method='asdfsdfhdfg')

        out = l.transform(d)
        np.testing.assert_almost_equal(out[4,4],np.nan)


class TestAlignImageStack(unittest.TestCase):
    def test_stackalignment(self):
        image1 = np.zeros((50, 100))
        image2 = np.zeros((50, 100))
        image1[10:40, 10:40] = 1
        image2[20:50, 20:50] = 1

        aligner = AlignImageStack(ref_index=0,upsample_factor=1)
        shifts = aligner.calculate([image1, image2])
        aligned_stack = aligner.transform(images=[image1, image2],shifts=shifts)

        np.testing.assert_equal(shifts[1], np.asarray([-10.0, -10.0]))
        np.testing.assert_array_equal(np.round(aligned_stack[0]), np.round(aligned_stack[1]))


class TestHelperFunctions(unittest.TestCase):
    def test_dictfromimagestack(self):
        stack = [np.zeros((50, 100)), np.zeros((50, 100))]

        out, outparams = dict_from_imagestack(stack, "O2A")

        self.assertEqual(outparams["PixelArea"], [50, 100, 2])
        self.assertTrue("M" in list(out.keys()))


if __name__ == "__main__":
    unittest.main()
