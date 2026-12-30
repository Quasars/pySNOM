import numpy as np
import copy
import re
from enum import Enum
from pySNOM.defaults import Defaults

from skimage.transform import warp
from skimage.registration import optical_flow_tvl1, phase_cross_correlation
from scipy.ndimage import fourier_shift
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.ndimage import generic_filter
from scipy.ndimage import shift

MeasurementModes = Enum(
    "MeasurementModes",
    ["None", "AFM", "PsHet", "WLI", "PTE", "TappingAFMIR", "ContactAFM"],
)
# Data and channel types are shared with the spectra and interferograms modules: members
# of separately defined enums are never equal, even if they have the same name.
DataTypes = Enum("DataTypes", ["Amplitude", "Phase", "Topography", "Complex"])
ChannelTypes = Enum("ChannelTypes", ["None", "Optical", "Mechanical"])


def _lookup(options, name, description):
    """Return the option called `name` from a dictionary, or raise a ValueError."""
    try:
        return options[name]
    except KeyError:
        names = ", ".join(options)
        raise ValueError(
            f"{name!r} is not a {description}, use one of: {names}."
        ) from None


# Full measurement data containing all the measurement channels
class Measurement:
    def __init__(self, data, filename=None, info=None, mode="None"):
        self.filename = filename
        self.mode = mode
        self._data = data
        self.info = info

    @property
    def mode(self):
        """Property - measurement mode (Enum)"""
        return self._mode

    @mode.setter
    def mode(self, value: str):
        self._mode = _lookup(MeasurementModes.__members__, value, "measurement mode")

    @property
    def data(self):
        """Property - data (dict with GwyDataFields)"""
        return self._data

    @property
    def info(self):
        """Property - info (dictionary)"""
        return self._info

    @info.setter
    def info(self, info):
        self._info = info
        if not info == None:
            m = self._info["Scan"]
            self.mode = _lookup(Defaults().image_mode_defs, m, "known image scan")

    # METHODS --------------------------------------------------------------------------------------
    def extract_channel(self, channelname: str):
        """Returns a single data channel as GwyDataField"""
        channel = self.data[channelname]
        return channel

    def image_from_channel(self, channelname: str):
        """Returns a single Image object with the requred channeldata"""
        channeldata = self.extract_channel(channelname)
        singleimage = GwyImage(
            channeldata,
            filename=self.filename,
            mode=self.mode.name,
            channelname=channelname,
            info=self.info,
        )

        return singleimage


# Single image from a single data channel
class Image(Measurement):
    def __init__(
        self,
        data,
        filename=None,
        mode="AFM",
        channelname="Z raw",
        order=None,
        datatype=None,
        info=None,
    ):
        super().__init__(data, filename, info=info, mode=mode)
        # Describing channel and datatype
        self.channel = channelname  # Full channel name, also sets the order and datatype
        if order is not None:
            self.order = int(order)  # Order, nth
        if datatype is not None:
            self.datatype = datatype  # Amplitude, Phase, Topography - Enum DataTypes

        self.data = data
        self.xoff = 0
        self.yoff = 0
        self.xreal = 1
        self.yreal = 1

    @property
    def data(self):
        """Property - data (numpy array)"""
        # Set the data
        return self._data

    @data.setter
    def data(self, new_data):
        """Setter for data (optional if you want data to be modifiable later)"""
        self._data = new_data
        self.xres, self.yres = np.shape(new_data)

    @property
    def channel(self):
        """Property - channel (string)"""
        return self._channel

    @channel.setter
    def channel(self, value):
        self.channeltype, self.order, self.datatype = type_from_channelname(value)
        self._channel = value


class GwyImage(Image):
    def __init__(
        self,
        data,
        filename=None,
        mode="AFM",
        channelname="Z raw",
        order=None,
        datatype=None,
        info=None,
    ):
        super().__init__(
            data,
            filename=filename,
            mode=mode,
            channelname=channelname,
            order=order,
            datatype=datatype,
            info=info,
        )

        self.data = data
        self.xoff = data.xoff
        self.yoff = data.yoff
        self.xreal = data.xreal
        self.yreal = data.yreal

    @property
    def data(self):
        """Property - data (numpy array)"""
        # Set the data
        return self._data

    @data.setter
    def data(self, value):
        self._data = np.asarray(value.data if hasattr(value, "data") else value)
        self.xres, self.yres = np.shape(self._data)
        if self._data is None:
            raise ValueError(
                "The provided data object does not contain 'data' attribute"
            )


def type_from_channelname(channelname):
    channel_strings = [r"M\dA", r"M\dP", r"O\dA", r"O\dP", "Z C", "Z raw"]
    channel_name = None
    for pattern in channel_strings:
        if re.search(pattern, channelname) is not None:
            channel_name = re.search(pattern, channelname)[0]
    if channel_name is None:
        raise ValueError(
            f"The type of channel {channelname!r} is not known: its name needs to "
            "contain, for example, O2A, M1P, Z C or Z raw."
        )

    if channel_name[0] == "O":
        channeltype = ChannelTypes["Optical"]
    elif "M" in channel_name:
        channeltype = ChannelTypes["Mechanical"]
    else:
        channeltype = ChannelTypes["None"]

    if "Z" in channel_name:
        order = 0
    else:
        order = int(channel_name[1])

    if channel_name[2] == "A":
        datatype = DataTypes["Amplitude"]
    elif "Z" in channel_name:
        datatype = DataTypes["Topography"]
    else:
        datatype = DataTypes["Phase"]

    return channeltype, order, datatype


class Transformation:
    def transform(self, data):
        raise NotImplementedError()


class MaskedTransformation(Transformation):
    def calculate(self, data, mask=None):
        raise NotImplementedError()

    def correct(self, data, correction):
        """Applies the calculated corrections to the data"""
        if self.datatype == DataTypes.Amplitude:
            return data / correction
        else:
            return data - correction

    def transform(self, data, mask=None):
        """Calculates and applies the corrections to the data taking into account the mask if given"""
        correction = self.calculate(data, mask=mask)
        return self.correct(data, correction)


class LineLevel(MaskedTransformation):
    def __init__(self, method="median", datatype=DataTypes.Phase):
        self.method = method
        self.datatype = datatype

    def calculate(self, data, mask=None):
        if mask is not None:
            data = mask * data

        if self.method == "median":
            norm = np.nanmedian(data, axis=1, keepdims=True)
        elif self.method == "mean":
            norm = np.nanmean(data, axis=1, keepdims=True)
        elif self.method == "difference":
            if self.datatype == DataTypes.Amplitude:
                diff = data[1:] / data[:-1]
                diff = np.insert(diff, 0, 1, axis=0)
                norm = np.nancumprod(np.nanmedian(diff, axis=1))
            else:
                diff = data[1:] - data[:-1]
                diff = np.insert(diff, 0, 0, axis=0)
                norm = np.nancumsum(np.nanmedian(diff, axis=1))
            norm = np.tile(norm, (data.shape[1], 1)).T

        else:
            if self.datatype == DataTypes.Amplitude:
                norm = 1
            else:
                norm = 0

        return norm


class RotatePhase(Transformation):
    def __init__(self, degree=0.0):
        self.degree = degree

    def transform(self, data):
        # Construct complex dataset
        complexdata = np.exp(data * complex(1j))
        # Rotate and extract phase
        return np.angle(complexdata * np.exp(np.deg2rad(self.degree) * complex(1j)))


class SelfReference(Transformation):
    def __init__(self, referencedata=1, datatype=DataTypes.Phase):
        self.datatype = datatype
        self.referencedata = referencedata

    def transform(self, data):
        if self.datatype == DataTypes.Amplitude:
            return data / self.referencedata
        elif self.datatype == DataTypes.Phase:
            return data - self.referencedata
        else:
            raise RuntimeError(
                "Self-referencing makes only sense for amplitude or phase data"
            )


class SimpleNormalize(MaskedTransformation):
    def __init__(self, method="median", value=1.0, datatype=DataTypes.Phase):
        self.method = method
        self.value = value
        self.datatype = datatype

    def calculate(self, data, mask=None):
        """Calculates and returns the image corrections using mask (if given) without applying it to the data"""
        if mask is not None:
            data = mask * data

        if self.method == "median":
            norm = np.nanmedian(data)
        elif self.method == "mean":
            norm = np.nanmean(data)
        elif self.method == "manual":
            norm = self.value
        elif self.method == "min":
            norm = np.nanmin(data)

        return norm


class BackgroundPolyFit(Transformation):
    def __init__(self, xorder=1, yorder=1, datatype=DataTypes.Phase):
        self.xorder = int(xorder)
        self.yorder = int(yorder)
        self.datatype = datatype

    def calculate(self, data):
        """Calculates and returns the fitted polynomial background using mask (if given) without applying it to the data"""

        Z = copy.deepcopy(data)
        x = list(range(0, Z.shape[1]))
        y = list(range(0, Z.shape[0]))
        X, Y = np.meshgrid(x, y)
        x, y = X.ravel(), Y.ravel()
        b = Z.ravel()
        notnanidxs = np.argwhere(~np.isnan(b))
        b = np.ravel(b[notnanidxs])
        x = np.ravel(x[notnanidxs])
        y = np.ravel(y[notnanidxs])

        def get_basis(x, y, max_order_x=1, max_order_y=1):
            """Return the fit basis polynomials: 1, x, x^2, ..., xy, x^2y, ... etc."""
            basis = []
            for i in range(max_order_y + 1):
                # for j in range(max_order_x - i +1):
                for j in range(max_order_x + 1):
                    basis.append(x**j * y**i)
            return basis

        try:
            basis = get_basis(x, y, self.xorder, self.yorder)
            A = np.vstack(basis).T
            c, r, rank, s = np.linalg.lstsq(A, b, rcond=None)

            background = np.sum(
                c[:, None, None]
                * np.array(get_basis(X, Y, self.xorder, self.yorder)).reshape(
                    len(basis), *X.shape
                ),
                axis=0,
            )

        except ValueError:
            background = np.ones(np.shape(data))
            print("X and Y order must be integer!")

        return background

    def transform(self, data):
        """Calculates and applies the corrections to the data taking into account the mask if given"""
        background = self.calculate(data)

        if self.datatype == DataTypes["Amplitude"]:
            return data / background, background
        else:
            return data - background, background


class MaskedBackgroundPolyFit(BackgroundPolyFit, MaskedTransformation):
    def __init__(self, xorder=1, yorder=1, datatype=DataTypes.Phase):
        self.xorder = int(xorder)
        self.yorder = int(yorder)
        self.datatype = datatype

    def calculate(self, data, mask=None):
        """Calculates and returns the fitted polynomial background using mask (if given) without applying it to the data"""
        if mask is not None:
            data = mask * data

        return BackgroundPolyFit.calculate(self, data)

    def transform(self, data, mask=None):
        return MaskedTransformation.transform(self, data, mask=mask)

class LaplaceFillIn(Transformation):
    """
        Fill in missing (masked) regions of data using inward 
        interpolation via Laplace's equation. Handles edge and corner cases.
        Original NATLAB code: https://github.com/EvanCzako/image-spike-removal/blob/master/remove_spikes.m
        """
    
    def __init__(self, mask):  
        self.mask = mask
        
    def transform(self,data):
        """
        Parameters:
        - data (2D np.ndarray): Input data.
        - mask (2D np.ndarray): Boolean mask where True indicates missing values to fill.
        
        Returns:
        - filled (2D np.ndarray): Image with missing values filled.
        """

        M, N = data.shape
        num_pixels = M * N

        # Flattened indices
        u = np.flatnonzero(self.mask)      # masked (unknown) pixels
        w = np.flatnonzero(~self.mask)     # known pixels

        # Neighbor index offsets
        u_north = u - 1
        u_north = np.where(u % M != 0, u_north, 0)  # Wrap prevention for top row
        u_east = u + M
        u_east = np.where(u_east < num_pixels, u_east, 0)
        u_south = u + 1
        u_south = np.where((u + 1) % M != 0, u_south, 0)
        u_west = u - M
        u_west = np.where(u_west >= 0, u_west, 0)

        a = np.stack([u_north, u_east, u_south, u_west], axis=1)
        b = (a > 0).astype(float)
        sum_b = b.sum(axis=1, keepdims=True)
        c = -b / np.maximum(sum_b, 1e-12)

        # Sparse matrix entries
        row_inds = np.concatenate([u, u, u, u, u])
        col_inds = np.concatenate([u, u_north, u_east, u_south, u_west])
        data_vals = np.concatenate([
            np.ones(len(u)),
            c[:, 0], c[:, 1], c[:, 2], c[:, 3]
        ])

        # Remove invalid entries
        valid = (col_inds >= 0) & (col_inds < num_pixels)
        row_inds = row_inds[valid]
        col_inds = col_inds[valid]
        data_vals = data_vals[valid]

        # Include identity rows for known pixels
        row_inds = np.concatenate([row_inds, w])
        col_inds = np.concatenate([col_inds, w])
        data_vals = np.concatenate([data_vals, np.ones(len(w))])

        # Build sparse matrix
        A = coo_matrix((data_vals, (row_inds, col_inds)), shape=(num_pixels, num_pixels)).tocsr()

        # Build RHS vector
        b_vec = data.flatten()
        b_vec[self.mask.flatten()] = 0

        # Solve linear system
        x = spsolve(A, b_vec)
        filled = x.reshape(data.shape)

        return filled
    
class ValueFillIn(Transformation):
    def __init__(self, mask, value):
        self.value = value
        self.mask = mask

    def transform(self, data):
        data[np.isnan(self.mask)] = self.value
        
        return data

class RemoveSpikes(Transformation):
    def __init__(self, threshold=0.8, absolute_threshold=False, method='laplace', higher=False, value = 1.0):
        self.threshold = threshold
        self.method = method
        self.higher = higher
        self.value = value
        self.absolute_threshold = absolute_threshold
        
    def transform(self, data):
        if not self.absolute_threshold:
            norm_data = data/np.nanmedian(data)
        else:
            norm_data = data

        if self.higher:
            spike_mask = mask_from_datacondition(norm_data > self.threshold)
        else:
            spike_mask = mask_from_datacondition(norm_data < self.threshold)
    
        # Use previously defined fill_region to fill spikes
        if self.method == "laplace":
            data = LaplaceFillIn(np.isnan(spike_mask)).transform(data)
        elif self.method == "median":
            data = ValueFillIn(spike_mask,np.nanmedian(data)).transform(data)
        elif self.method == "manual":
            data = ValueFillIn(spike_mask,self.value).transform(data)
        else:
            data = spike_mask*data

        return data


class ScarRemoval(Transformation):
    def __init__(self, threshold=0.5, flip=False, datatype=DataTypes.Phase):
        self.threshold = threshold
        self.flip = flip
        self.datatype = datatype

    def transform(self, data):
        d = copy.deepcopy(data)
        in_data = copy.deepcopy(data)
        if self.flip:
            d = d.T
            in_data = in_data.T

        for i in range(1, in_data.shape[0] - 1):
            b = in_data[i - 1, :]
            c = in_data[i, :]
            a = in_data[i + 1, :]
            scarmask = np.abs(b - a) < self.threshold * (np.abs(c - a))
            d[i, scarmask] = (b[scarmask] + a[scarmask]) / 2

        if self.flip:
            d = d.T
        return d


# TODO: Helper functions to create masks or turn other types of masks into 1/Nan mask
def mask_from_booleans(bool_mask, bad_values=False):
    """Turn a boolean array to an array conatining nans and ones"""
    mshape = np.shape(bool_mask)
    return np.where(bool_mask == bad_values, np.nan * np.ones(mshape), np.ones(mshape))


def mask_from_datacondition(condition):
    mshape = np.shape(condition)
    return np.where(condition, np.nan * np.ones(mshape), np.ones(mshape))


class CalculateOpticalFlow(Transformation):
    """Calculates the pixel coordiate drifts between reference and template image"""

    def __init__(self, image_ref):
        self.image_ref = image_ref

    def transform(self, image):
        v, u = optical_flow_tvl1(
            self.image_ref / np.nanmax(self.image_ref), image / np.nanmax(image)
        )
        return v, u


class WrapImage(Transformation):
    """Applies the pixel-by-pixel drift correction calculated by OpticalFlow"""

    def __init__(self, v, u):
        self.v = v
        self.u = u

    def transform(self, image):
        nr, nc = image.shape
        row_coords, col_coords = np.meshgrid(
            np.arange(nr), np.arange(nc), indexing="ij"
        )
        return warp(
            image, np.array([row_coords + self.v, col_coords + self.u]), mode="edge"
        )


class CalculateXCorrDrift(Transformation):
    """Calculates the drift between reference and template image"""

    def __init__(self, image_ref, upsample_factor=100, **kwargs):
        self.image_ref = image_ref
        self.upsample_factor = upsample_factor
        self.kwargs = kwargs

    def transform(self, image):
        shift, _, _ = phase_cross_correlation(
            self.image_ref, image, upsample_factor=self.upsample_factor, **self.kwargs
        )
        return shift


class CorrectImageDrift(Transformation):
    """Rearranges image pixels to correct image shift calculated by cross-correlation"""

    def __init__(self, shift):
        self.shift = shift

    def transform(self, image):
        offset_phase = fourier_shift(np.fft.fftn(image), self.shift)
        offset_phase = np.fft.ifftn(offset_phase)
        return offset_phase.real


class AlignImageStack(Transformation):
    """Align a stack of images by estimating and correcting relative drift.

    This transformation estimates pairwise shifts between a reference image
    and subsequent images in a stack, then applies those shifts to produce
    an aligned image stack cropped to the common overlapping region.

    Parameters
    ----------
    upsample_factor : int, optional
        Upsampling factor used in the subpixel drift estimation, controlling
        the precision of the cross-correlation-based shift calculation.
        Higher values yield more precise but slower computations.

    Attributes
    ----------
    upsample_factor : int
        The upsampling factor used when computing image drift.

    Methods
    -------
    calculate(images)
        Estimate the drift between a reference image and the remaining images
        in the stack, returning a list of (x, y) shift vectors.
    transform(images, shifts)
        Apply the given shifts to the image stack, correct for drift, and
        crop to the common cross-section.
    """

    def __init__(self, ref_index=0, upsample_factor=100):
        self.ref_index = ref_index
        self.upsample_factor = upsample_factor

    def calculate(self, images):
        """
        Estimate drift vectors for a stack of images.

        The first image in `images` is used as the reference. Drift for each
        subsequent image is computed via cross-correlation against this
        reference, returning the corresponding (x, y) shifts.

        Parameters
        ----------
        images : sequence of array_like
            Sequence of 2D images to be aligned. The first image serves as
            the reference for drift estimation.

        Returns
        -------
        list of tuple or None
            List of (x, y) shift vectors for each image after the first,
            where each tuple represents the drift relative to the reference
            image. Returns ``None`` if fewer than two images are provided.
        """

        shifts = []
        if len(images) > 1:
            xcorr = CalculateXCorrDrift(
                images[self.ref_index], upsample_factor=self.upsample_factor
            )
            for i in range(len(images)):
                if i != self.ref_index:
                    shifts.append(xcorr.transform(images[i]))
                else:
                    shifts.append((0, 0))

            return shifts
        else:
            return None

    def transform(self, images, shifts):
        """
        Apply drift correction and crop to common overlap.

        Each image after the first is shifted according to the corresponding
        drift vector in `shifts`, while the first image is kept unchanged.
        After correction, all images are cropped to their common overlapping
        cross-section.

        Parameters
        ----------
        images : sequence of array_like
            Sequence of 2D images to be aligned, ordered consistently with
            the `shifts` list.
        shifts : sequence of tuple
            Sequence of (x, y) drift vectors as returned by `calculate`,
            where each element corresponds to the image at the same index
            after the first.

        Returns
        -------
        numpy.ndarray
            Array containing the aligned and cropped image stack, with shape
            (N, H_out, W_out), where N is the number of images and
            ``H_out``, ``W_out`` are the dimensions of the common
            overlapping region.
        """

        aligned_stack = np.zeros(
            (len(images),) + images[0].shape, dtype=images[0].dtype
        )
        for k in range(len(images)):
            aligned_stack[k] = shift_fill(images[k], shifts[k], fill=0)

        aligned_stack = cut_cross_section(aligned_stack, shifts)

        return aligned_stack


def cut_cross_section(image_stack, shifts):
    """
    Crop a stack of shifted images to their common overlapping cross-section.

    This function takes an image stack (e.g., a list or array of 2D images) and
    a corresponding list of shift vectors applied to each image. It computes
    the minimal rectangular region (cross-section) that is common to all shifted
    images and returns the cropped stack.

    Parameters
    ----------
    image_stack : array_like
        A sequence or NumPy array of shape (N, H, W), where N is the number
        of images, and H and W are the image height and width, respectively.
    shifts : array_like
        A sequence of (x, y) shift vectors of shape (N, 2), specifying
        the pixel displacements applied to each corresponding image.

    Returns
    -------
    numpy.ndarray
        A NumPy array of the cropped image stack containing only the
        overlapping region across all shifted images. The shape of the
        returned array is (N, H', W'), where H' and W' correspond to
        the dimensions of the common cross-section.

    Notes
    -----
    - This assumes that the shifts are given in pixel units for the x
      (horizontal) and y (vertical) directions.
    - The function ensures that all images are trimmed to the same region
      to maintain alignment across the stack.
    """

    # Calculate the cross-section of all shifted images
    xmin, ymin = np.array(shifts)[:, 1].min(), np.array(shifts)[:, 0].min()
    xmax, ymax = np.array(shifts)[:, 1].max(), np.array(shifts)[:, 0].max()
    xmin, xmax = int(round(xmin)), int(round(xmax))
    ymin, ymax = int(round(ymin)), int(round(ymax))

    # Cut the images to the common cross-section
    shape = np.array(image_stack).shape
    print(shape)
    slicex = slice(max(xmax, 0), min(shape[2], shape[2] + xmin))
    slicey = slice(max(ymax, 0), min(shape[1], shape[1] + ymin))
    print(slicey, slicex)

    return np.array(image_stack)[:, slicey, slicex]


def shift_fill(img, sh, fill=np.nan):
    """Shift and fill invalid positions"""
    aligned = shift(img, sh, mode="nearest")

    (u, v) = img.shape

    shifty = int(round(sh[0]))
    aligned[: max(0, shifty), :] = fill
    aligned[min(u, u + shifty) :, :] = fill

    shiftx = int(round(sh[1]))
    aligned[:, : max(0, shiftx)] = fill
    aligned[:, min(v, v + shiftx) :] = fill

    return aligned


################################################################################################


def sort_image_stack(images, wns):
    """Sort the image stack based on the wavenumber list"""

    idxs = np.argsort(np.asarray(wns))
    images = [images[i] for i in idxs]
    wns = [wns[i] for i in idxs]

    return images, wns


def create_nparray_stack(measlist):
    """Creates a numpy array stack from a list of measurements, organized as [ rows, columns, wavelengths ] (compatible with quasar io utils)"""

    stack = np.zeros(
        (np.shape(measlist[0])[0], np.shape(measlist[0])[1], len(measlist))
    )

    for i, meas in enumerate(measlist):
        stack[:, :, i] = meas

    return stack


def dict_from_imagestack(X, channelname, wn=None, is_interferogram=True):
    """Converts the image stack into a pySNOM spectra or interferograms compatible dictionary"""
    final_dict = {}
    params = {}

    X = np.asarray(X)

    params["PixelArea"] = [X.shape[1], X.shape[2], X.shape[0]]
    params["Averaging"] = 1
    params["Scan"] = "Fourier Scan"

    final_dict[channelname] = flatten_stack(X)

    y_loc = np.repeat(np.arange(X.shape[1]), X.shape[2])
    x_loc = np.tile(np.arange(X.shape[2]), X.shape[1])

    final_dict["Row"] = np.repeat(y_loc, X.shape[0])
    final_dict["Column"] = np.repeat(x_loc, X.shape[0])

    if is_interferogram:
        depth_channel_name = "M"
    else:
        depth_channel_name = "Wavenumber"

    if wn is not None:
        final_dict[depth_channel_name] = np.tile(wn, X.shape[1] * X.shape[2])
    else:
        final_dict[depth_channel_name] = np.tile(
            np.arange(X.shape[0]), X.shape[1] * X.shape[2]
        )

    return final_dict, params


def flatten_stack(imagestack):
    """Flatten out values in an image stack to be aneble to add it to spectral dictionaries"""
    imagestack = np.asarray(imagestack)
    flattened_values = imagestack.reshape(
        (imagestack.shape[0], imagestack.shape[1] * imagestack.shape[2])
    )
    return np.ravel(flattened_values, order="F")
