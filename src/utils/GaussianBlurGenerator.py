import deepinv as dinv
from deepinv.physics.generator import PhysicsGenerator
import torch
from math import sqrt, pi
from.blur import gaussian_blur


# NOTE: this implemenation is a pure adaptation from the deepinv package due to clasing in download versions. This may happen due to the fact that the latest version can not be downloaded via pip install. 
# For the original implemenation, see: https://deepinv.org/_modules/deepinv/physics/generator/blur.html#GaussianBlurGenerator

def random_uniform(
    *size: tuple[int, ...],
    low: float = 0.0,
    high: float = 1.0,
    generator: torch.Generator = None,
    device: torch.device = None,
    dtype: torch.dtype = None,
    **kwargs,
) -> torch.Tensor:
    r"""
    Returns a tensor filled with random numbers from a uniform distribution on the interval :math:`[low, high)`.

    The method has the same signature as :func:`torch.rand` with additional arguments `low` and `high` to specify the range of the uniform distribution. The output is computed as:

    .. math:: \text{output} = \text{torch.rand}(*size, generator=generator, device=device, dtype=dtype, **kwargs) \times (high - low) + low

    :param tuple[int, ...] size: the shape of the output tensor.
    :param float low: the lower bound of the uniform distribution. Default is 0.0.
    :param float high: the upper bound of the uniform distribution. Default is 1.0.
    :param torch.Generator generator: an optional random number generator for sampling. Default is None, meaning that the default generator will be used.
    :param torch.device device: the desired device of the returned tensor. Default is None, meaning that the returned tensor will be allocated on the same device as the default generator.
    :param torch.dtype dtype: the desired data type of the returned tensor. Default is None, meaning that the returned tensor will have the same data type as the default generator.
    :param dict kwargs: additional keyword arguments to be passed to :func:`torch.rand`.
    :return: a tensor of shape `size` filled with random numbers from the specified uniform distribution, allocated on the specified device and with the specified data type.
    """

    if high < low:
        raise ValueError(
            "The upper bound 'high' must be greater than or equal to the lower bound 'low'."
        )

    return (
        torch.rand(*size, generator=generator, device=device, dtype=dtype, **kwargs)
        * (high - low)
        + low
    )

def _as_sequence(val):
    r"""
    Ensure value is a sequence. If the input is a single int or float, it is converted to a tuple of length 1.
    """
    if isinstance(val, (int, float)):
        return (val,)
    if isinstance(val, (tuple, list)):
        return tuple(val)
    raise TypeError(f"Expected int/float or sequence for parameter, got {type(val)}.")


def _check_pairwise_leq(mins, maxs, name_mins: str, name_maxs: str):
    r"""
    Check that each component of `mins` is less than or equal to the corresponding component of `maxs`.
    Raises a ValueError with a descriptive message if any component violates the constraint.
    """
    if len(mins) != len(maxs):
        raise ValueError(
            f"{name_mins} and {name_maxs} must have the same length. Got {len(mins)} and {len(maxs)}."
        )

    for m, M in zip(mins, maxs, strict=True):
        if m > M:
            raise ValueError(
                f"Each component of {name_mins} should be less than or equal to the corresponding component of {name_maxs}. Got {name_mins} = {mins} and {name_maxs} = {maxs}."
            )


class PSFGenerator(PhysicsGenerator):
    r"""
    Base class for generating Point Spread Functions (PSFs).


    :param tuple psf_size: the shape of the generated PSF in 2D
        ``(kernel_size, kernel_size)``. If an `int` is given, it will be used for both dimensions.
    :param int num_channels: number of images channels. Defaults to 1.
    """

    def __init__(
        self,
        psf_size: tuple[int] = (31, 31),
        num_channels: int = 1,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if isinstance(psf_size, int):
            psf_size = (psf_size, psf_size)

        self.shape = (num_channels,) + psf_size
        self.psf_size = psf_size
        self.num_channels = num_channels

class GaussianBlurGenerator(PSFGenerator):
    r"""
    This was directly taken from "https://deepinv.github.io/deepinv/_modules/deepinv/physics/generator/blur.html#GaussianBlurGenerator"
    REASON: the current pulled version of deepinv does NOT have this function, forcing me to hard-code it instead
    
    Random Gaussian blur generator. Generates 1D, 2D, or 3D Gaussian kernels with random standard deviations and rotation angles.

    :param tuple[int, ...] psf_size: the shape of the generated point spread function (PSF). The dimension (1D, 2D, or 3D) of the kernel is determined by the length of the ``psf_size`` tuple.
    :param float | tuple[float, ...] sigma_min: the minimum standard deviation(s) for the Gaussian kernel. If a single value is provided, it is applied to all dimensions. If a tuple is provided, it should have the same length as the number of dimensions and specify the minimum sigma for each dimension.
    :param float | tuple[float, ...] sigma_max: the maximum standard deviation(s) for the Gaussian kernel. Follows the same format as ``sigma_min``.
    :param bool isotropic: If True, the generated Gaussian kernels will be isotropic (same sigma for all dimensions). If False, the kernels can be anisotropic (different sigma for each dimension). Defaults to True.
    :param float | tuple[float, ...] angle_min: the minimum rotation angle(s) for the Gaussian kernel in degrees. For 2D kernels, this is a single angle of rotation in the plane. For 3D kernels, this can be a tuple of three angles (alpha, beta, gamma) representing minimum rotation values around the x, y, and z axes respectively. In 3D, if a single angle is provided, it is used as minimum value for all axes.
    :param float | tuple[float, ...] angle_max: the maximum rotation angle(s) for the Gaussian kernel in degrees. Follows the same format as ``angle_min``.
    :param int num_channels: number of images channels. Defaults to 1.
    :param torch.Generator rng: PyTorch random number generator for reproducibility. If ``None``, a torch.Generator will be created on the specified device.
    :param str device: the device to create the tensors on. Defaults to "cpu".
    :param type dtype: the data type of the generated tensors. Defaults to torch.float32.

    |sep|

    :Examples:

    >>> import deepinv as dinv
    >>> rng = torch.Generator(device="cpu").manual_seed(0)
    >>> generator = dinv.physics.generator.GaussianBlurGenerator((7, 7), device="cpu", rng=rng, isotropic=False)
    >>> params = generator.step(batch_size=4)  # dict_keys(['filter'])
    >>> dinv.utils.plot(params['filter'])  # doctest: +SKIP

    .. plot::

        import torch
        import deepinv as dinv
        rng = torch.Generator(device="cpu").manual_seed(0)
        generator = dinv.physics.generator.GaussianBlurGenerator((7, 7), device="cpu", rng=rng, isotropic=False)
        params = generator.step(batch_size=4)
        dinv.utils.plot(params['filter'])

    """

    def __init__(
    self,
    psf_size: tuple[int, ...],
    sigma_min: float | tuple[float, ...] = 0.5,
    sigma_max: float | tuple[float, ...] = 5.0,
    isotropic: bool = True,
    angle_min: float | tuple[float, ...] = 0.0,
    angle_max: float | tuple[float, ...] = 360.0,
    num_channels: int = 1,
    rng: torch.Generator = None,
    device: str = "cpu",
    dtype: type = torch.float32,
):

    # normalize inputs only
        psf_size = tuple(int(s) for s in psf_size)
        device = torch.device(device)

        dim = len(psf_size)
        if dim not in {1, 2, 3}:
            raise ValueError("Only 1D, 2D, and 3D kernels are supported.")

        sigma_min, sigma_max = self._resolve_sequences_dimensionality(
            sigma_min,
            sigma_max,
            dim,
            name_min="sigma_min",
            name_max="sigma_max",
        )

        angle_min, angle_max = self._resolve_sequences_dimensionality(
            angle_min,
            angle_max,
            dim=(3 if dim == 3 else 1),
            name_min="angle_min",
            name_max="angle_max",
    )

        kwargs = {
        "dim": dim,
        "psf_size": psf_size,
        "num_channels": num_channels,
        "isotropic": isotropic,
        "sigma_min": sigma_min,
        "sigma_max": sigma_max,
        "angle_min": angle_min,
        "angle_max": angle_max,
    }

        super().__init__(
        device=device,
        dtype=dtype,
        rng=rng,
        **kwargs,
    )
    @staticmethod
    def _resolve_sequences_dimensionality(
        min_vals: tuple[float, ...],
        max_vals: tuple[float, ...],
        dim: int,
        name_min: str = None,
        name_max: str = None,
    ):

        min_vals = _as_sequence(min_vals)
        max_vals = _as_sequence(max_vals)

        if len(min_vals) == 1:
            min_vals = min_vals * dim
        if len(max_vals) == 1:
            max_vals = max_vals * dim

        if len(min_vals) != dim or len(max_vals) != dim:
            raise ValueError(
                f"Length of {name_min} and {name_max} should be either 1 or {dim}. Got len({name_min})={len(min_vals)} and len({name_max})={len(max_vals)}."
            )

        _check_pairwise_leq(min_vals, max_vals, name_min, name_max)

        return min_vals, max_vals

    def _generate_parameters(
        self, batch_size: int, min_vals, max_vals, isotropic: bool = False, **kwargs
    ):

        if isotropic:
            params = torch.stack(
                [
                    random_uniform(
                        batch_size,
                        low=min_vals[0],
                        high=max_vals[0],
                        generator=self.rng,
                        **self.factory_kwargs,
                    )
                ]
                * len(min_vals),
                dim=-1,
            )
        else:
            params = torch.stack(
                [
                    random_uniform(
                        batch_size,
                        low=min_val,
                        high=max_val,
                        generator=self.rng,
                        **self.factory_kwargs,
                    )
                    for min_val, max_val in zip(min_vals, max_vals, strict=True)
                ],
                dim=-1,
            )  # Shape: (batch_size, dim)

        return params

    def step(
        self,
        batch_size: int = 1,
        sigma: torch.Tensor = None,
        angle: torch.Tensor = None,
        seed: int = None,
        **kwargs,
    ):
        self.rng_manual_seed(seed)
        dim = len(self.psf_size)

        sigma = (
            self._generate_parameters(
                batch_size, self.sigma_min, self.sigma_max, isotropic=self.isotropic
            )
            if sigma is None
            else sigma
        )
        angle = (
            self._generate_parameters(batch_size, self.angle_min, self.angle_max, False)
            if angle is None
            else angle
        )

        # filter.shape = (batch_size, 1, *psf_size)
        filters = gaussian_blur(self.psf_size, sigma, angle, **self.factory_kwargs)
        return {"filter": filters.expand(-1, self.num_channels, *(-1,) * dim)}
