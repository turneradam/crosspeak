"""crosspeak — generalized 2D correlation spectroscopy for vibrational spectra."""

__version__ = "1.1.0"

from crosspeak.io import read_series, read_spectrum, regrid_spectrum
from crosspeak.noda import (
    AutopeakResult,
    MovingWindowResult,
    PCMWResult,
    asynchronous,
    asynchronous_hetero,
    find_autopeaks,
    hilbert_noda_matrix,
    moving_window,
    perturbation_moving_window,
    synchronous,
    synchronous_hetero,
)
from crosspeak.plot import plot_contour, plot_sync_async
from crosspeak.preprocess import (
    area_normalize,
    crop_region,
    mean_center,
    reference_spectrum,
    savgol_smooth,
    snv,
    vector_normalize,
)
from crosspeak.series import SpectralSeries

__all__ = [
    "AutopeakResult",
    "MovingWindowResult",
    "PCMWResult",
    "SpectralSeries",
    "area_normalize",
    "asynchronous",
    "asynchronous_hetero",
    "crop_region",
    "find_autopeaks",
    "hilbert_noda_matrix",
    "mean_center",
    "moving_window",
    "perturbation_moving_window",
    "plot_contour",
    "plot_sync_async",
    "read_series",
    "read_spectrum",
    "reference_spectrum",
    "regrid_spectrum",
    "savgol_smooth",
    "snv",
    "synchronous",
    "synchronous_hetero",
    "vector_normalize",
]
