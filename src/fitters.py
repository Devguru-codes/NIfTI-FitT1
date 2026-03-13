from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.optimize import curve_fit

from src.models import BaseCompartmentModel


class LeastSquaresFitter:
    """Voxel-wise nonlinear least squares fitter."""

    def __init__(
        self,
        model: BaseCompartmentModel,
        p0: tuple[float, float] = (1000.0, 1000.0),
        bounds: tuple[Sequence[float], Sequence[float]] = ((0.0, 10.0), (10000.0, 5000.0)),
    ) -> None:
        self.model = model
        self.p0 = tuple(float(value) for value in p0)
        self.bounds = bounds

    def fit_voxel(self, x_data: np.ndarray, y_data: np.ndarray) -> tuple[float, float]:
        x_data = np.asarray(x_data, dtype=np.float64)
        y_data = np.asarray(y_data, dtype=np.float64)

        if x_data.ndim != 1 or y_data.ndim != 1 or x_data.shape[0] != y_data.shape[0]:
            return (np.nan, np.nan)

        if not np.all(np.isfinite(y_data)):
            return (np.nan, np.nan)

        try:
            fitted_params, _ = curve_fit(
                self.model.compute_signal,
                x_data,
                y_data,
                p0=self.p0,
                bounds=self.bounds,
                maxfev=10000,
            )
        except (RuntimeError, ValueError, FloatingPointError):
            return (np.nan, np.nan)

        s0, t1 = fitted_params
        return (float(s0), float(t1))
