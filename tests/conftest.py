from __future__ import annotations

import numpy as np
import pytest

from src.fitters import LeastSquaresFitter
from src.models import InversionRecoveryModel


@pytest.fixture
def inversion_times() -> np.ndarray:
    return np.asarray([100.0, 400.0, 1000.0, 2000.0], dtype=np.float64)


@pytest.fixture
def ir_model() -> InversionRecoveryModel:
    return InversionRecoveryModel()


@pytest.fixture
def fitter(ir_model: InversionRecoveryModel) -> LeastSquaresFitter:
    return LeastSquaresFitter(
        model=ir_model,
        p0=(400.0, 1000.0),
        bounds=([0.0, 10.0], [10000.0, 5000.0]),
    )
