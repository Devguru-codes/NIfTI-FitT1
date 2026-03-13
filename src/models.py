from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseCompartmentModel(ABC):
    """Abstract interface for MRI compartment signal models."""

    @abstractmethod
    def compute_signal(self, TI: np.ndarray | float, S0: float, T1: float) -> np.ndarray:
        """Compute the modeled signal for the provided inversion times."""


class InversionRecoveryModel(BaseCompartmentModel):
    """Magnitude inversion recovery signal model."""

    def compute_signal(self, TI: np.ndarray | float, S0: float, T1: float) -> np.ndarray:
        ti_array = np.asarray(TI, dtype=np.float64)
        return np.abs(S0 * (1 - 2 * np.exp(-TI / T1)))
