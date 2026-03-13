from __future__ import annotations

import numpy as np

from src.models import InversionRecoveryModel


def test_inversion_recovery_equation_matches_expected_values() -> None:
    model = InversionRecoveryModel()
    inversion_times = np.asarray([100.0, 400.0, 1000.0, 2000.0], dtype=np.float64)
    s0 = 500.0
    t1 = 1200.0

    expected = np.abs(s0 * (1 - 2 * np.exp(-inversion_times / t1)))
    observed = model.compute_signal(inversion_times, s0, t1)

    np.testing.assert_allclose(observed, expected, rtol=1e-12, atol=1e-12)


def test_inversion_recovery_equation_supports_scalar_ti() -> None:
    model = InversionRecoveryModel()
    inversion_time = 400.0
    s0 = 500.0
    t1 = 1200.0

    expected = np.abs(s0 * (1 - 2 * np.exp(-inversion_time / t1)))
    observed = model.compute_signal(inversion_time, s0, t1)

    assert np.isclose(observed, expected)


def test_inversion_recovery_equation_handles_array_parameter_maps() -> None:
    model = InversionRecoveryModel()
    inversion_time = 1000.0
    s0_map = np.asarray([450.0, 500.0, 550.0], dtype=np.float64)
    t1_map = np.asarray([1000.0, 1200.0, 1400.0], dtype=np.float64)

    expected = np.abs(s0_map * (1 - 2 * np.exp(-inversion_time / t1_map)))
    observed = model.compute_signal(inversion_time, s0_map, t1_map)

    np.testing.assert_allclose(observed, expected, rtol=1e-12, atol=1e-12)
