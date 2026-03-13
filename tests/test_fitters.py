from __future__ import annotations

import numpy as np


def test_fit_voxel_returns_nan_tuple_for_nan_signal_values(fitter, inversion_times) -> None:
    y_data = np.asarray([120.0, np.nan, 260.0, 390.0], dtype=np.float64)

    s0, t1 = fitter.fit_voxel(inversion_times, y_data)

    assert np.isnan(s0)
    assert np.isnan(t1)


def test_fit_voxel_returns_nan_tuple_for_mismatched_shapes(fitter, inversion_times) -> None:
    y_data = np.asarray([120.0, 260.0, 390.0], dtype=np.float64)

    s0, t1 = fitter.fit_voxel(inversion_times, y_data)

    assert np.isnan(s0)
    assert np.isnan(t1)


def test_fit_voxel_returns_nan_tuple_when_curve_fit_raises_runtime_error(
    fitter, inversion_times, monkeypatch
) -> None:
    y_data = np.asarray([120.0, 200.0, 300.0, 400.0], dtype=np.float64)

    def raise_runtime_error(*args, **kwargs):
        raise RuntimeError("synthetic optimizer failure")

    monkeypatch.setattr("src.fitters.curve_fit", raise_runtime_error)

    s0, t1 = fitter.fit_voxel(inversion_times, y_data)

    assert np.isnan(s0)
    assert np.isnan(t1)
