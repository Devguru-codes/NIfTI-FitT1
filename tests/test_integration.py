from __future__ import annotations

import numpy as np
import pytest


def test_model_and_fitter_recover_parameters_from_synthetic_ir_signal(
    ir_model, fitter, inversion_times
) -> None:
    true_s0 = 500.0
    true_t1 = 1200.0

    clean_signal = ir_model.compute_signal(inversion_times, true_s0, true_t1)
    rng = np.random.default_rng(seed=7)
    noisy_signal = clean_signal + rng.normal(loc=0.0, scale=2.0, size=clean_signal.shape)
    noisy_signal = np.clip(noisy_signal, a_min=0.0, a_max=None)

    estimated_s0, estimated_t1 = fitter.fit_voxel(inversion_times, noisy_signal)

    assert np.isfinite(estimated_s0)
    assert np.isfinite(estimated_t1)
    assert estimated_s0 == pytest.approx(true_s0, rel=0.03, abs=10.0)
    assert estimated_t1 == pytest.approx(true_t1, rel=0.03, abs=40.0)
