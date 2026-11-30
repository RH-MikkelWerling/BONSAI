import importlib.util
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pytest

from opera.visualization import censoring_aware_embeddings as original

path = Path(__file__).resolve().parents[1] / 'examples/embedding_risk_starter/risk_maps.py'
spec = importlib.util.spec_from_file_location('standalone_risk_maps', path)
starter = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = starter
spec.loader.exec_module(starter)


def test_standalone_ipcw_matches_original_for_events_competitors_and_censoring():
    times = np.array([10., 20., 30., 100., 366., 500.])
    events = np.array([1, 2, 0, 1, 0, 1])
    actual = starter.horizon_ipcw_data(times, events, 365)
    expected = original.horizon_ipcw_data(times, events, 365)
    for key in ('eligible', 'target', 'weights', 'status'):
        np.testing.assert_array_equal(getattr(actual, key), getattr(expected, key))
    assert actual.weights[2] == 0  # Early censoring is not a negative outcome.
    assert actual.target[1] == 0 and actual.eligible[1]  # Competing event.


def test_kernel_surface_matches_original():
    rng = np.random.default_rng(4)
    coords = rng.normal(size=(40, 2))
    values = rng.integers(0, 2, len(coords))
    weights = rng.uniform(.5, 2, len(coords))
    expected = original._kernel_surfaces(coords, values, weights, bandwidth=.7, grid_size=12)
    actual = starter._kernel_surfaces(coords, values, weights, bandwidth=.7, grid_size=12)
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b)


def test_six_panel_wrapper_uses_same_observed_and_predicted_neighborhoods():
    rng = np.random.default_rng(5)
    coords = rng.normal(size=(50, 2))
    events = np.tile([1, 0], 25)
    times = np.where(events == 1, 100., 500.)
    # Every known target equals its supplied prediction: local residual is zero.
    fig, grids = starter.plot_risk_maps(coords, times, events, events.astype(float),
                                       bandwidth=1., grid_size=12, min_effective_support=2)
    try:
        shown = ~grids['mask']
        assert shown.any()
        np.testing.assert_allclose(grids['residual'][shown], 0, atol=1e-12)
        assert sum(ax.get_title(loc='left').startswith(tuple('ABCDEF')) for ax in fig.axes) == 6
        fig.canvas.draw()
    finally:
        plt.close(fig)


def test_wrapper_rejects_misaligned_inputs_and_nonprobabilities():
    coords = np.zeros((5, 2))
    with pytest.raises(ValueError, match='same patients'):
        starter.plot_risk_maps(coords, np.ones(4), np.ones(5), np.ones(5))
    with pytest.raises(ValueError, match='probabilities'):
        starter.plot_risk_maps(coords, np.ones(5), np.ones(5), np.full(5, 2.))
