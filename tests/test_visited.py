"""The cells particles visit count as sea, read a part at a time as all at once."""
import numpy as np

import viewer_io
from conftest import synthetic_run


def test_visited_in_parts():
    ds = synthetic_run()
    lon, lat = ds["lon"].values, ds["lat"].values
    bounds = viewer_io.auto_grid_bounds(lon, lat)
    whole = viewer_io._auto_grid_arrays(bounds, visited=viewer_io.FinitePositions(lon, lat, step=lon.size))[5]
    parts = viewer_io._auto_grid_arrays(bounds, visited=viewer_io.FinitePositions(lon, lat, step=97))[5]
    np.testing.assert_array_equal(whole, parts)
    n = sum(len(x) for x, _ in viewer_io.FinitePositions(lon, lat, step=97).parts())
    assert n == np.sum(np.isfinite(lon) & np.isfinite(lat))
