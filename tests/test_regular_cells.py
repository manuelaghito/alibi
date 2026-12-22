"""On a regular grid the cell holding a particle is the one the KD-tree finds, also with land cells left out."""
import numpy as np
from scipy.spatial import cKDTree

import viewer_io


def test_same_cells_as_the_kdtree():
    rng = np.random.default_rng(3)
    x_edges, y_edges = np.arange(-50e3, 50e3 + 1, 5e3), np.arange(80e3, -20e3 - 1, -4e3)  # y decreasing
    sea = rng.random((len(y_edges) - 1, len(x_edges) - 1)) > 0.3
    jj, ii = np.nonzero(sea)
    centres = np.column_stack([(x_edges[ii] + x_edges[ii + 1]) / 2, (y_edges[jj] + y_edges[jj + 1]) / 2])
    x, y = rng.uniform(-60e3, 60e3, 20000), rng.uniform(-30e3, 90e3, 20000)  # some beyond the grid

    cells = viewer_io._regular_cells(viewer_io._regular_lookup(x_edges, y_edges, jj, ii), x, y)
    held = cells >= 0
    assert held.sum() > 5000 and (~held).sum() > 5000
    np.testing.assert_array_equal(cells[held], cKDTree(centres).query(np.column_stack([x, y]))[1][held])
