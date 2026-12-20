"""A compact (Ragged) run read for some rows over a window of output times, as the cell ranking does."""
import numpy as np

import viewer_io


def test_rows_over_a_window():
    rng = np.random.default_rng(0)
    n_rows, n_time = 50, 40
    first, length = rng.integers(0, 30, n_rows), rng.integers(1, 10, n_rows)
    length = np.minimum(length, n_time - first)
    dense = np.full((n_rows, n_time), np.nan, dtype=np.float32)
    values = []
    for r in range(n_rows):
        v = rng.random(length[r]).astype(np.float32)
        dense[r, first[r]:first[r] + length[r]] = v
        values.append(v)
    ragged = viewer_io.Ragged(viewer_io.Spans(first, length, n_time), np.concatenate(values))
    rows, t_sel = np.array([3, 7, 7, 20, 49]), np.arange(10, 25)
    window = np.ix_(rows, t_sel)
    np.testing.assert_array_equal(ragged[window], dense[window])
