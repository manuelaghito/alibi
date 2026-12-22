"""Each cell of the period maps holds the mass of the particles in it, as a plain KD-tree binning of every
position gives: particles starting and stopping at any time (empty slots skipped), compact (Ragged) input,
any number of cores."""
import numpy as np
import pytest
from scipy.spatial import cKDTree

import viewer_io
from conftest import synthetic_run

SPECIES = ["LMM", "Sediment reversible"]


def short_lives():
    ds = synthetic_run(seed=4)
    arrays = [ds[v].values.copy() for v in ("lon", "lat", "z", "mass", "specie")]
    n_traj, n_time = arrays[0].shape
    rng = np.random.default_rng(5)
    end = rng.integers(1, n_time + 1, n_traj)
    for a in arrays:
        a[np.arange(n_time)[None, :] >= end[:, None]] = np.nan
    return arrays, ds["time"].values


def by_brute_force(lon, lat, mass, times, grid):
    """total mass per cell area of each period: every finite position, nearest cell centre"""
    geo, _ = viewer_io.stack_mesh_geometry(lon, lat, grid=grid)
    ok = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(mass) & (mass > 0)
    x, y = geo["transformer"].transform(lon[ok], lat[ok])
    dist, cell = cKDTree(geo["cell_xy"]).query(np.column_stack([x, y]))
    keep = dist <= 0.75 * geo["cell_side"]
    t_edges = viewer_io.period_edges(times, viewer_io.PERIOD_FREQ["daily"]).values.astype("datetime64[ns]")
    period = np.clip(np.searchsorted(t_edges, times, side="right") - 1, 0, len(t_edges) - 2)
    col_period = np.broadcast_to(period, lon.shape)[ok][keep]
    n_t, n_quads = len(t_edges) - 1, geo["n_quads"]
    total = np.bincount(col_period * n_quads + cell[keep], weights=mass[ok][keep], minlength=n_t * n_quads)
    return total.reshape(n_t, n_quads) / np.bincount(period, minlength=n_t)[:, None] / geo["pixel_area"]


def ragged(a, spans):
    return viewer_io.Ragged(spans, a[spans.mask(slice(None))])


@pytest.mark.parametrize("grid", ["auto", "latlon"])
@pytest.mark.parametrize("cores", [1, 4])
@pytest.mark.parametrize("compact", [False, True])
def test_cells_hold_their_particles(grid, cores, compact, monkeypatch):
    monkeypatch.setattr(viewer_io, "CORES", cores)
    monkeypatch.setattr(viewer_io, "PARTICLE_BLOCK_SLOTS", 3000)  # a few output times per block
    monkeypatch.setattr(viewer_io, "GRID_BLOCK_BYTES", 1)  # a period at a time
    (lon, lat, z, mass, specie), times = short_lives()
    expected = by_brute_force(lon, lat, mass, times, grid)
    if compact:
        ok = np.isfinite(lon)
        first = np.where(ok.any(1), ok.argmax(1), 0)
        last = np.where(ok.any(1), lon.shape[1] - ok[:, ::-1].argmax(1), 0)
        spans = viewer_io.Spans(first, last - first, lon.shape[1])
        lon, lat, z, mass, specie = (ragged(a, spans) for a in (lon, lat, z, mass, specie))
    total = viewer_io.build_concentration_mesh_stack(lon, lat, z, mass, specie, times, SPECIES,
                                                     period="daily", grid=grid)[4]
    np.testing.assert_allclose(np.asarray(total), expected, rtol=1e-5, atol=1e-12 * expected.max())
