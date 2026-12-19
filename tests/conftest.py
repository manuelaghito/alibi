import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import viewer_io  # noqa: E402


def synthetic_run(n_traj=600, n_time=73, every_block=1, seed=0):
    """An OpenDrift-like (trajectory, time) run in the open Ionian Sea, hourly output: particles released
    at staggered times (NaN before), a water and a sediment specie. Rows come in blocks of every_block
    sharing a release time, so taking 1 row in every_block keeps the same share active at each time."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2024-03-01", periods=n_time, freq="h").values
    lon = 18.2 + 1.2 * rng.random((n_traj, 1)) + np.cumsum(rng.normal(0, 0.005, (n_traj, n_time)), axis=1)
    lat = 37.2 + 1.0 * rng.random((n_traj, 1)) + np.cumsum(rng.normal(0, 0.005, (n_traj, n_time)), axis=1)
    z = -60 * rng.random((n_traj, n_time))
    specie = (rng.random((n_traj, n_time)) < 0.3).astype(np.float32)
    z[specie == 1] = -100.0
    mass = np.repeat(rng.uniform(0.5, 2.0, n_traj // every_block), every_block)[:, None] * np.ones(n_time)
    release = (np.arange(n_traj) // every_block) % (n_time // 2)
    inactive = np.arange(n_time)[None, :] < release[:, None]
    for a in (lon, lat, z, mass, specie):
        a[inactive] = np.nan
    dims = ("trajectory", "time")
    return xr.Dataset(
        {"lon": (dims, lon.astype(np.float32)), "lat": (dims, lat.astype(np.float32)),
         "z": (dims, z.astype(np.float32)), "mass": (dims, mass.astype(np.float32), {"units": "kg"}),
         "specie": (dims, specie)},
        coords={"trajectory": np.arange(n_traj), "time": times},
        attrs={"name_species": "LMM, Sediment reversible"},
    )


@pytest.fixture(autouse=True)
def cache_in_tmp(tmp_path, monkeypatch):
    """Grids and caches written to the test's own folder, never ~/.cache"""
    monkeypatch.setattr(viewer_io, "GRID_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(viewer_io, "CONC_CACHE_PLACE", "output")
    viewer_io._GEO_CACHE.clear()
