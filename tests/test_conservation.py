"""The period concentration maps keep the particles' mass: each period's map times the cell area (or volume,
or sediment mass) adds up to the mean mass of the particles over that period's output times."""
import numpy as np
import pytest

import viewer_io
from conftest import synthetic_run


def period_means(values, times, t_edges):
    """mean over each period's output times of values (n_time,)"""
    edges = np.asarray(t_edges, dtype="datetime64[ns]")
    period = np.clip(np.searchsorted(edges, times, side="right") - 1, 0, len(edges) - 2)
    return np.bincount(period, weights=values) / np.bincount(period)


@pytest.mark.parametrize("grid", ["auto", "latlon"])
@pytest.mark.parametrize("period", ["daily", "6-hourly"])
def test_period_maps_keep_mass(grid, period):
    ds = synthetic_run()
    lon, lat, z, mass, specie = (ds[v].values for v in ("lon", "lat", "z", "mass", "specie"))
    times = ds["time"].values
    out = viewer_io.build_concentration_mesh_stack(
        lon, lat, z, mass, specie, times, ["LMM", "Sediment reversible"], period=period, grid=grid)
    water, sediment, total, t_edges = out[2], out[3], out[4], out[8]
    geo, _ = viewer_io.stack_mesh_geometry(lon, lat, grid=grid)  # the grid the stack was made on
    area = geo["pixel_area"]

    in_water = np.where(specie == 0, mass, 0.0)
    in_sediment = np.where(specie == 1, mass, 0.0)
    expected = {k: period_means(np.nansum(v, axis=0), times, t_edges)
                for k, v in (("total", mass), ("water", in_water), ("sediment", in_sediment))}
    assert len(expected["total"]) == len(total) > 1

    # water: per volume of the cell down to the deepest particle (the auto grids have no seafloor)
    depth = -float(np.nanmin(z))
    sed_kg = area * viewer_io.SED_MIXING_DEPTH_M * (1 - viewer_io.SED_POROSITY) * viewer_io.SED_DENSITY_KGM3
    np.testing.assert_allclose(np.nansum(total * area, axis=1), expected["total"], rtol=1e-5)
    np.testing.assert_allclose(np.nansum(water * area * depth, axis=1), expected["water"], rtol=1e-5)
    np.testing.assert_allclose(np.nansum(sediment * sed_kg, axis=1), expected["sediment"], rtol=1e-5)
