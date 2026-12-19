"""--every and --output-step: the thinned run reads the right rows and output times from the file, and
its particles weigh `every` times more, so the total weight at each output time stays that of the full run."""
import numpy as np
import pytest
import xarray as xr

import viewer_io
from conftest import synthetic_run

EVERY = 4


@pytest.fixture
def run_file(tmp_path):
    path = tmp_path / "run.nc"
    synthetic_run(every_block=EVERY).to_netcdf(path)
    return path


def total_weight(ds):
    return np.nansum(viewer_io.PerFrameParticles(ds, eager_variables=("mass",)).extra["mass"], axis=0)


@pytest.mark.parametrize("weight", ["mass", "none", "total_release"])
def test_every_keeps_total_weight(run_file, weight):
    full = xr.open_dataset(run_file)
    if weight != "mass":
        full = full.drop_vars("mass")
    if weight == "total_release":
        full.attrs["config_seed:total_release"] = 1234.0
    expected = total_weight(full)
    sub = viewer_io.subset_dataset(full, every=EVERY)
    assert sub.sizes["trajectory"] == full.sizes["trajectory"] // EVERY
    np.testing.assert_allclose(total_weight(sub), expected, rtol=1e-5)


def test_subset_leaves_the_full_run_as_it_is(run_file):
    full = xr.open_dataset(run_file)
    sub = viewer_io.subset_dataset(full, start="2024-03-01T05", step_hours=3, every=EVERY)
    viewer_io.trim_inactive_rows(sub)
    assert not any(k.startswith("odv_") for k in full.attrs)
    assert viewer_io.read(full, "lon").shape == (full.sizes["trajectory"], full.sizes["time"])


def test_every_and_output_step_read_the_right_values(run_file):
    full = xr.open_dataset(run_file)
    sub = viewer_io.subset_dataset(full, start="2024-03-01T05", end="2024-03-02T17", step_hours=3, every=EVERY)
    t0 = 5
    np.testing.assert_array_equal(sub["time"].values, full["time"].values[t0:42:3])
    for var in ("lon", "z", "mass"):
        np.testing.assert_array_equal(viewer_io.read(sub, var), full[var].values[::EVERY, t0:42:3])
    frames = viewer_io.PerFrameParticles(sub, eager_variables=("mass",))
    np.testing.assert_array_equal(frames.extra["mass"], full["mass"].values[::EVERY, t0:42:3] * EVERY)


def test_output_step_not_a_multiple(run_file):
    with pytest.raises(SystemExit):
        viewer_io.subset_dataset(xr.open_dataset(run_file), step_hours=1.5)
