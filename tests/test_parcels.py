"""A Parcels NetCDF file that names Parcels only in its source attribute, with positions as coordinates and times
written with rounding errors, backward in time, opens on shared output times."""
import numpy as np
import xarray as xr

import parcels_io


def test_post_processed_netcdf(tmp_path):
    n_traj, n_obs = 4, 6
    start = np.datetime64("2011-03-30T03:00") + np.arange(n_traj) * np.timedelta64(3, "h")
    nominal = start[:, None] - np.arange(n_obs) * np.timedelta64(3, "h")
    nominal[0, -2:] = np.datetime64("NaT")  # a trajectory ending early
    time = nominal + np.random.default_rng(1).integers(-100, 100, nominal.shape).astype("timedelta64[s]")
    lon = np.arange(n_traj * n_obs, dtype=np.float32).reshape(n_traj, n_obs)
    dims = ("trajectory", "obs")
    ds = xr.Dataset({"CT": (dims, lon + 100)},
                    coords={"trajectory": np.arange(1.0, n_traj + 1), "time": (dims, time), "lon": (dims, lon),
                            "lat": (dims, lon + 10), "depth": (dims, lon + 1)},
                    attrs={"source": "OceanParcels backtracking"})
    path = tmp_path / "backtracked.nc"
    ds.to_netcdf(path)
    parcels2 = tmp_path / "parcels2.nc"  # Parcels 2 NetCDF: a trajectory id per observation
    ds.reset_coords().drop_vars("trajectory").assign(
        trajectory=(dims, np.repeat(np.arange(1.0, n_traj + 1)[:, None], n_obs, 1))).to_netcdf(parcels2)

    assert parcels_io.parcels_path(path)
    out = parcels_io.open_parcels(path)
    xr.testing.assert_identical(parcels_io.open_parcels(parcels2).drop_attrs(), out.drop_attrs())
    np.testing.assert_array_equal(out.time.values, np.unique(nominal[~np.isnat(nominal)]))
    np.testing.assert_array_equal(np.isfinite(out.lon.values).sum(1), [n_obs - 2, n_obs, n_obs, n_obs])
    row = out.sel(trajectory=2)
    ok = np.isfinite(row.lon.values)
    np.testing.assert_array_equal(row.lon.values[ok], lon[1, ::-1])
    np.testing.assert_array_equal(row.z.values[ok], -(lon[1, ::-1] + 1))
    np.testing.assert_array_equal(row.CT.values[ok], lon[1, ::-1] + 100)


def test_times_not_rounded_onto_each_other():
    hourly = np.datetime64("2024-01-01T00:30:20") + np.arange(4) * np.timedelta64(1, "h")
    time = np.stack([np.r_[hourly[:1] - np.timedelta64(1, "h"), hourly],
                     np.r_[np.datetime64("2024-01-01T00:29:30"), hourly]])  # released a minute before an output
    np.testing.assert_array_equal(parcels_io._on_output_marks(time), time)


def test_compact_frames(tmp_path):
    """particles released at different times, kept compact: the frames are those of the full arrays"""
    import viewer_io
    rng = np.random.default_rng(2)
    n_traj, n_obs = 50, 12
    start = np.datetime64("2024-01-01") + rng.integers(0, 40, n_traj) * np.timedelta64(1, "h")
    time = start[:, None] + np.arange(n_obs) * np.timedelta64(1, "h")
    time[rng.random(time.shape) < 0.1] = np.datetime64("NaT")  # gaps
    dims = ("trajectory", "obs")
    lon = rng.uniform(0, 5, time.shape).astype(np.float32)
    ds = xr.Dataset({"lon": (dims, lon), "lat": (dims, lon + 50), "z": (dims, lon), "temp": (dims, lon * 2),
                     "time": (dims, time)}, coords={"trajectory": np.arange(n_traj)}, attrs={"parcels_version": "3"})
    ds.to_netcdf(tmp_path / "run.nc")
    out = parcels_io.open_parcels(tmp_path / "run.nc")
    dense = {v: out[v].values for v in ("lon", "lat", "temp")}
    assert np.isfinite(dense["lon"]).sum() == (~np.isnat(time)).sum()
    frames = viewer_io.PerFrameParticles(out, variables=["temp"], eager_variables=("temp",), compact=True)
    assert isinstance(frames.lon, viewer_io.Ragged)
    for t in range(out.sizes["time"]):
        f, rows = frames.frame(t), np.flatnonzero(np.isfinite(dense["lon"][:, t]))
        np.testing.assert_array_equal(f["rows"], rows)
        for v in ("lon", "lat", "temp"):
            np.testing.assert_array_equal(f[v], dense[v][rows, t])
