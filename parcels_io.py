"""Parcels output as an OpenDrift-like dataset.

Parcels 4 writes a Parquet table, one row per particle per output time (t, x, y,
z, particle_id and the sampled variables); Parcels 2-3 write Zarr (or NetCDF)
arrays (trajectory, obs), each particle with its own times. The viewer wants
(trajectory, time) arrays on shared output times, so both are spread onto the
sorted union of the output times, a particle's row NaN where it has none.
Parcels' z is depth (positive down).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

NAMES = {"lon": ("lon", "x"), "lat": ("lat", "y"), "z": ("z", "depth"), "time": ("time", "t"),
         "pid": ("particle_id", "trajectory")}


def parcels_path(path) -> bool:
    """True when path is Parcels output: a .parquet file or folder, or a Zarr store or NetCDF
    file with Parcels' parcels_version attribute"""
    path = Path(path)
    if path.suffix == ".parquet":
        return path.exists()
    if path.suffix == ".zarr" or (path.suffix == ".nc" and path.is_file()):
        try:
            with _open_xr(path) as ds:
                return "parcels_version" in ds.attrs
        except Exception:
            return False
    return False


def _open_xr(path):
    if Path(path).suffix == ".zarr":
        try:
            return xr.open_zarr(path)
        except ImportError as err:
            raise SystemExit(f"{path}: reading Zarr needs zarr ({err}): pip install zarr")
    return xr.open_dataset(path)


def _name(names, role):
    for n in NAMES[role]:
        if n in names:
            return n
    raise SystemExit(f"Parcels output without a {'/'.join(NAMES[role])} variable")


def _long_table(path) -> tuple:
    """(columns {name: 1-D array}, attrs) with one entry per particle per output time"""
    path = Path(path)
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as err:
            raise SystemExit(f"{path}: reading Parquet needs pyarrow ({err}): pip install pyarrow")
        table = pq.read_table(path)
        attrs = {k.decode(): v.decode() for k, v in (table.schema.metadata or {}).items()
                 if not k.startswith(b"pandas") and not k.startswith(b"ARROW")}
        cols = {n: table.column(n).to_numpy() for n in table.column_names}
        for field in table.schema:
            units = (field.metadata or {}).get(b"units", b"").decode()
            if " since " in units and np.issubdtype(cols[field.name].dtype, np.number):
                cols[field.name] = xr.coding.times.decode_cf_datetime(
                    cols[field.name], units, (field.metadata or {}).get(b"calendar", b"standard").decode())
        return cols, attrs
    with _open_xr(path) as ds:
        time = ds[_name(ds.variables, "time")].values
        has = ~np.isnat(time) if np.issubdtype(time.dtype, np.datetime64) else np.isfinite(time)
        cols = {n: ds[n].values[has] for n in ds.data_vars if ds[n].shape == time.shape}
        pid_name = _name(ds.variables, "pid")
        pid = np.broadcast_to(ds[pid_name].values[:, None], time.shape)[has]
        cols[pid_name] = pid
        return cols, dict(ds.attrs)


def open_parcels(path, *, step_hours: float = None, every: int = 1, start=None, end=None) -> xr.Dataset:
    """Dataset with dims (trajectory, time): lon, lat, z (negative down) and the file's other
    per-observation variables. step_hours: keep one output time per step; every: keep 1
    particle in every (by particle id); start/end: time window (end included)."""
    cols, attrs = _long_table(path)
    names = {r: _name(cols, r) for r in NAMES}
    time = cols.pop(names["time"]).astype("datetime64[ns]")
    pid = cols.pop(names["pid"]).astype(np.int64)
    keep = ~np.isnat(time)
    if start is not None:
        keep &= time >= np.datetime64(start)
    if end is not None:
        keep &= (time < np.datetime64(end) + np.timedelta64(1, "D")) if len(str(end)) <= 10 else (time <= np.datetime64(end))
    if every > 1:
        keep &= pid % every == 0
    times = np.unique(time[keep])
    if not times.size:
        raise SystemExit(f"{path}: no Parcels output between {start} and {end}")
    if step_hours:
        on_step = (times - times[0]) % np.timedelta64(int(step_hours * 3600), "s") == np.timedelta64(0)
        times = times[on_step]
        keep &= np.isin(time, times)
    pids = np.unique(pid[keep])
    rows, cols_t = np.searchsorted(pids, pid[keep]), np.searchsorted(times, time[keep])
    numeric = [n for n, a in cols.items() if np.issubdtype(a.dtype, np.number) and n != names["pid"]]
    n_bytes = len(numeric) * pids.size * times.size * 4
    print(f"Parcels: {pids.size} particles x {times.size} output times, {len(numeric)} variables "
          f"({n_bytes / 1e9:.1f} GB)", flush=True)
    from viewer_io import check_load_memory
    output_hours = float((times[1] - times[0]) / np.timedelta64(1, "h")) if times.size > 1 else 1.0
    check_load_memory(n_bytes, step_hours=step_hours or output_hours, output_hours=output_hours,
                      every=every, what="the Parcels output")
    dims = ("trajectory", "time")
    data = {}
    for n in numeric:
        a = np.full((pids.size, times.size), np.nan, dtype=np.float32)
        a[rows, cols_t] = cols[n][keep]
        role = next((r for r in ("lon", "lat", "z") if names[r] == n), n)
        data[role] = (dims, -a, {"units": "m", "positive": "up"}) if role == "z" else (dims, a)
    attrs = {k: v for k, v in attrs.items() if isinstance(v, (str, int, float))}
    attrs.update(source="Parcels", odv_every=every)
    return xr.Dataset(data, coords={"trajectory": pids, "time": times}, attrs=attrs)
