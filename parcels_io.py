"""Parcels output as an OpenDrift-like dataset.

Parcels 4 writes a Parquet table, one row per particle per output time (t, x, y,
z, particle_id and the sampled variables); Parcels 2-3 write Zarr (or NetCDF)
arrays (trajectory, obs), each particle with its own times. The viewer wants
(trajectory, time) arrays on shared output times, so both are spread onto the
sorted union of the output times, a particle's row NaN where it has none, held
compact (viewer_io.Ragged: each particle over its own span of output times only).
Parcels' z is depth (positive down).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr
from xarray.backends import BackendArray
from xarray.core import indexing

NAMES = {"lon": ("lon", "x"), "lat": ("lat", "y"), "z": ("z", "depth"), "time": ("time", "t"),
         "pid": ("particle_id", "trajectory")}


def parcels_path(path) -> bool:
    """True when path is Parcels output: a .parquet file or folder, or a Zarr store or NetCDF
    file with Parcels' parcels_version attribute or Parcels named in its source attribute"""
    path = Path(path)
    if path.suffix == ".parquet":
        return path.exists()
    if path.suffix == ".zarr" or (path.suffix == ".nc" and path.is_file()):
        try:
            with _open_xr(path) as ds:
                return "parcels_version" in ds.attrs or "parcels" in str(ds.attrs.get("source", "")).lower()
        except Exception:
            return False
    return False


def _open_xr(path):
    if Path(path).suffix == ".zarr":
        try:
            return xr.open_zarr(path, chunks=None)  # no dask: a task per chunk is slow on stores of small chunks
        except ImportError as err:
            raise SystemExit(f"{path}: reading Zarr needs zarr ({err}): pip install zarr")
    return xr.open_dataset(path)


def _name(names, role):
    for n in NAMES[role]:
        if n in names:
            return n
    raise SystemExit(f"Parcels output without a {'/'.join(NAMES[role])} variable")


def _on_output_marks(time):
    """(trajectory, obs) times within 2 minutes of a 10-minute mark put on it, when the output step is an hour
    or more and no particle gets two outputs on one mark: times written with rounding errors (02:58:56,
    06:00:32) then fall on shared output times"""
    step = np.abs(np.diff(time[:1000], axis=1))
    step = step[~np.isnat(step) & (step > np.timedelta64(0))]
    if not step.size or np.median(step) < np.timedelta64(1, "h"):
        return time
    ns, mark = time.astype("datetime64[ns]").astype(np.int64), 600 * 10**9
    marked = (ns + mark // 2) // mark * mark
    near = ~np.isnat(time) & (np.abs(ns - marked) <= 120 * 10**9)
    snapped = np.where(near, marked, ns).astype("datetime64[ns]")
    if (np.diff(snapped, axis=1) == np.timedelta64(0)).any():  # two outputs of a particle on one mark
        return time
    return snapped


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
        if np.issubdtype(time.dtype, np.datetime64):
            time = _on_output_marks(time)
        has = ~np.isnat(time) if np.issubdtype(time.dtype, np.datetime64) else np.isfinite(time)
        cols = {n: ds[n].values[has] for n in ds.variables if ds[n].shape == time.shape}
        cols[_name(ds.variables, "time")] = time[has]
        pid_name = _name(ds.variables, "pid")
        pid = ds[pid_name].values  # Parcels 2 NetCDF: one per observation
        pid = (pid if pid.shape == time.shape else np.broadcast_to(pid[:, None], time.shape))[has]
        cols[pid_name] = pid
        return cols, dict(ds.attrs)


class _RaggedArray(BackendArray):
    """a viewer_io.Ragged as a lazy xarray variable: the full array made only where it is indexed"""

    def __init__(self, ragged):
        self.ragged, self.shape, self.dtype = ragged, ragged.shape, ragged.dtype

    def __getitem__(self, key):
        return indexing.explicit_indexing_adapter(key, self.shape, indexing.IndexingSupport.OUTER, self._get)

    def _get(self, key):
        rows, cols = key
        if isinstance(rows, np.ndarray) and isinstance(cols, np.ndarray):
            rows, cols = np.ix_(rows, cols)
        return np.asarray(self.ragged[rows, cols])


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
    from viewer_io import Ragged, Spans, check_load_memory
    first = np.full(pids.size, times.size, dtype=np.int64)
    last = np.zeros(pids.size, dtype=np.int64)
    np.minimum.at(first, rows, cols_t)
    np.maximum.at(last, rows, cols_t)
    spans = Spans(first, last - first + 1, times.size)
    at = spans.offset[rows] + cols_t - first[rows]
    numeric = [n for n, a in cols.items() if np.issubdtype(a.dtype, np.number) and n != names["pid"]]
    n_bytes = len(numeric) * spans.n_values * 4
    print(f"Parcels: {pids.size} particles x {times.size} output times, {len(numeric)} variables "
          f"({n_bytes / 1e9:.1f} GB, particles in {spans.n_values / (pids.size * times.size):.0%} of the slots)",
          flush=True)
    output_hours = float((times[1] - times[0]) / np.timedelta64(1, "h")) if times.size > 1 else 1.0
    check_load_memory(n_bytes, step_hours=step_hours or output_hours, output_hours=output_hours,
                      every=every, what="the Parcels output")
    dims = ("trajectory", "time")
    data, ragged = {}, {}
    for n in numeric:
        values = np.full(spans.n_values, np.nan, dtype=np.float32)
        role = next((r for r in ("lon", "lat", "z") if names[r] == n), n)
        values[at] = -cols[n][keep] if role == "z" else cols[n][keep]
        ragged[role] = Ragged(spans, values)
        data[role] = xr.Variable(dims, indexing.LazilyIndexedArray(_RaggedArray(ragged[role])),
                                 {"units": "m", "positive": "up"} if role == "z" else None)
    attrs = {k: v for k, v in attrs.items() if isinstance(v, (str, int, float))}
    attrs.update(source="Parcels", odv_every=every, odv_ragged=ragged)
    return xr.Dataset(data, coords={"trajectory": pids, "time": times}, attrs=attrs)
