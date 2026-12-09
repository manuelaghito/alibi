"""LADIM output (ragged particle_instance files) as an OpenDrift-like dataset.

LADIM writes X/Y as fractional ROMS rho-point indices (rho point i at X = i),
Z as depth (positive down) and one row per active particle per output time,
with pid as the particle's identity. The viewer wants (trajectory, time)
arrays, so this reads the chosen times and puts each instance in row pid.
"""
from __future__ import annotations

from pathlib import Path

import netCDF4
import numpy as np

INSTANCE_DIM = "particle_instance"
COORD_VARS = ("pid", "X", "Y", "Z", "super")
UNWRITTEN_F4 = np.float32(netCDF4.default_fillvals["f4"])


def ladim_files(path) -> list:
    """The LADIM files behind path (a file, a folder of them, or a glob
    pattern such as 'raw__00[0-2]?.nc'), [] if it isn't LADIM"""
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.nc"))
    elif any(c in str(path) for c in "*?["):
        files = sorted(path.parent.glob(path.name))
    else:
        files = [path]
    if not files or files[0].suffix not in (".nc", ".nc4"):
        return []
    try:
        with netCDF4.Dataset(files[0]) as d:
            return files if INSTANCE_DIM in d.dimensions and "pid" in d.variables else []
    except OSError:
        return []


def _read_file(f, entries, names, every, pid0):
    """(output time j, rows, [values of each of names]) of each (j, i0, i1) of entries in file f"""
    with netCDF4.Dataset(f) as d:
        d.set_auto_mask(False)  # masked arrays made the reads ~15x slower; unwritten values: below
        for j, i0, i1 in entries:
            pid = d["pid"][i0:i1].astype(np.int64)
            keep = pid % every == 0 if every > 1 else slice(None)
            rows = (pid[keep] - pid0) // every
            values = []
            for n in names:
                v = np.asarray(d[n][i0:i1], dtype=np.float32)[keep]
                v[v == UNWRITTEN_F4] = np.nan
                values.append(v)
            yield j, rows, values


def _read_files_parallel(by_file, names, every, pid0, out, seen) -> bool:
    """_read_file of the files in processes of their own (this module run as a script; reading is
    decompression, one core each), viewer_io.CORES at a time, into out and seen; False when not worth
    it (one file) or a reader failed, out and seen then to be filled again"""
    import json
    import subprocess
    import sys
    from concurrent.futures import ThreadPoolExecutor
    import os
    from viewer_io import CORES
    readers = int(os.environ.get("ALIBI_LADIM_READERS", CORES))  # 1: no reader processes
    if readers < 2 or len(by_file) < 2:
        return False

    def read_exact(pipe, n):
        buf = bytearray(n)
        view, pos = memoryview(buf), 0
        while pos < n:
            got = pipe.readinto(view[pos:])
            if not got:
                return None
            pos += got
        return buf

    def one(item):
        f, entries = item
        task = dict(file=str(f), entries=entries, names=names, every=every, pid0=pid0)
        proc = subprocess.Popen([sys.executable, __file__, json.dumps(task)], stdout=subprocess.PIPE,
                                stdin=subprocess.DEVNULL, bufsize=0)
        ok = True
        for _ in entries:
            head = read_exact(proc.stdout, 16)
            if head is None:
                ok = False
                break
            j, n = (int(x) for x in np.frombuffer(head, np.int64))
            data = read_exact(proc.stdout, 8 * n + 4 * n * len(names))
            if data is None:
                ok = False
                break
            rows = np.frombuffer(data, np.int64, n)
            seen[rows] = True
            for k, name in enumerate(names):
                out[name][rows, j] = np.frombuffer(data, np.float32, n, 8 * n + 4 * n * k)
        return proc.wait() == 0 and ok

    print(f"LADIM: reading the files {readers} at a time", flush=True)
    with ThreadPoolExecutor(readers) as pool:
        ok = all(list(pool.map(one, by_file.items())))
    if not ok:
        print("LADIM: parallel read failed, reading the files in this process instead", flush=True)
        for a in out.values():
            a[:] = np.nan
        seen[:] = False
    return ok


def _serve(task):
    """the reader process of _read_files_parallel: _read_file's results to stdout"""
    import sys
    stdout = sys.stdout.buffer
    for j, rows, values in _read_file(task["file"], task["entries"], task["names"], task["every"], task["pid0"]):
        stdout.write(np.array([j, len(rows)], np.int64).data)
        stdout.write(np.ascontiguousarray(rows, dtype=np.int64).data)
        for v in values:
            stdout.write(np.ascontiguousarray(v, dtype=np.float32).data)
    stdout.flush()


def open_ladim(path, *, step_hours: float = 1, every: int = 1, grid_file: str = None,
               start=None, end=None) -> xr.Dataset:
    """Dataset with dims (trajectory, time): lon, lat, z (negative down), super
    (x every, individuals) and the files' other per-instance variables.
    step_hours: keep one output time per step; every: keep particles with
    pid % every == 0 (super scaled up to keep totals); start/end: time window
    (dates or datetimes, end included)."""
    import xarray as xr
    from scipy.ndimage import map_coordinates
    if grid_file is None:
        from viewer_io import _norkyst_grid_path
        grid_file = _norkyst_grid_path()
        print("LADIM: no --grid-file, assuming the run used the Norkyst v3 grid", flush=True)
    files = ladim_files(path)
    if not files:
        raise SystemExit(f"{path}: not a LADIM output file or folder")

    to_s = lambda t: None if t is None else int(np.datetime64(t, "s").astype(np.int64))
    t_start, t_end = to_s(start), to_s(end)
    index, max_pid, units, extras, per_particle = [], 0, None, [], []
    for f in files:
        with netCDF4.Dataset(f) as d:
            times = d["time"][:].astype(np.int64)
            if (t_start is not None and times[-1] < t_start) or (t_end is not None and times[0] > t_end):
                continue
            counts = d["particle_count"][:].astype(np.int64)
            offsets = np.concatenate([[0], np.cumsum(counts)])
            units = units or d["time"].units
            for k, t in enumerate(times):
                if (t_start is None or t >= t_start) and (t_end is None or t <= t_end):
                    index.append((int(t), f, offsets[k], offsets[k + 1]))
            max_pid = max(max_pid, d.dimensions["particle"].size - 1)
            last_file = f
            if not extras:
                extras = [n for n, v in d.variables.items()
                          if v.dimensions == (INSTANCE_DIM,) and n not in COORD_VARS]
                per_particle = [n for n, v in d.variables.items() if v.dimensions == ("particle",)]
    if not index:
        raise SystemExit(f"{path}: no LADIM output times between {start} and {end}")
    t0 = index[0][0]
    step_s = step_hours * 3600
    index = [e for e in index if (e[0] - t0) % step_s == 0]

    # pids are given in release order: nothing below the lowest pid alive at the first time
    _, f0, i0, i1 = index[0]
    with netCDF4.Dataset(f0) as d:
        pid0 = int(d["pid"][i0:i1].min()) if i1 > i0 else max_pid
    pid0 = -(-pid0 // every) * every
    n_rows, n_t = (max_pid - pid0) // every + 1, len(index)
    names = ["X", "Y", "Z", "super"] + extras
    n_bytes = len(names) * n_rows * n_t * 4
    print(f"LADIM: {len({e[1] for e in index})} file(s), {n_t} output times (every {step_hours} h), "
          f"particles 1 in {every}: {n_rows} rows, {len(names)} variables "
          f"({n_bytes / 1e9:.1f} GB)", flush=True)
    from viewer_io import check_load_memory
    # the arrays are copied once while trimming unused rows
    check_load_memory(2 * n_bytes, step_hours=step_hours, output_hours=(index[1][0] - t0) / 3600
                      if n_t > 1 else step_hours, every=every, what="the LADIM output")
    # column-major: each output time is written as one contiguous column (~10x faster than row-major)
    out = {n: np.full((n_rows, n_t), np.nan, dtype=np.float32, order="F") for n in names}
    seen = np.zeros(n_rows, dtype=bool)
    by_file = {}
    for j, (_, f, i0, i1) in enumerate(index):
        by_file.setdefault(f, []).append((j, int(i0), int(i1)))
    if not _read_files_parallel(by_file, names, every, pid0, out, seen):
        for f, entries in by_file.items():
            for j, rows, values in _read_file(f, entries, names, every, pid0):
                seen[rows] = True
                for n, v in zip(names, values):
                    out[n][rows, j] = v
    with netCDF4.Dataset(last_file) as d:
        per = {n: np.asarray(d[n][pid0::every]) for n in per_particle}

    rows = np.nonzero(seen)[0]
    out = {n: a[rows] for n, a in out.items()}
    with xr.open_dataset(grid_file) as g:
        lon_rho, lat_rho = g["lon_rho"].values, g["lat_rho"].values
        sea = g["mask_rho"].values > 0.5
    x, y = out.pop("X"), out.pop("Y")
    ok = np.isfinite(x)
    if ok.any() and (np.nanmax(x) > sea.shape[1] - 0.5 or np.nanmax(y) > sea.shape[0] - 0.5):
        raise SystemExit(f"LADIM: X/Y up to {np.nanmax(x):.0f}/{np.nanmax(y):.0f} are outside "
                         f"{Path(grid_file).name} ({sea.shape[1]} x {sea.shape[0]} cells): give the run's grid with --grid-file")
    lon, lat = np.full(x.shape, np.nan, np.float32), np.full(x.shape, np.nan, np.float32)
    coords = np.vstack([y[ok], x[ok]])
    from concurrent.futures import ThreadPoolExecutor
    from viewer_io import CORES
    lon_ok, lat_ok = np.empty(coords.shape[1], np.float32), np.empty(coords.shape[1], np.float32)

    def interp(c0):  # map_coordinates releases the GIL
        c = coords[:, c0:c0 + step]
        lon_ok[c0:c0 + step] = map_coordinates(lon_rho, c, order=1, mode="nearest")
        lat_ok[c0:c0 + step] = map_coordinates(lat_rho, c, order=1, mode="nearest")

    step = max(1, -(-coords.shape[1] // CORES))
    with ThreadPoolExecutor(CORES) as pool:
        list(pool.map(interp, range(0, coords.shape[1], step)))
    lon[ok], lat[ok] = lon_ok, lat_ok
    on_sea = sea[np.clip(np.rint(y[ok]).astype(int), 0, sea.shape[0] - 1),
                 np.clip(np.rint(x[ok]).astype(int), 0, sea.shape[1] - 1)].mean()
    print(f"LADIM: positions on {Path(grid_file).name}, {100 * on_sea:.3f} % on sea cells", flush=True)
    if on_sea < 0.99:
        print("LADIM: WARNING many particles on land: wrong grid? give the run's grid with --grid-file", flush=True)

    dims = ("trajectory", "time")
    data = {"lon": (dims, lon), "lat": (dims, lat),
            "z": (dims, -out.pop("Z"), {"units": "m", "positive": "up"}),
            "super": (dims, out.pop("super") * np.float32(every), {"units": "individuals"})}
    data.update({n: (dims, a) for n, a in out.items()})
    data.update({n: (("trajectory",), a[rows]) for n, a in per.items() if a.size >= rows.max() + 1})
    times = netCDF4.num2date([e[0] for e in index], units, only_use_cftime_datetimes=False,
                             only_use_python_datetimes=True)
    return xr.Dataset(
        data, coords={"time": np.array(times, dtype="datetime64[ns]"), "trajectory": pid0 + rows * every},
        attrs={"source": "LADIM", "ladim_files": f"{index[0][1]} .. {index[-1][1].name}",
               "reader_land_binary_mask": str([str(grid_file)])})


if __name__ == "__main__":
    import json
    import sys
    _serve(json.loads(sys.argv[1]))
