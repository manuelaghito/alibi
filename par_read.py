#!/usr/bin/env python3
"""One part of viewer_io's parallel reading of (trajectory, time) variables: rows a..b of a thinned view
of a netCDF file (row r at r0 + r * r_step, output time t at t0 + t * t_step), decoded as xarray does
(fill values NaN, scale and offset), written as float32 to stdout. A process of its own, importing
numpy and netCDF4 only (not alibi's GUI). The argument is a JSON task, see viewer_io._read_parallel.

modes: dense (the values), pack (the values inside each row's span, spans on stdin), compact (lon and
lat: per block of rows int64 [rows, values], first, length, then the packed lon and lat), active (one
byte per row: has a position)."""
import json
import sys

import netCDF4
import numpy as np

BLOCK = 25_000_000  # values decompressed at a time


def decoded(v, x):
    y = x.astype(np.float32)
    for name in ("_FillValue", "missing_value"):
        if name in v.ncattrs():
            y[np.isin(x, np.atleast_1d(v.getncattr(name)))] = np.nan
    if "scale_factor" in v.ncattrs():
        y *= np.float32(v.scale_factor)
    if "add_offset" in v.ncattrs():
        y += np.float32(v.add_offset)
    return y


def main():
    task = json.loads(sys.argv[1])
    nc = netCDF4.Dataset(task["path"])
    nc.set_auto_maskandscale(False)
    r0, rs, t0, ts, n_time = task["r0"], task["r_step"], task["t0"], task["t_step"], task["n_time"]
    a, b = task["rows"]
    mode = task["mode"]
    t_file = slice(t0, min(t0 + n_time * ts, nc.dimensions["time"].size))
    variables = [nc[name] for name in task["vars"]]
    out = sys.stdout.buffer
    if mode == "pack":
        first = np.frombuffer(sys.stdin.buffer.read(4 * (b - a)), np.int32)
        length = np.frombuffer(sys.stdin.buffer.read(4 * (b - a)), np.int32)
    t = np.arange(n_time)
    step = max(1, BLOCK // max(n_time * ts * rs, 1))
    for i in range(a, b, step):
        j = min(i + step, b)
        blocks = [decoded(v, v[r0 + i * rs:r0 + (j - 1) * rs + 1, t_file][::rs, ::ts]) for v in variables]
        if mode == "dense":
            out.write(blocks[0].data)
        elif mode == "active":
            out.write(np.isfinite(blocks[0]).any(axis=1).astype(np.uint8).data)
        elif mode == "pack":
            k = slice(i - a, j - a)
            inside = (t >= first[k, None]) & (t < first[k, None] + length[k, None])
            out.write(blocks[0][inside].data)
        else:  # compact, as viewer_io.load_compact
            lon, lat = blocks
            finite = np.isfinite(lon) & np.isfinite(lat)
            has = finite.any(axis=1)
            first_b = np.where(has, np.argmax(finite, axis=1), 0).astype(np.int32)
            last = np.where(has, n_time - 1 - np.argmax(finite[:, ::-1], axis=1), -1)
            inside = (t >= first_b[:, None]) & (t <= last[:, None])
            lon_p, lat_p = lon[inside], lat[inside]
            out.write(np.array([j - i, lon_p.size], np.int64).data)
            out.write(first_b.data)
            out.write((last - first_b + 1).astype(np.int32).data)
            out.write(lon_p.data)
            out.write(lat_p.data)
    out.flush()


if __name__ == "__main__":
    main()
