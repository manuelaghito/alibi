"""A small synthetic OpenDrift-style output to try alibi without a run of your own (alibi.py --demo writes it to
the cache folder): 5000 particles released in the middle of the North Sea in the shape of "ALIBI DEMO", drifting
for 7 days in a cyclonic eddy with diffusion and vertical mixing, stranded if they reach the land (GSHHG). Made
up, not a model.

  python make_demo.py [out.nc]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

N, HOURS = 5000, 7 * 24
TEXT, BOX = "ALIBI\nDEMO", (0.5, 6.0, 54.6, 57.6)  # the release, over lon0, lon1, lat0, lat1
CENTRE, SPEED, KH, KZ = (3.6, 56.6), 0.4, 20.0, 0.01  # eddy centre; m/s at 1 degree; m2/s
M_PER_DEG = 111_320.0


def text_positions(rng):
    """N points spread over the letters of TEXT, in BOX"""
    import matplotlib.font_manager as fm
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="bold")), 100)
    im = Image.new("L", (400, 240))
    ImageDraw.Draw(im).multiline_text((200, 120), TEXT, fill=255, font=font, anchor="mm", align="center", spacing=10)
    a = np.asarray(im)
    rows, cols = np.nonzero(a > 127)
    k = rng.integers(0, rows.size, N)
    px, py = cols[k] + rng.random(N), rows[k] + rng.random(N)
    c0, c1, r0, r1 = cols.min(), cols.max() + 1, rows.min(), rows.max() + 1
    lon0, lon1, lat0, lat1 = BOX
    return lon0 + (px - c0) / (c1 - c0) * (lon1 - lon0), lat1 - (py - r0) / (r1 - r0) * (lat1 - lat0)


def write(path):
    from roaring_landmask import RoaringLandmask
    land = RoaringLandmask.new()
    rng = np.random.default_rng(1)
    dt = 3600.0
    shape = (N, HOURS + 1)
    lon, lat, z = (np.full(shape, np.nan, np.float32) for _ in range(3))
    u, v, temp, status, age = (np.full(shape, np.nan, np.float32) for _ in range(5))
    start = np.zeros(N, int)
    x, y = text_positions(rng)
    d = np.zeros(N)
    alive = np.zeros(N, bool)
    for k in range(HOURS + 1):
        alive |= start == k
        coslat = np.cos(np.deg2rad(y))
        dx, dy = (x - CENTRE[0]) * coslat, y - CENTRE[1]
        r = np.hypot(dx, dy)
        s = SPEED * np.clip(r, 0, 1) * np.exp(-r)
        uu, vv = -s * dy / np.maximum(r, 1e-6), s * dx / np.maximum(r, 1e-6)  # counterclockwise
        ix = np.flatnonzero(alive)
        lon[ix, k], lat[ix, k], z[ix, k] = x[ix], y[ix], d[ix]
        u[ix, k], v[ix, k], status[ix, k] = uu[ix], vv[ix], 0
        temp[ix, k] = 7.5 - 0.6 * (y[ix] - 57.5) + 0.03 * d[ix]
        age[ix, k] = (k - start[ix]) * dt
        step = np.sqrt(2 * KH * dt)
        nx = x + (uu * dt + rng.normal(0, step, N)) / (M_PER_DEG * coslat)
        ny = y + (vv * dt + rng.normal(0, step, N)) / M_PER_DEG
        d = -np.abs(d + rng.normal(0, np.sqrt(2 * KZ * dt), N))
        d = np.where(d < -60, -120 - d, d)
        beached = alive & land.contains_many(nx.astype(float), ny.astype(float))
        status[beached, k] = 1
        alive &= ~beached
        x, y = np.where(alive, nx, x), np.where(alive, ny, y)
    times = pd.date_range("2024-03-01", periods=HOURS + 1, freq="h")
    var = lambda a, **attrs: (("trajectory", "time"), a, attrs)
    ds = xr.Dataset(
        {"lon": var(lon, units="degrees_east", standard_name="longitude"),
         "lat": var(lat, units="degrees_north", standard_name="latitude"),
         "z": var(z, units="m", standard_name="z", positive="up"),
         "status": var(status, flag_values=np.array([0, 1], np.int32), flag_meanings="active stranded"),
         "age_seconds": var(age, units="s"),
         "x_sea_water_velocity": var(u, units="m s-1"),
         "y_sea_water_velocity": var(v, units="m s-1"),
         "sea_water_temperature": var(temp, units="degC")},
        coords={"trajectory": np.arange(N, dtype=np.int32), "time": times},
        attrs={"title": "alibi demo (synthetic, not a model run)", "featureType": "trajectory",
               "opendrift_class": "OceanDrift", "opendrift_module": "opendrift.models.oceandrift",
               "readers": "odict_keys(['global_landmask'])", "reader_land_binary_mask": "['global_landmask']",
               "time_step_calculation": "1:00:00", "time_step_output": "1:00:00"})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path, encoding={k: {"zlib": True, "_FillValue": np.float32(np.nan)} for k in ds.data_vars})
    return path


if __name__ == "__main__":
    print(write(sys.argv[1] if len(sys.argv) > 1 else "alibi_demo.nc"))
