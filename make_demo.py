"""A small synthetic OpenDrift-style output to try alibi without a run of your own (alibi.py --demo writes it to
the cache folder): 5000 particles released in the open Ionian Sea, far from any coast, in the shape of
"ALIBI DEMO", drifting for 14 days in a cyclonic eddy with diffusion, mixed in the top 60 m and sinking at their
own speeds (median 40 m/day, up to 6 times faster near the eddy centre, like a whirlpool), stranded if they reach the land (GSHHG). Made up, not a model.

  python make_demo.py [out.nc]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

N, HOURS = 5000, 14 * 24
TEXT, BOX = "ALIBI\nDEMO", (16.9, 19.4, 34.3, 36.1)  # the release, over lon0, lon1, lat0, lat1
CENTRE, SPEED, KH, KZ = ((BOX[0] + BOX[1]) / 2, (BOX[2] + BOX[3]) / 2), 0.4, 20.0, 0.01  # eddy centre (the text's middle); m/s at 1 degree; m2/s
MLD, SINK = 60.0, 40.0  # mixed layer (m, mixing only above it); median sinking speed (m/day)
FUNNEL, R_FUNNEL = 5.0, 0.4  # like a whirlpool: up to 1 + FUNNEL times faster at the eddy centre, within ~R_FUNNEL deg
MAX_SINK = 175.0  # m/day: at most ~2500 m in 14 days, above the seafloor (3500-4000 m)
M_PER_DEG = 111_320.0


def text_positions(rng):
    """N points spread over the letters of TEXT, in BOX: lon, lat, and each one's letter (0, 1, ... in reading order)"""
    import matplotlib.font_manager as fm
    from scipy import ndimage
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="bold")), 100)
    im = Image.new("L", (400, 240))
    ImageDraw.Draw(im).multiline_text((200, 120), TEXT, fill=255, font=font, anchor="mm", align="center", spacing=10)
    a = np.asarray(im)
    rows, cols = np.nonzero(a > 127)
    labels, n = ndimage.label(a > 127)
    centre = np.array(ndimage.center_of_mass(a > 127, labels, range(1, n + 1)))
    order = np.lexsort((centre[:, 1], centre[:, 0] > a.shape[0] / 2))  # line, then left to right
    letter = np.empty(n + 1, int)
    letter[1 + order] = np.arange(n)
    k = rng.integers(0, rows.size, N)
    px, py = cols[k] + rng.random(N), rows[k] + rng.random(N)
    c0, c1, r0, r1 = cols.min(), cols.max() + 1, rows.min(), rows.max() + 1
    lon0, lon1, lat0, lat1 = BOX
    return (lon0 + (px - c0) / (c1 - c0) * (lon1 - lon0), lat1 - (py - r0) / (r1 - r0) * (lat1 - lat0),
            letter[labels[rows[k], cols[k]]])


def write(path):
    from roaring_landmask import RoaringLandmask
    land = RoaringLandmask.new()
    rng = np.random.default_rng(1)
    dt = 3600.0
    shape = (N, HOURS + 1)
    lon, lat, z = (np.full(shape, np.nan, np.float32) for _ in range(3))
    u, v, temp, status, age, w = (np.full(shape, np.nan, np.float32) for _ in range(6))
    start = np.zeros(N, int)
    x, y, marker = text_positions(rng)
    d = np.zeros(N)
    sink = rng.lognormal(np.log(SINK), 0.5, N) / 86400  # m/s, each its own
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
        temp[ix, k] = 15.5 - 0.6 * (y[ix] - 35.0) + 0.03 * d[ix]
        age[ix, k] = (k - start[ix]) * dt
        down = np.minimum(sink * (1 + FUNNEL * np.exp(-(r / R_FUNNEL) ** 2)), MAX_SINK / 86400)
        w[ix, k] = -down[ix]
        step = np.sqrt(2 * KH * dt)
        nx = x + (uu * dt + rng.normal(0, step, N)) / (M_PER_DEG * coslat)
        ny = y + (vv * dt + rng.normal(0, step, N)) / M_PER_DEG
        d = -np.abs(d - down * dt + rng.normal(0, np.sqrt(2 * KZ * dt), N) * (d > -MLD))
        beached = alive & land.contains_many(nx.astype(float), ny.astype(float))
        status[beached, k] = 1
        alive &= ~beached
        x, y = np.where(alive, nx, x), np.where(alive, ny, y)
    chars = TEXT.replace("\n", "")
    letters = [c if chars.count(c) == 1 else f"{c}{chars[:i + 1].count(c)}" for i, c in enumerate(chars)]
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
         "sea_water_temperature": var(temp, units="degC"),
         "terminal_velocity": var(w, units="m s-1", long_name="sinking speed, positive up"),
         "origin_marker": var(np.where(np.isnan(lon), np.nan, marker[:, None]).astype(np.float32),
                              long_name="letter the particle started in", flag_values=np.arange(len(letters), dtype=np.int32),
                              flag_meanings=" ".join(letters))},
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
