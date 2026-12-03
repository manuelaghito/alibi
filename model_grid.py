"""Concentration grid and land mask from the ocean model an OpenDrift run used.

OpenDrift records its readers in the output's global attributes ("readers",
"reader_<variable>"); the file/URL behind the land mask or current reader is
opened again with xarray (local file or THREDDS/OPeNDAP), no OpenDrift needed.
Supported: ROMS (lon_rho/lat_rho/mask_rho/h, lon_psi/lat_psi if present), and CF grids on
projection x/y with a grid_mapping, or with 1D or 2D longitude/latitude.
"""
from __future__ import annotations

import ast
import re

import numpy as np
import xarray as xr

SOURCE_VARS = ("land_binary_mask", "x_sea_water_velocity", "sea_surface_height")
VELOCITY_NAMES = ("x_sea_water_velocity", "eastward_sea_water_velocity", "sea_water_x_velocity",
                  "surface_eastward_sea_water_velocity")


def _recorded(ds, var):
    """Reader names recorded for one variable, [] if none (e.g. a constant)"""
    raw = ds.attrs.get(f"reader_{var}")
    if not isinstance(raw, str) or not raw.startswith("["):
        return []
    try:
        return [str(s) for s in ast.literal_eval(raw)]
    except (ValueError, SyntaxError):
        return []


def _is_source(name):
    return bool(re.match(r"^(/|\.|[a-zA-Z]:\\|https?://)", name)) or name.endswith((".nc", ".nc4", ".zarr"))


def model_grid_source(ds, primary_only=False):
    """The recorded file/URL of the reader giving land, else currents, else
    sea surface height; None when only names were recorded (e.g. 'roms native').
    primary_only: only the first (main) reader of each variable counts, not
    the fallbacks behind it."""
    for var in SOURCE_VARS:
        names = [n for n in _recorded(ds, var) if n != "global_landmask"]
        for name in names[:1] if primary_only else names:
            if _is_source(name):
                return name
    return None


def _find(g, standard_names=(), names=(), ndim=None):
    """First variable with one of standard_names, else one of names"""
    for n, v in g.variables.items():
        if v.attrs.get("standard_name") in standard_names and (ndim is None or v.ndim in ndim):
            return g[n]
    for n in names:
        if n in g.variables and (ndim is None or g[n].ndim in ndim):
            return g[n]
    return None


def _horizontal(var, ydim, xdim):
    """2D (y, x) slice of var: first time, depth level nearest the surface"""
    sel = {}
    for d in var.dims:
        if d in (ydim, xdim):
            continue
        coord = var[d] if d in var.coords else None
        if coord is not None and coord.ndim == 1 and np.issubdtype(coord.dtype, np.number) and d != "time":
            sel[d] = int(np.nanargmin(np.abs(coord.values)))
        else:
            sel[d] = 0
    return var.isel(sel).transpose(ydim, xdim)


def _corners_1d(c):
    mid = (c[:-1] + c[1:]) / 2
    return np.concatenate([[c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]])


def _crop(lon, lat, bounds, margin_deg, pad=2):
    if bounds is None:
        return slice(None), slice(None)
    lat_min, lat_max, lon_min, lon_max = bounds
    keep = ((lat >= lat_min - margin_deg) & (lat <= lat_max + margin_deg)
            & (lon >= lon_min - margin_deg) & (lon <= lon_max + margin_deg))
    rows, cols = np.nonzero(keep.any(axis=1))[0], np.nonzero(keep.any(axis=0))[0]
    if len(rows) == 0:
        raise SystemExit("model grid: the particles are outside the model grid")
    return (slice(max(rows.min() - pad, 0), rows.max() + pad + 1),
            slice(max(cols.min() - pad, 0), cols.max() + pad + 1))


def _roms_grid(g, bounds, margin_deg):
    # psi points sit between rho points: only interior rho cells have all 4 corners
    lon, lat = g["lon_rho"].values[1:-1, 1:-1], g["lat_rho"].values[1:-1, 1:-1]
    rs, cs = _crop(lon, lat, bounds, margin_deg)
    i0, i1, _ = rs.indices(lon.shape[0])
    j0, j1, _ = cs.indices(lon.shape[1])
    lon_rho, lat_rho = g["lon_rho"].values, g["lat_rho"].values
    lon_psi = g["lon_psi"].values if "lon_psi" in g.variables else np.zeros(0)
    lat_psi = g["lat_psi"].values if "lat_psi" in g.variables else np.zeros(0)
    if lon_psi.shape != (lon_rho.shape[0] - 1, lon_rho.shape[1] - 1) or not np.any(lon_psi):
        # missing/dummy psi (seen in subsets): means of the 4 surrounding rho points
        quad = lambda a: 0.25 * (a[:-1, :-1] + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:])
        lon_psi, lat_psi = quad(lon_rho), quad(lat_rho)
    return dict(lon=lon[rs, cs], lat=lat[rs, cs],
                lon_corner=lon_psi[i0:i1 + 1, j0:j1 + 1],
                lat_corner=lat_psi[i0:i1 + 1, j0:j1 + 1],
                sea=g["mask_rho"].values[1:-1, 1:-1][rs, cs] > 0.5,
                depth=g["h"].values[1:-1, 1:-1][rs, cs].astype(float))


def _cf_grid(g, bounds, margin_deg):
    x = _find(g, ("projection_x_coordinate", "grid_longitude"), ndim=(1,))
    y = _find(g, ("projection_y_coordinate", "grid_latitude"), ndim=(1,))
    lon = _find(g, ("longitude",), ("lon", "longitude", "nav_lon"), ndim=(1, 2))
    lat = _find(g, ("latitude",), ("lat", "latitude", "nav_lat"), ndim=(1, 2))
    mapping = None
    for v in g.variables.values():
        if v.attrs.get("grid_mapping") in g.variables:
            mapping = g[v.attrs["grid_mapping"]]
            break
    if x is not None and y is not None and mapping is not None:
        from pyproj import CRS, Transformer
        attrs = dict(mapping.attrs)
        proj4 = attrs.get("proj4") or attrs.get("proj4_string") or attrs.get("proj4text")
        crs = CRS.from_proj4(proj4) if proj4 else CRS.from_cf(attrs)
        to_lonlat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        scale = 1000.0 if x.attrs.get("units", "m") == "km" else 1.0
        xv, yv = x.values * scale, y.values * scale
        lon2, lat2 = to_lonlat.transform(*np.meshgrid(xv, yv))
        ydim, xdim = y.dims[0], x.dims[0]
        rs, cs = _crop(lon2, lat2, bounds, margin_deg)
        xc, yc = _corners_1d(xv[cs]), _corners_1d(yv[rs])
        lon_corner, lat_corner = to_lonlat.transform(*np.meshgrid(xc, yc))
        lon_c, lat_c = lon2[rs, cs], lat2[rs, cs]
    elif lon is not None and lat is not None and lon.ndim == 1:
        ydim, xdim = lat.dims[0], lon.dims[0]
        lon2, lat2 = np.meshgrid(lon.values, lat.values)
        rs, cs = _crop(lon2, lat2, bounds, margin_deg)
        lon_corner, lat_corner = np.meshgrid(_corners_1d(lon.values[cs]), _corners_1d(lat.values[rs]))
        lon_c, lat_c = lon2[rs, cs], lat2[rs, cs]
    elif lon is not None and lat is not None:
        # curvilinear without projection: corners are means of 4 centres, outer ring dropped
        ydim, xdim = lon.dims
        lon2, lat2 = lon.values, lat.values
        rs, cs = _crop(lon2[1:-1, 1:-1], lat2[1:-1, 1:-1], bounds, margin_deg)
        quad = lambda a: 0.25 * (a[:-1, :-1] + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:])
        i0, i1, _ = rs.indices(lon2.shape[0] - 2)
        j0, j1, _ = cs.indices(lon2.shape[1] - 2)
        lon_corner, lat_corner = quad(lon2)[i0:i1 + 1, j0:j1 + 1], quad(lat2)[i0:i1 + 1, j0:j1 + 1]
        lon_c, lat_c = lon2[1:-1, 1:-1][rs, cs], lat2[1:-1, 1:-1][rs, cs]
        rs, cs = slice(i0 + 1, i1 + 1), slice(j0 + 1, j1 + 1)
    else:
        raise SystemExit("model grid: no projection x/y with grid_mapping, nor longitude/latitude, in the file")

    def field(var):
        return np.asarray(_horizontal(var, ydim, xdim).isel({ydim: rs, xdim: cs}).values, dtype=float)

    land = _find(g, ("land_binary_mask",), ("mask_rho",))
    sea_area = _find(g, ("sea_binary_mask",), ("mask",))
    velocity = _find(g, VELOCITY_NAMES, ("u",))
    if land is not None and set(land.dims) >= {ydim, xdim}:
        sea = field(land) < 0.5
    elif sea_area is not None and set(sea_area.dims) >= {ydim, xdim}:
        sea = field(sea_area) > 0.5
    elif velocity is not None and set(velocity.dims) >= {ydim, xdim}:
        sea = np.isfinite(field(velocity))
    else:
        sea = np.ones(lon_c.shape, dtype=bool)
    depth_var = _find(g, ("sea_floor_depth_below_sea_level", "sea_floor_depth"), ("h", "bathymetry"))
    depth = field(depth_var) if depth_var is not None and set(depth_var.dims) >= {ydim, xdim} \
        else np.full(lon_c.shape, np.inf)
    return dict(lon=lon_c, lat=lat_c, lon_corner=np.asarray(lon_corner), lat_corner=np.asarray(lat_corner),
                sea=sea, depth=np.where(np.isfinite(depth), depth, np.inf))


def load_model_grid(source, bounds=None, margin_deg=0.2):
    """Cell centres (ny,nx), corners (ny+1,nx+1), sea mask and depth (positive
    down, inf where unknown) of the model behind `source`, cropped to bounds
    (lat_min, lat_max, lon_min, lon_max) plus margin_deg"""
    with xr.open_dataset(source, decode_times=False) as g:
        if all(v in g.variables for v in ("lon_rho", "lat_rho", "mask_rho")):
            grid, kind = _roms_grid(g, bounds, margin_deg), "ROMS"
        else:
            grid, kind = _cf_grid(g, bounds, margin_deg), "CF"
    grid["source"], grid["reader"] = source, kind
    print(f"model grid from {source} ({kind}): {grid['sea'].shape[0]}x{grid['sea'].shape[1]} cells, "
          f"{int(grid['sea'].sum())} sea", flush=True)
    return grid
