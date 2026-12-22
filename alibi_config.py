"""Site settings of the viewer: data paths, THREDDS URLs, cache folder.

Read from a TOML file: --config FILE, else $ALIBI_CONFIG, else
~/.config/alibi/config.toml if there (the old names OPENDRIFT_VIEWER_CONFIG and
~/.config/opendrift_viewer/ still work). Keys missing from the file keep DEFAULTS,
which need no local data (grids come from THREDDS). config/example.toml lists every key;
"""
from __future__ import annotations

import copy
import os
import tomllib

ENV_VAR = "ALIBI_CONFIG"
OLD_ENV_VAR = "OPENDRIFT_VIEWER_CONFIG"  # before the rename to alibi
USER_FILE = os.path.join(os.path.expanduser("~"), ".config", "alibi", "config.toml")
OLD_USER_FILE = os.path.join(os.path.expanduser("~"), ".config", "opendrift_viewer", "config.toml")
_OLD_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "opendrift_viewer")

# "" = not available here
DEFAULTS = {
    "grids": {
        "norkyst": "",          # Norkyst v3 ROMS grid file (lon/lat/mask_rho/h); else downloaded from thredds.norkyst
        "topaz5": "",           # TOPAZ5 static grid (x, y, latitude, longitude, model_depth); else from thredds.topaz5
        "havtrykk_depth": "",   # depth file of the havtrykk grid (needs data.skip_dir too)
        "norkyst_interpolator_pickle": "",  # skip's lon/lat -> Norkyst index interpolator, else fitted here
    },
    "data": {
        "norkyst_his_dir": "",  # Norkyst history files <dir>/<year>/norkyst_800m_his.nc4_..., for the currents
        "norkyst_daily_dir": "",  # Norkyst daily means <dir>/<year>/norkyst_800m_avg.nc4_<YYYYMMDD>12 (skip runs)
        "topaz5_daily_dir": "",  # TOPAZ5 daily files <dir>/topaz5_phy_<YYYY-MM-DD>.nc (skip's mirror); "" = thredds
        "steam_file": "",       # STEAM SCRUB_W_OPEN emissions, for --show-steam
        "skip_dir": "",         # the skip code folder: havtrykk/topaz5 grids, skip's relative reader paths
    },
    "thredds": {
        "norkyst": "https://thredds.met.no/thredds/dodsC/fou-hi/norkystv3_800m_m00_be",
        "topaz5": "https://thredds.met.no/thredds/dodsC/cmems/topaz5phy/cmems_mod_arc_phy_anfc_topaz5_P1D-m.ncml",
        "topaz4": "https://thredds.met.no/thredds/dodsC/topaz/dataset-topaz4-arc-myoceanv2-be",
        "retry_waits_s": [0, 10, 30, 60],  # before each try; a sleeping server often answers the 2nd or 3rd
    },
    "cache": {
        # downloaded grids; concentration caches of read-only outputs (the old folder if it is there)
        "dir": _OLD_CACHE if os.path.isdir(_OLD_CACHE) else "~/.cache/alibi",
        # the viewer's concentration caches: "output" next to the run's files, "local" in dir above,
        # "auto" local when the run's folder is on a network filesystem (NFS, GPFS...), else next to it
        "concentration": "auto",
    },
    "performance": {
        "cores": 0,  # processes reading the particles, threads building the concentration maps; 0: half the CPUs, at most 8
    },
    "land": {
        "coarse_around_deg": 10,  # coarse GSHHG land in a lon/lat box this many degrees beyond the particles east-west, half north-south (from 45: a circle around them); 0: none
    },
}

_settings = None
_source = None


def load(path: str = None) -> dict:
    """Read the settings (path, else $ALIBI_CONFIG, else USER_FILE if there) over DEFAULTS"""
    global _settings, _source
    path = (path or os.environ.get(ENV_VAR) or os.environ.get(OLD_ENV_VAR)
            or next((f for f in (USER_FILE, OLD_USER_FILE) if os.path.isfile(f)), None))
    settings = copy.deepcopy(DEFAULTS)
    if path:
        path = os.path.expanduser(path)
        if not os.path.isfile(path):
            raise SystemExit(f"config file {path} not found")
        with open(path, "rb") as fh:
            user = tomllib.load(fh)
        for section, values in user.items():
            if section not in settings or not isinstance(values, dict):
                raise SystemExit(f"{path}: unknown section [{section}] (known: {', '.join(settings)})")
            unknown = set(values) - set(settings[section])
            if unknown:
                raise SystemExit(f"{path}: unknown key(s) in [{section}]: {', '.join(sorted(unknown))}")
            settings[section].update(values)
    for section in settings.values():
        for key, value in section.items():
            if isinstance(value, str) and value.startswith("~"):
                section[key] = os.path.expanduser(value)
    _settings, _source = settings, path
    return settings


def settings() -> dict:
    return _settings if _settings is not None else load()


def source() -> str:
    """The file the settings came from, None for the defaults"""
    settings()
    return _source
