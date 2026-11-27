"""Single place to define the period, variables and models used in the analysis.

To add a model: add an entry to FORECASTS (and run `python download_data.py <key>`).
To leave a model out of the analysis without deleting it: remove its key from ACTIVE_FORECASTS.
"""

import pandas as pd

# ---------------------------------------------------------------------------
# Period
# ---------------------------------------------------------------------------
# Forecast initialisation times (00 and 12 UTC) that are evaluated.
INIT_START = pd.Timestamp('2020-01-01 00:00')
INIT_END = pd.Timestamp('2020-12-16 12:00')
INIT_HOURS = (0, 12)

# Lead times (hours) kept from each forecast archive.
LEAD_HOURS = [24, 48, 72, 96, 120, 144, 168, 192, 216, 240]

# Truth has to cover the last initialisation plus the longest lead.
TRUTH_START = INIT_START
TRUTH_END = INIT_END + pd.Timedelta(hours=max(LEAD_HOURS))

# ---------------------------------------------------------------------------
# Variables: short name used throughout the code -> name in the source archives
# ---------------------------------------------------------------------------
VARIABLES = {
    'temp': '2m_temperature',
    'wind': '10m_wind_speed',
}
UNITS = {'temp': 'K', 'wind': 'm/s'}
VAR_LABELS = {'temp': '2m temperature', 'wind': '10m windspeed'}   # used on figure axes

# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------
DATA_DIR = 'data'

_WB2 = 'gs://weatherbench2/datasets'
_HRES_URL = f'{_WB2}/hres/2016-2022-0012-240x121_equiangular_with_poles_conservative.zarr'

# Every entry below (truth or forecast) takes the same keys:
#   source     gs:// zarr URL (read anonymously), local .zarr directory, local .nc file,
#              or a glob of .nc files (e.g. 'my_runs/run_a_*.nc')
#   label      name shown in figures
#   color      fill colour in figures (forecasts only)
# Optional, for files that are not laid out like WeatherBench2:
#   variables  {short var: name in the file}, e.g. {'temp': 't2m', 'wind': 'ws10'}.
#              A 2-tuple of names means "wind speed from components": {'wind': ('u10', 'v10')}.
#              Note: that computes speed on the file's own grid, which differs from computing it
#              at high resolution and then regridding.
#   rename     {name in file: standard name} for coordinates. Standard names are
#              time (= initialisation time), prediction_timedelta, latitude, longitude.
#              e.g. {'lat': 'latitude', 'lon': 'longitude', 'init_time': 'time', 'lead_time': 'prediction_timedelta'}
#   lead_units unit of integer lead times in the file ('h' by default; e.g. 'D' or 'm').
#              Ignored when leads are stored as timedeltas.
# Latitude order, longitude convention (-180..180 or 0..360) and dimension order are fixed
# automatically. The grid itself must match the reference grid; no regridding is done.
#
# Example: one of your own runs
#   'my_run_a': dict(source='runs/run_a.nc', label='My run A', color='#AA4499',
#                    variables={'temp': 't2m', 'wind': ('u10', 'v10')},
#                    rename={'init_time': 'time', 'lead_time': 'prediction_timedelta'}),

# Ground truths. `lead_hours=0` takes the analysis (t=0) step out of a forecast archive.
TRUTHS = {
    'era5': dict(
        source=f'{_WB2}/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr',
        label='ERA5',
    ),
    'hres_t0': dict(
        source=_HRES_URL,
        lead_hours=0,
        label='IFS HRES t=0',
    ),
}

# Forecast models. `source` is a gs:// URL (read anonymously) or a local zarr path.
# `label` and `color` are what figures show.
FORECASTS = {
    'hres': dict(
        source=_HRES_URL,
        label='IFS HRES',
        color='#DDDDDD',
    ),
    'pangu': dict(
        source=f'{_WB2}/pangu_hres_init/2020_0012_240x121_equiangular_with_poles_conservative.zarr',
        label='Pangu-Weather',
        color='#99DDFF',
    ),
    'graphcast_wb2': dict(
        source=f'{_WB2}/graphcast_hres_init/2020/date_range_2019-11-16_2021-02-01_12_hours-240x121_equiangular_with_poles_conservative.zarr',
        label='GraphCast - WB2',
        color='#E1BA6A',
    ),
    'graphcast_me': dict(
        source='graphcast_2020_1p5deg_final.zarr',   # own run, 72 h lead only
        label='GraphCast - Me',
        color='#40B0A6',
    ),
}

# Which forecasts the analysis uses, in display order.
ACTIVE_FORECASTS = ['hres', 'graphcast_me', 'graphcast_wb2']

# Every downloaded field is checked against (and snapped to) this grid.
REFERENCE_GRID = 'era5'

# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
# Model the others are compared against (% difference, significance tests).
# Any key of FORECASTS, or None for comparisons without a baseline.
DEFAULT_REFERENCE = 'hres'

# Regions: lat=(lo, hi), lon=(lo, hi) in degrees, bounds inclusive, longitude 0..360.
# lo > hi means the box wraps: lat >= lo OR lat <= hi (same for lon).
# Missing lat / lon = no restriction. Order here = order in tables and scorecards.
REGIONS = {
    'Northern Hemisphere': dict(lat=(20, 91)),
    'Southern Hemisphere': dict(lat=(-91, -20)),
    'Tropics':             dict(lat=(-20, 20)),
    'Extra-Tropics':       dict(lat=(20, -20)),
    'Arctic':              dict(lat=(60, 91)),
    'Antarctic':           dict(lat=(-91, -60)),
    'Europe':              dict(lat=(35, 75), lon=(347.5, 42.5)),
    'North America':       dict(lat=(25, 60), lon=(240, 285)),
    # NB: kept as in the original code; WeatherBench2 uses lat 25-65, lon 290-350.
    'North Atlantic':      dict(lat=(25, 60), lon=(290, 340)),
    # WeatherBench2 definition (145E-130W). The original code had lon=(310, 145), which wraps
    # through 0 and covers the Atlantic/Europe/Asia instead, so its North Pacific numbers differ.
    'North Pacific':       dict(lat=(25, 60), lon=(145, 230)),
    'East Asia':           dict(lat=(25, 60), lon=(102.5, 150)),
    'AusNZ':               dict(lat=(-45, -12.5), lon=(120, 175)),
    'Global':              dict(),
}
