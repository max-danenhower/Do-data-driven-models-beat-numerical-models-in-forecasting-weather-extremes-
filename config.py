"""Single place to define the period, variables and models used in the analysis.

To add a model: add an entry to FORECASTS (and run `python download_data.py <key>`).
To leave a model out of the analysis without deleting it: remove its key from ACTIVE_FORECASTS.
"""

import os

import pandas as pd

# ---------------------------------------------------------------------------
# Period: '2022-2024' (operational AIFS / GraphCast / IFS from Earthmover, ERA5 truth)
#      or '2020'      (original WeatherBench2 setup)
# Picks the init times, lead times, data folder and models below.
# ---------------------------------------------------------------------------
#      or '2023-2024' (same data, 2022 left out: AIFS was trained on data up to 2022)
#      or '2024'      (same data, 2024 inits only: for the FCN3 20-member ensemble mean)
PERIOD = os.environ.get('ESM_PERIOD', '2023-2024')   # env var ESM_PERIOD overrides
OPERATIONAL = PERIOD in ('2022-2024', '2023-2024', '2024')   # the Earthmover setup (AIFS / GraphCast / IFS)

# Forecast initialisation times (00 and 12 UTC) that are evaluated.
if OPERATIONAL:
    INIT_START = pd.Timestamp(f'{PERIOD[:4]}-01-01 00:00')
    INIT_END = pd.Timestamp('2024-12-16 00:00')
    LEAD_HOURS = [24, 72, 120, 168, 240]          # lead times (hours) kept from each archive
elif PERIOD == '2020':
    INIT_START = pd.Timestamp('2020-01-01 00:00')
    INIT_END = pd.Timestamp('2020-12-16 12:00')
    LEAD_HOURS = [24, 48, 72, 96, 120, 144, 168, 192, 216, 240]
else:
    raise ValueError(f'unknown PERIOD {PERIOD!r}')
INIT_HOURS = (0, 12)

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
DATA_DIR = 'data/data_2022-2024' if OPERATIONAL else f'data/data_{PERIOD}'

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

# --- 2022-2024 ---------------------------------------------------------------
# Written by download_earthmover.py (Earthmover/Arraylake, regridded to 1.5 deg with WB2's
# ConservativeRegridder); `source` just points at those files. ifs_op 2022 was appended from
# WB2 HRES (same model; error vs ERA5 checked continuous across 2022/2023).
_EM = 'data/data_2022-2024'
TRUTHS_2022_2024 = {
    'era5': dict(source=f'{_EM}/era5_*.nc', label='ERA5'),
}
FORECASTS_2022_2024 = {
    # map_color: used on the best-model maps instead of `color` (gray there = not significant)
    'ifs_op': dict(source=f'{_EM}/ifs_op_*.nc', label='IFS HRES', color='#DDDDDD', map_color='#D62728'),
    'aifs': dict(source=f'{_EM}/aifs_*.nc', label='AIFS', color='#44AA99', map_color='#1F5FBF'),
    'graphcast_op': dict(source=f'{_EM}/graphcast_op_*.nc', label='GraphCast', color='#E1BA6A',
                         map_color='#F2B701'),
    # FourCastNet3, own run, already regridded to 1.5 deg (WB2 ConservativeRegridder; wind speed
    # computed at 0.25 deg before regridding). Inits 2023-01-01 .. 2024-12-16 only: with
    # PERIOD='2022-2024' the comparison drops to the common (2023-2024) inits.
    # GraphCast Operational, own run (earth2studio, initialised from WB2 HRES t=0, regridded like
    # fcn3). 2022 only (inits 2022-01-01 .. 2022-12-16), so it is usable with PERIOD='2022-2024'
    # and not with '2023-2024'. Cross-checked against graphcast_op by test_graphcast_2022.py.
    'graphcast_hres': dict(source=f'{_EM}/graphcast_2022_1p5deg.zarr', label='GraphCast (own run)',
                           color='#88CCEE', map_color='#17BECF'),
    'fcn3': dict(source=f'{_EM}/fcn3_2023_2024_1p5deg.zarr', label='FourCastNet3', color='#AA4499',
                 map_color='#2CA02C'),
    # FourCastNet3 20-member ensemble, own run (earth2studio, ERA5 init), regridded like fcn3 (wind
    # speed per member at 0.25 deg, then regridded). Inits 2024-01-01 .. 2024-12-16 only: use
    # PERIOD='2024'. All members: fcn3_ens_2024_members_1p5deg.zarr (used directly by
    # Evaluation_ensemble_probability.py). Means of member subsets are written by
    # make_fcn3_member_means.py; listed here from small to large ensemble.
    'fcn3_ens_m0': dict(source=f'{_EM}/fcn3_ens_2024_mean_m0-0_1p5deg.zarr',
                        label='FCN3 member 0', color='#999933', map_color='#7F7F7F'),
    'fcn3_ens_m18_19': dict(source=f'{_EM}/fcn3_ens_2024_mean_m18-19_1p5deg.zarr',
                            label='FCN3-ENS-2 (m18-19)', color='#882255', map_color='#E377C2'),
    'fcn3_ens_m15_17': dict(source=f'{_EM}/fcn3_ens_2024_mean_m15-17_1p5deg.zarr',
                            label='FCN3-ENS-3 (m15-17)', color='#DDCC77', map_color='#BCBD22'),
    'fcn3_ens_m10_14': dict(source=f'{_EM}/fcn3_ens_2024_mean_m10-14_1p5deg.zarr',
                            label='FCN3-ENS-5 (m10-14)', color='#117733', map_color='#2CA02C'),
    'fcn3_ens_m0_9': dict(source=f'{_EM}/fcn3_ens_2024_mean_m0-9_1p5deg.zarr',
                          label='FCN3-ENS-10 (m0-9)', color='#88CCEE', map_color='#17BECF'),
    'fcn3_ens_m10_19': dict(source=f'{_EM}/fcn3_ens_2024_mean_m10-19_1p5deg.zarr',
                            label='FCN3-ENS-10 (m10-19)', color='#332288', map_color='#8C564B'),
    # mean of all 20 members (same as the mean of the members file, checked to 1e-4)
    'fcn3_ens': dict(source=f'{_EM}/fcn3_ens_2024_ensmean_1p5deg.zarr', label='FCN3-ENS-20',
                     color='#CC6677', map_color='#9467BD'),
}

# --- 2020 -------------------------------------------------------------------
# Ground truths. `lead_hours=0` takes the analysis (t=0) step out of a forecast archive.
TRUTHS_2020 = {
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
FORECASTS_2020 = {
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

if OPERATIONAL:
    TRUTHS, FORECASTS = TRUTHS_2022_2024, FORECASTS_2022_2024
    # Which forecasts the analysis uses, in display order.
    ACTIVE_FORECASTS = (['ifs_op', 'aifs', 'graphcast_op', 'fcn3_ens'] if PERIOD == '2024'
                        else ['ifs_op', 'aifs', 'graphcast_op', 'fcn3'])
else:
    TRUTHS, FORECASTS = TRUTHS_2020, FORECASTS_2020
    ACTIVE_FORECASTS = ['hres', 'graphcast_me', 'graphcast_wb2']

# Every downloaded field is checked against (and snapped to) this grid.
REFERENCE_GRID = 'era5'

# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
# Model the others are compared against (% difference, significance tests).
# Any key of FORECASTS, or None for comparisons without a baseline.
DEFAULT_REFERENCE = 'ifs_op' if OPERATIONAL else 'hres'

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
