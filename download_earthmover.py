"""Download AIFS / GraphCast / IFS-HRES forecasts and ERA5 from Earthmover (Arraylake),
regridded on the fly to the WeatherBench2 1.5 deg grid (240x121, equiangular with poles).

Run in the `earthmover` conda env (Python 3.12, arraylake >= 1.9, weatherbench2), not
`weatherbench`. Log in once with `arraylake auth login`.

Usage:
    python -u download_earthmover.py --dry-run          # show what would be fetched
    python -u download_earthmover.py                    # all sources, concurrently
    python -u download_earthmover.py aifs era5          # only these sources
    python -u download_earthmover.py --finalize-only    # just rebuild data/<key>_<var>.nc from parts

Per (init time, lead) the script reads the 0.25 deg u10, v10 and t2m maps, computes wind
speed at 0.25 deg, regrids both fields with weatherbench2's ConservativeRegridder (the same
method as the WB2 1.5 deg stores; validated against WB2 ERA5 to < 1e-3 K) and keeps only the
1.5 deg result. Each source runs in its own thread with its own pool of workers. ERA5 is
limited by per-request latency rather than bandwidth, so it runs alongside the forecasts.

Output:
  data/earthmover_parts/<key>/<YYYY-MM>.nc   one file per month; existing parts are skipped,
                                             so an interrupted run resumes where it stopped
  data/<key>_temp.nc, data/<key>_wind.nc     final files in the layout data.py reads, written
                                             once every month of a source is present
Forecast init times the archive does not have are left out of the time axis and reported.
"""

import argparse
import glob
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr
from arraylake import Client
from weatherbench2 import regridding

import config
import data

# ---------------------------------------------------------------------------
# What to fetch
# ---------------------------------------------------------------------------
INIT_HOURS = (0, 12)
LEAD_HOURS = [24, 72, 120, 168, 240]

MLWP_REPO = 'national-taiwan-university/mlwp-forecast-archive-subscription'
ERA5_REPO = 'earthmover-public/era5'

# key -> archive group and init-time period. Keys are distinct from the WB2 ones in config.py.
FORECASTS = {
    'aifs':         dict(group='aifs-single/hres', start='2022-01-01 00:00', end='2024-12-31 12:00'),
    'graphcast_op': dict(group='graphcast/hres',   start='2022-01-01 00:00', end='2024-12-31 12:00'),
    'ifs_op':       dict(group='ifs-hres/hres',    start='2023-01-01 00:00', end='2024-12-31 12:00'),
}
# Truth covers every 00/12 UTC valid time from the first init to the last init + longest lead.
ERA5 = {'era5': dict(group='single/spatial',
                        start='2022-01-01 00:00',
                        end=str(pd.Timestamp('2024-12-31 12:00') + pd.Timedelta(hours=max(LEAD_HOURS))))}

FORECAST_NAMES = dict(u='10m_u_component_of_wind', v='10m_v_component_of_wind', t='2m_temperature')
ERA5_NAMES = dict(u='u10', v='v10', t='t2m')
OUT_NAMES = {'temp': config.VARIABLES['temp'], 'wind': config.VARIABLES['wind']}

PARTS_DIR = os.path.join('data', 'earthmover_parts')   # final files go to config.DATA_DIR
RETRIES = 4

TARGET_LON = regridding.longitude_values(regridding.LongitudeScheme.START_AT_ZERO, 240)
TARGET_LAT = regridding.latitude_values(regridding.LatitudeSpacing.EQUIANGULAR_WITH_POLES, 121)
TARGET_GRID = regridding.Grid.from_degrees(lon=TARGET_LON, lat=TARGET_LAT)

_print_lock = threading.Lock()


def log(key, msg):
    with _print_lock:
        print(f'[{time.strftime("%H:%M:%S")}] {key:12s} {msg}', flush=True)


# ---------------------------------------------------------------------------
# Reading + regridding one map set
# ---------------------------------------------------------------------------
class Source:
    """One archive group, opened lazily, with its regridder."""

    def __init__(self, key, store, spec, names, is_forecast):
        self.key, self.names, self.is_forecast = key, names, is_forecast
        ds = xr.open_zarr(store, group=spec['group'], consolidated=False, chunks=None)
        self.ds = ds[[names['u'], names['v'], names['t']]]
        self.time_dim = 'init_time' if is_forecast else 'valid_time'
        self.available = pd.DatetimeIndex(ds[self.time_dim].values)
        src_grid = regridding.Grid.from_degrees(lon=ds.longitude.values, lat=np.sort(ds.latitude.values))
        self.regridder = regridding.ConservativeRegridder(src_grid, TARGET_GRID)
        wanted = pd.date_range(spec['start'], spec['end'], freq='12h')
        self.wanted = wanted[wanted.hour.isin(INIT_HOURS)]

    def fetch(self, when, lead_h=None):
        """Return {'temp': (lon, lat), 'wind': (lon, lat)} float32 arrays on the 1.5 deg grid."""
        sel = {self.time_dim: when}
        if lead_h is not None:
            sel['lead_time'] = pd.Timedelta(hours=lead_h)
        for attempt in range(RETRIES):
            try:
                f = self.ds.sel(**sel).load().sortby('latitude')
                break
            except Exception as e:   # network hiccups: back off and retry
                if attempt == RETRIES - 1:
                    raise
                log(self.key, f'retry {attempt + 1} for {when} +{lead_h}h: {e!r}')
                time.sleep(5 * 2 ** attempt)
        fine = xr.Dataset({
            'temp': f[self.names['t']],
            'wind': np.hypot(f[self.names['u']], f[self.names['v']]),
        })
        coarse = self.regridder.regrid_dataset(fine)
        return {v: coarse[v].transpose('longitude', 'latitude').values.astype('float32') for v in ('temp', 'wind')}


# ---------------------------------------------------------------------------
# One month -> one part file
# ---------------------------------------------------------------------------
def write_month(src, times, pool, out):
    leads = LEAD_HOURS if src.is_forecast else [None]
    tasks = [(t, l) for t in times for l in leads]
    results = list(pool.map(lambda tl: src.fetch(*tl), tasks))

    shape = (len(times), len(LEAD_HOURS), TARGET_LON.size, TARGET_LAT.size) if src.is_forecast \
        else (len(times), TARGET_LON.size, TARGET_LAT.size)
    arrays = {v: np.empty(shape, dtype='float32') for v in ('temp', 'wind')}
    for (t, l), r in zip(tasks, results):
        ti = times.get_loc(t)
        idx = (ti, LEAD_HOURS.index(l)) if src.is_forecast else (ti,)
        for v in arrays:
            arrays[v][idx] = r[v]

    dims = ('time', 'prediction_timedelta', 'longitude', 'latitude') if src.is_forecast \
        else ('time', 'longitude', 'latitude')
    coords = dict(time=times.values, longitude=TARGET_LON, latitude=TARGET_LAT)
    if src.is_forecast:
        coords['prediction_timedelta'] = np.array(LEAD_HOURS, dtype='int32')
    ds = xr.Dataset({OUT_NAMES[v]: (dims, arrays[v]) for v in arrays}, coords=coords)

    n_nan = {OUT_NAMES[v]: int(np.isnan(arrays[v]).sum()) for v in arrays}
    tmean = float(np.nanmean(arrays['temp']))
    if not 230 < tmean < 310:
        log(src.key, f'WARNING {os.path.basename(out)}: mean 2m temperature {tmean:.1f} -- not Kelvin?')
    tmp = out + '.part'
    ds.to_netcdf(tmp)
    os.replace(tmp, out)   # only complete parts get the final name
    return len(tasks) * 3, n_nan


def run_source(src, workers, dry_run):
    have = src.wanted[src.wanted.isin(src.available)]
    missing = src.wanted[~src.wanted.isin(src.available)]
    if len(missing):
        log(src.key, f'{len(missing)} wanted times not in the archive (left out): '
                     f'{", ".join(str(t) for t in missing[:10])}{" ..." if len(missing) > 10 else ""}')
    months = have.to_period('M').unique()
    per_time = len(LEAD_HOURS) * 3 if src.is_forecast else 3
    todo = [m for m in months if not os.path.exists(part_path(src.key, m))]
    n_maps = sum(int((have.to_period('M') == m).sum()) for m in todo) * per_time
    log(src.key, f'{len(have)} times in {len(months)} months; {len(todo)} months to fetch '
                 f'({n_maps} maps of 0.25 deg, ~{n_maps * 4.2 / 1e3:.0f} GB)')
    if dry_run or not todo:
        return
    os.makedirs(os.path.join(PARTS_DIR, src.key), exist_ok=True)

    t_start, done = time.time(), 0
    with ThreadPoolExecutor(workers) as pool:
        for m in todo:
            times = have[have.to_period('M') == m]
            t0 = time.time()
            n, n_nan = write_month(src, times, pool, part_path(src.key, m))
            done += n
            rate = done / (time.time() - t_start)
            eta = (n_maps - done) / rate / 3600
            nan_note = f', NaNs {n_nan}' if any(n_nan.values()) else ''
            log(src.key, f'{m}: {n} maps in {time.time() - t0:.0f}s ({rate:.1f} maps/s overall, '
                         f'ETA {eta:.1f} h){nan_note}')


def part_path(key, month):
    return os.path.join(PARTS_DIR, key, f'{month}.nc')


# ---------------------------------------------------------------------------
# Parts -> data/<key>_<var>.nc
# ---------------------------------------------------------------------------
def finalize(key, expected_months):
    parts = sorted(glob.glob(os.path.join(PARTS_DIR, key, '*.nc')))
    got = {os.path.splitext(os.path.basename(p))[0] for p in parts}
    lacking = [str(m) for m in expected_months if str(m) not in got]
    if lacking:
        log(key, f'not finalized: {len(lacking)} month(s) still missing ({", ".join(lacking[:6])} ...)')
        return
    ds = xr.open_mfdataset(parts, combine='by_coords')
    # Never shrink an existing file (ifs_op had 2022 WB2 HRES appended by hand).
    out0 = data.path(key, 'temp')
    if os.path.exists(out0):
        with xr.open_dataset(out0) as cur:
            if cur.time.size > ds.time.size:
                log(key, f'not finalized: {out0} has {cur.time.size} times, parts only {ds.time.size}')
                ds.close()
                return
    check_grid(key, ds)
    for var, name in OUT_NAMES.items():
        out = data.path(key, var)
        tmp = out + '.part'
        # same on-disk time encoding as the files download_data.py writes
        ds[[name]].to_netcdf(tmp, encoding={'time': {'dtype': 'int32', 'units': f'hours since {have_start(ds)}'}})
        os.replace(tmp, out)
        log(key, f'wrote {out} {dict(ds[name].sizes)}')
    ds.close()


def have_start(ds):
    return pd.Timestamp(ds.time.values[0]).strftime('%Y-%m-%d')


def check_grid(key, ds):
    """Compare with an existing WB2 1.5 deg file, which the rest of the pipeline snaps to."""
    ref_key = config.REFERENCE_GRID
    if not os.path.exists(data.path(ref_key, 'temp')):
        return
    ref = data.load(ref_key, 'temp')
    for c in ('latitude', 'longitude'):
        if not np.allclose(ds[c].values, ref[c].values, rtol=0, atol=1e-6):
            raise ValueError(f'{key}: {c} does not match {data.path(ref_key, "temp")}')
    ref.close()


# ---------------------------------------------------------------------------
def main():
    all_keys = list(FORECASTS) + list(ERA5)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('keys', nargs='*', metavar='KEY', help=f'sources to fetch (default: all of {all_keys})')
    p.add_argument('--workers', type=int, default=32, help='parallel map fetches per forecast source (default 32)')
    p.add_argument('--era5-workers', type=int, default=32, help='parallel map fetches for ERA5 (default 32)')
    p.add_argument('--dry-run', action='store_true', help='list what would be fetched, download nothing')
    p.add_argument('--finalize-only', action='store_true', help='only combine existing parts into data/*.nc')
    args = p.parse_args()
    keys = args.keys or all_keys
    if bad := [k for k in keys if k not in all_keys]:
        p.error(f'unknown key(s) {bad}; choose from {all_keys}')

    client = Client()
    stores = {}

    def store(repo):
        if repo not in stores:
            stores[repo] = client.get_repo(repo).readonly_session(branch='main').store
        return stores[repo]

    sources = {}
    for k in keys:
        if k in FORECASTS:
            sources[k] = Source(k, store(MLWP_REPO), FORECASTS[k], FORECAST_NAMES, is_forecast=True)
        else:
            sources[k] = Source(k, store(ERA5_REPO), ERA5[k], ERA5_NAMES, is_forecast=False)

    if not args.finalize_only:
        with ThreadPoolExecutor(len(sources)) as outer:
            futures = {k: outer.submit(run_source, s, args.era5_workers if k in ERA5 else args.workers,
                                       args.dry_run) for k, s in sources.items()}
        for k, f in futures.items():
            if f.exception():
                log(k, f'FAILED: {f.exception()!r} (finished months are kept; rerun to resume)')

    if not args.dry_run:
        for k, s in sources.items():
            have = s.wanted[s.wanted.isin(s.available)]
            finalize(k, have.to_period('M').unique())


if __name__ == '__main__':
    main()
    os._exit(0)   # arraylake / icechunk background threads can keep Python alive on Windows
