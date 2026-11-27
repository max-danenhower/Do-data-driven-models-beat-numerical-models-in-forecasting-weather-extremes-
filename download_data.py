"""Download / ingest every truth and forecast field into data/<key>_<var>.nc.

Sources can be WeatherBench2 (gs://), or your own local zarr / NetCDF files; see the
comment block in config.py for the per-source options.

Usage:
    python download_data.py                    # all truths + ACTIVE_FORECASTS, all variables
    python download_data.py pangu hres         # only these keys
    python download_data.py --vars temp        # only 2m temperature
    python download_data.py --overwrite        # re-create files that already exist

What is done to every field (the same for all sources, so models are interchangeable):
  * pick the variable (or compute wind speed from u/v components), rename coordinates
  * truths: times TRUTH_START..TRUTH_END; forecasts: init times INIT_START..INIT_END
  * keep only 00 and 12 UTC
  * forecasts: keep LEAD_HOURS (selected by value; missing leads are reported, not an error),
    stored as integer hours
  * truths taken from a forecast archive (lead_hours=0) keep only that step
  * latitude ascending, longitude 0..360 ascending, dims ordered
    (time, [prediction_timedelta,] longitude, latitude) -- functions.py relies on this order
  * lat/lon checked against the reference grid and set to exactly its values
"""

import argparse
import glob
import os

import numpy as np
import xarray as xr

import config
import data

DIM_ORDER = ('time', 'prediction_timedelta', 'longitude', 'latitude')


def _spec(key):
    return config.TRUTHS[key] if key in config.TRUTHS else config.FORECASTS[key]


def open_source(source):
    if source.startswith('gs://'):
        return xr.open_zarr(source, storage_options={'token': 'anon'}, consolidated=True)
    if source.rstrip('/\\').endswith('.zarr'):
        return xr.open_zarr(source)
    if any(ch in source for ch in '*?['):
        files = sorted(glob.glob(source))
        if not files:
            raise FileNotFoundError(f'no files match {source}')
        return xr.open_mfdataset(files, combine='by_coords')
    return xr.open_dataset(source)


def _select_variable(ds, key, var):
    name = _spec(key).get('variables', {}).get(var, config.VARIABLES[var])
    if isinstance(name, (tuple, list)):
        u, v = ds[name[0]], ds[name[1]]
        return np.sqrt(u ** 2 + v ** 2).rename(config.VARIABLES[var])
    return ds[name].rename(config.VARIABLES[var])


def _lead_hours_coord(da, key):
    """Express prediction_timedelta as integer hours, whatever the source used."""
    td = da['prediction_timedelta']
    if np.issubdtype(td.dtype, np.timedelta64):
        hours = td.values / np.timedelta64(1, 'h')
    else:
        unit = _spec(key).get('lead_units', 'h')
        hours = td.values.astype('int64') * (np.timedelta64(1, unit) / np.timedelta64(1, 'h'))
    if not np.allclose(hours, np.round(hours)):
        raise ValueError(f'{key}: lead times are not whole hours: {hours}')
    return da.assign_coords(prediction_timedelta=np.round(hours).astype('int32'))


def _standard_layout(da, key):
    lon = da['longitude']
    if (lon < 0).any():
        da = da.assign_coords(longitude=lon % 360)
    da = da.sortby('longitude').sortby('latitude')
    order = [d for d in DIM_ORDER if d in da.dims]
    extra = [d for d in da.dims if d not in DIM_ORDER]
    if extra:
        raise ValueError(f'{key}: unexpected dimension(s) {extra}; add them to `rename` or select them out')
    return da.transpose(*order)


def _snap_to_grid(da, key, lat_ref, lon_ref):
    for name, ref in [('latitude', lat_ref), ('longitude', lon_ref)]:
        vals = da[name].values
        if vals.shape != ref.shape or not np.allclose(vals, ref, rtol=0, atol=1e-6):
            raise ValueError(f'{key}: {name} ({vals.size} points, {vals.min()}..{vals.max()}) does not match '
                             f'the {config.REFERENCE_GRID} grid ({ref.size} points, {ref.min()}..{ref.max()}); '
                             f'regrid the source first')
    return da.assign_coords(latitude=lat_ref, longitude=lon_ref)


def _warn_coverage(da, key, start, end):
    t = da['time'].values
    if t.size == 0:
        raise ValueError(f'{key}: no times between {start} and {end}')
    if t.min() > np.datetime64(start) or t.max() < np.datetime64(end):
        print(f'  note: {key} only covers {t.min()} .. {t.max()} (wanted {start} .. {end})')


def extract(key, var, lat_ref, lon_ref):
    """Return the processed (still lazy) DataArray for a truth or forecast key."""
    spec = _spec(key)
    ds = open_source(spec['source'])
    ds = ds.rename({k: v for k, v in spec.get('rename', {}).items() if k in ds.variables})
    da = _select_variable(ds, key, var)

    if key in config.TRUTHS:
        start, end = config.TRUTH_START, config.TRUTH_END
        da = da.sel(time=slice(start, end))
        if 'lead_hours' in spec:
            da = _lead_hours_coord(da, key).sel(prediction_timedelta=spec['lead_hours'], drop=True)
    else:
        start, end = config.INIT_START, config.INIT_END
        da = da.sel(time=slice(start, end))
        da = _lead_hours_coord(da, key)
        have = set(da['prediction_timedelta'].values.tolist())
        keep = [h for h in config.LEAD_HOURS if h in have]
        missing = [h for h in config.LEAD_HOURS if h not in have]
        if not keep:
            raise ValueError(f'{key}: none of the configured leads {config.LEAD_HOURS} h are in the source '
                             f'(it has {sorted(have)}); check `lead_units`')
        if missing:
            print(f'  note: {key} has no lead(s) {missing} h; keeping {keep}')
        da = da.sel(prediction_timedelta=keep)

    da = da.sel(time=da['time'].dt.hour.isin(list(config.INIT_HOURS)))
    _warn_coverage(da, key, start, end)
    da = _standard_layout(da, key)
    return _snap_to_grid(da, key, lat_ref, lon_ref)


def reference_grid():
    """Grid of REFERENCE_GRID; read from its ingested file when present, so local-only runs need no network."""
    key = config.REFERENCE_GRID
    for var in config.VARIABLES:
        if os.path.exists(data.path(key, var)):
            ref = data.load(key, var)
            return ref['latitude'].values, ref['longitude'].values
    spec = _spec(key)
    ds = open_source(spec['source'])
    ds = ds.rename({k: v for k, v in spec.get('rename', {}).items() if k in ds.variables})
    lat = np.sort(ds['latitude'].values)
    lon = np.sort(ds['longitude'].values % 360)
    return lat, lon


def download(key, var, lat_ref, lon_ref, overwrite=False):
    out = data.path(key, var)
    if os.path.exists(out) and not overwrite:
        print(f'skip {out} (exists; use --overwrite to replace)')
        return
    print(f'writing {out} ...')
    da = extract(key, var, lat_ref, lon_ref)
    tmp = out + '.part'
    da.to_dataset().to_netcdf(tmp)
    os.replace(tmp, out)   # only a complete file ever gets the final name
    print(f'  done: {dict(da.sizes)}', flush=True)


def main():
    all_keys = list(config.TRUTHS) + list(config.FORECASTS)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('keys', nargs='*', metavar='KEY',
                   help=f'which sources to fetch (default: truths + active forecasts). Choices: {all_keys}')
    p.add_argument('--vars', nargs='+', choices=list(config.VARIABLES), default=list(config.VARIABLES))
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    unknown = [k for k in args.keys if k not in all_keys]
    if unknown:
        p.error(f'unknown key(s) {unknown}; choose from {all_keys}')

    keys = args.keys or list(config.TRUTHS) + config.ACTIVE_FORECASTS
    os.makedirs(config.DATA_DIR, exist_ok=True)
    # Do the reference grid first so every later source is checked against it.
    keys = sorted(keys, key=lambda k: k != config.REFERENCE_GRID)
    lat_ref, lon_ref = reference_grid()
    for key in keys:
        for var in args.vars:
            download(key, var, lat_ref, lon_ref, overwrite=args.overwrite)


if __name__ == '__main__':
    main()
    # gcsfs can leave background threads that keep Python from exiting on Windows;
    # everything is written and flushed by now, so exit hard.
    os._exit(0)
