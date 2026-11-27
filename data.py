"""Paths and loaders for the files written by download_data.py.

On-disk format (one file per source and variable): data/<key>_<var>.nc, holding a single
variable named after the archive variable (e.g. '2m_temperature').
  truths:    dims (time, longitude, latitude)
  forecasts: dims (time, prediction_timedelta, longitude, latitude),
             prediction_timedelta = lead time in integer hours
"""

import os

import xarray as xr

import config


def path(key, var):
    return os.path.join(config.DATA_DIR, f'{key}_{var}.nc')


def load(key, var):
    """Return the field for a truth or forecast key as a DataArray (lazy)."""
    ds = xr.open_dataset(path(key, var))
    return ds[config.VARIABLES[var]]


def available_leads(key, var):
    """Lead times (hours) present in a downloaded forecast file."""
    return [int(h) for h in load(key, var).prediction_timedelta.values]
