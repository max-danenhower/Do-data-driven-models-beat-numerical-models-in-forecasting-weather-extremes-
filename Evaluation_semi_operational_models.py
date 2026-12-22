"""
Figures for the semi-operational comparison (IFS HRES vs data-driven models).

Every figure is one function. Make a single figure from Python:

    import Evaluation_semi_operational_models as ev
    ev.figure_scorecards('01')                       # 1 % extremes, vs config.DEFAULT_REFERENCE
    ev.figure_scorecards('01', reference=None)       # same, no baseline (% from the model mean)
    ev.figure_best_model_table(leads=[3])

or from the command line (default arguments):

    python Evaluation_semi_operational_models.py figure_scorecards figure_qq_global
    python Evaluation_semi_operational_models.py           # all figures

Which models, regions and period: config.py. Data: download_data.py (writes data/).
Every RMSE computation is cached in results/ (one pickle each, named after its settings plus a
hash of everything it depends on, so changing the config or re-downloading a file triggers a
recompute). Set RECOMPUTE = True, or delete the file, to force one.
"""

import functools
import hashlib
import itertools
import os
import contextlib
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from plotnine import ggtitle, labs, theme
from scipy import stats

import config
import data
import functions as fn


#%% Settings

MODELS = None                         # model keys to compare; None = config.ACTIVE_FORECASTS
REFERENCE = config.DEFAULT_REFERENCE  # baseline model key, or None for no baseline
LEADS = [1, 3, 5, 7, 10]              # lead times (days) in the multi-lead figures; 2020 test: [3]
QQ_LEAD = 5                           # lead time of the regional QQ plots; paper: 5
FIG_DIR = os.environ.get('ESM_FIG_DIR', os.path.join('figs', f'{config.PERIOD}_operational_fcn3'))   # 2020 test: figs/2020_rerun
RESULTS_DIR = 'results'
TAG = os.environ.get('ESM_TAG', f'_{config.PERIOD}_fcn3')         # appended to every figure file name; 2020 test: '_2020_test'
RECOMPUTE = False                     # True: ignore the cache in RESULTS_DIR

# Named selections of data. quant None = all data. For grid-point maps, None means quantile 0
# (every time step), as in the original code.
CASES = {
    'cold_01':  dict(var='temp', quant=0.01, greater=False, title='Cold extremes 1%', card='Cold extremes'),
    'cold_05':  dict(var='temp', quant=0.05, greater=False, title='Cold extremes 5%', card='Cold extremes'),
    'hot_95':   dict(var='temp', quant=0.95, greater=True, title='Hot extremes 5%', card='Hot extremes'),
    'hot_99':   dict(var='temp', quant=0.99, greater=True, title='Hot extremes 1%', card='Hot extremes'),
    'wind_95':  dict(var='wind', quant=0.95, greater=True, title='Windspeed extremes 5%', card='Wind extremes'),
    'wind_99':  dict(var='wind', quant=0.99, greater=True, title='Windspeed extremes 1%', card='Wind extremes'),
    'temp_all': dict(var='temp', quant=None, greater=True, title='2m temperature: all observations',
                     card='2m temperature'),
    'wind_all': dict(var='wind', quant=None, greater=True, title='10m windspeed: all observations',
                     card='10m windspeed'),
}

# QQ plots use 10 % tails
QQ_CASES = {
    'cold': dict(var='temp', quant=0.1, greater=False, title='Cold extremes'),
    'hot':  dict(var='temp', quant=0.9, greater=True, title='Hot extremes'),
    'wind': dict(var='wind', quant=0.9, greater=True, title='Windspeed extremes'),
}

SCORECARD_SETS = {'01': ['cold_01', 'hot_99', 'wind_99'],
                  '05': ['cold_05', 'hot_95', 'wind_95'],
                  'all': ['temp_all', 'wind_all']}
GRID_SETS = {'extremes': ['cold_05', 'hot_95', 'wind_95'],
             'all': ['temp_all', 'wind_all']}

MACRO_REGIONS = ['Northern Hemisphere', 'Southern Hemisphere', 'Tropics', 'Extra-Tropics', 'Arctic', 'Antarctic']


#%% Data and cached results

def _models(models):
    return list(config.ACTIVE_FORECASTS if models is None and MODELS is None else (models or MODELS))


def _models_at(var, lead, models):
    """The models that have this lead time (others are left out, as load_fields does)."""
    return [m for m in _models(models) if lead in [h // 24 for h in data.available_leads(m, var)]]


#%% Progress output

_T0 = time.perf_counter()


def log(msg):
    """Print with the time since the script started, e.g. '[0:12:34] ...'."""
    el = int(time.perf_counter() - _T0)
    print(f'[{el // 3600}:{el % 3600 // 60:02d}:{el % 60:02d}] {msg}', flush=True)


@contextlib.contextmanager
def _step(what):
    t0 = time.perf_counter()
    log(f'{what} ...')
    yield
    log(f'{what}: done in {fn._duration(time.perf_counter() - t0)}')


def _timed(func):
    """Log start, end and duration of a figure function."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        shown = [repr(a) for a in args] + [f'{k}={v!r}' for k, v in kwargs.items() if k != 'results']
        with _step(f'== {func.__name__}({", ".join(shown)})'):
            return func(*args, **kwargs)
    return wrapper


#%% Data and cached results (continued)

@functools.lru_cache(maxsize=2)
def _fields(var, lead, models, truths):
    with _step(f'  loading {var} {lead}-day: {", ".join(models)}'):
        return fn.load_fields(var, lead, list(models), truths)


def fields(var, lead, models=None, truths=('era5',)):
    """Prepared data for one variable and lead time (kept in memory for the last two calls)."""
    return _fields(var, lead, tuple(_models_at(var, lead, models)), tuple(truths))


def _ref_tag(reference):
    if reference == config.DEFAULT_REFERENCE:
        return ''
    return '_noref' if reference is None else f'_ref-{reference}'


def _cached(name, depends, compute):
    """Load results/<name>_<hash>.pkl, or compute and save it. `depends` = everything the
    result depends on besides the config (which is hashed in automatically)."""
    var, models = depends['var'], depends['models']
    files = [data.path(k, var) for k in list(models) + ['era5', 'hres_t0'] if os.path.exists(data.path(k, var))]
    key = repr((sorted(depends.items()), sorted((k, repr(v)) for k, v in config.REGIONS.items()),
                str(config.INIT_START), str(config.INIT_END), config.INIT_HOURS,
                [(f, os.path.getmtime(f)) for f in files]))
    path = os.path.join(RESULTS_DIR, f'{name}_{hashlib.sha1(key.encode()).hexdigest()[:10]}.pkl')
    if os.path.exists(path) and not RECOMPUTE:
        log(f'  {name}: from cache')
        with open(path, 'rb') as f:
            return pickle.load(f)
    with _step(f'  computing {name}'):
        result = compute()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(path + '.part', 'wb') as f:
        pickle.dump(result, f)
    os.replace(path + '.part', path)
    return result


def rmse_table(case, lead, reference='default', models=None, score_truth='era5', **kwargs):
    """Regional RMSE table (rows = regions) for one case and lead time, cached.
    kwargs go to functions.rmse_region (select_by, robust, proper)."""
    reference = _resolve_reference(reference)
    c = CASES[case]
    ms = _models_at(c['var'], lead, models)
    truths = ('era5',) if score_truth == 'era5' else ('era5', score_truth)
    name = f'rmse_{case}_{lead}d{_ref_tag(reference)}'
    dep = dict(kind='rmse_table', var=c['var'], lead=lead, quant=c['quant'], greater=c['greater'],
               reference=reference, models=tuple(ms), score_truth=score_truth, **kwargs)
    return _cached(name, dep, lambda: fn.rmse_table(fields(c['var'], lead, ms, truths), quant=c['quant'],
                                                    greater=c['greater'], reference=reference,
                                                    score_truth=score_truth, **kwargs))


def rmse_point(case, lead, reference='default', models=None, along_lat=False, score_truth='era5', **kwargs):
    """Grid-point RMSE for one case and lead time, cached. Maps get p_val_cor() applied."""
    reference = _resolve_reference(reference)
    c = CASES[case]
    quant = 0.0 if c['quant'] is None else c['quant']
    ms = _models_at(c['var'], lead, models)
    truths = ('era5',) if score_truth == 'era5' else ('era5', score_truth)
    name = f'point{"_lat" if along_lat else ""}_{case}_{lead}d{_ref_tag(reference)}'
    dep = dict(kind='rmse_point', var=c['var'], lead=lead, quant=quant, greater=c['greater'], reference=reference,
               models=tuple(ms), along_lat=along_lat, score_truth=score_truth,
               output='n_obs',   # results now carry n_obs (df of the grid-point tests); older caches lack it
               **kwargs)
    return _cached(name, dep, lambda: fn.rmse_point(fields(c['var'], lead, ms, truths), quant=quant,
                                                    greater=c['greater'], reference=reference,
                                                    along_lat=along_lat, score_truth=score_truth, **kwargs))


def bias_table(case, lead, models=None, score_truth='era5', **kwargs):
    """Regional bias table (forecast - truth, rows = regions) for one case and lead time, cached.
    kwargs go to functions.bias_region (select_by, robust)."""
    c = CASES[case]
    ms = _models_at(c['var'], lead, models)
    truths = ('era5',) if score_truth == 'era5' else ('era5', score_truth)
    name = f'bias_{case}_{lead}d'
    dep = dict(kind='bias_table', var=c['var'], lead=lead, quant=c['quant'], greater=c['greater'],
               models=tuple(ms), score_truth=score_truth, **kwargs)
    return _cached(name, dep, lambda: fn.bias_table(fields(c['var'], lead, ms, truths), quant=c['quant'],
                                                    greater=c['greater'], score_truth=score_truth, **kwargs))


def _resolve_reference(reference):
    # figure functions take reference='default' so that None can mean "no baseline"
    return REFERENCE if reference == 'default' else reference


def _usable(var, lead, reference, models):
    ms = _models_at(var, lead, models)
    if not ms:
        warnings.warn(f'no model has a {lead}-day lead for {var}; lead left out')
        return False
    if reference is not None and reference not in ms:
        warnings.warn(f'reference {reference} has no {lead}-day lead for {var}; lead left out')
        return False
    return True


def tables(cases, leads=None, reference='default', models=None, results=None):
    """{case: {lead: rmse table}} computed lead by lead (so each lead's data is loaded once).
    results: precomputed tables in the same layout (e.g. load_old_tables()), used instead."""
    reference = _resolve_reference(reference)
    leads = LEADS if leads is None else leads
    if results is not None:
        return {c: {l: results[c][l] for l in leads if l in results.get(c, {})} for c in cases}
    out = {c: {} for c in cases}
    for lead in leads:
        for c in sorted(cases, key=lambda c: CASES[c]['var']):
            if _usable(CASES[c]['var'], lead, reference, models):
                out[c][lead] = rmse_table(c, lead, reference, models)
    return out


#%% Results from the original code

_OLD_QCODES = {'temp': {'01': 'cold_01', '05': 'cold_05', '95': 'hot_95', '99': 'hot_99', '00': 'temp_all'},
               'wind': {'95': 'wind_95', '99': 'wind_99', '00': 'wind_all'}}


class _TolerantUnpickler(pickle.Unpickler):
    """The old pickles also contain the old functions (RMSE_all, ...); load those as None."""
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (AttributeError, ModuleNotFoundError):
            return lambda *a, **k: None


def load_old_tables(path='rmse_results.pkl', pangu='pangu', graphcast='graphcast_wb2'):
    """Regional RMSE tables saved by the original code, as {case: {lead: table}} with the new
    model keys. pangu / graphcast: the model keys that the 'Pangu' and 'Graphcast' columns held
    (for rmse_results_2020_test.pkl: pangu='graphcast_me').
    NB: their 'North Pacific' row used the original, wrong box (see config.REGIONS)."""
    with open(path, 'rb') as f:
        raw = _TolerantUnpickler(f).load()
    names = {'HRES': 'hres', 'Pangu': pangu, 'Graphcast': graphcast}
    rename = {**names, **{f's {k}': f's {v}' for k, v in names.items()}}
    out = {}
    for key, df in raw.items():
        if not isinstance(df, pd.DataFrame):
            continue
        _, var, lead, q = key.split('_')[:4]
        case = _OLD_QCODES[var].get(q)
        if case is not None:
            out.setdefault(case, {})[int(lead)] = df.rename(columns=rename)
    warnings.warn('old results: the North Pacific row used the original (wrong) box 310->145')
    return out


def load_old_gridpoint(folder=os.path.join('figs', 'grid_results')):
    """Grid-point results saved by the original code (grid_point_<lead>day.pkl), as
    {case: {lead: frame}} with 'HRES' renamed to 'hres'. Reference was 'hres'."""
    prefix = {'te': 'temp_all', 'co': 'cold_05', 'wa': 'hot_95'}
    out = {}
    for f in sorted(os.listdir(folder)):
        if not (f.startswith('grid_point_') and f.endswith('day.pkl')):
            continue
        with open(os.path.join(folder, f), 'rb') as fh:
            raw = _TolerantUnpickler(fh).load()
        for key, df in raw.items():
            p, lead, q = key.split('_')
            case = prefix.get(p) or ('wind_all' if q == '00' else f'wind_{q}')
            df = df.copy()
            df['Model'] = df['Model'].astype(object).replace({'HRES': 'hres'})
            out.setdefault(case, {})[int(lead)] = df
    return out


#%% Figure helpers

def _save(fig, name, reference='none-given'):
    tag = '' if reference == 'none-given' else _ref_tag(reference)
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, f'{name}{tag}{TAG}.png')
    fig.savefig(path)
    log(f'saved {path}')
    return fig


def _lead_title(lead):
    return f'{lead}-day lead'


#%% Figures: regional scores

@_timed
def figure_scorecards(which='01', reference='default', leads=None, models=None, results=None, save=True):
    """Scorecards (models x lead times, one card per region) side by side for the cases in
    SCORECARD_SETS[which]: '01' (1 % extremes), '05' (5 % extremes) or 'all' (all data).
    reference: model key, None (colour = % from the model mean) or 'default' (REFERENCE)."""
    reference = _resolve_reference(reference)
    cases = SCORECARD_SETS[which]
    tabs = tables(cases, leads, reference, models, results)
    panels = [fn.scorecard_grid(tabs[c], title=CASES[c]['card'], reference=reference) for c in cases]
    fig = fn.panel_grid(panels, ncol=len(panels), fontsize=50)
    return _save(fig, f'{which}_rmse_scorecard', reference) if save else fig


def _nice_limit(x):
    """Smallest of 1, 2, 2.5, 5 x 10^k that is >= x (colour-bar limit)."""
    if not np.isfinite(x) or x <= 0:
        return 1.0
    k = 10 ** np.floor(np.log10(x))
    return float(next(s * k for s in (1, 2, 2.5, 5, 10) if s * k >= x))


@_timed
def figure_bias_scorecards(which='01', leads=None, models=None, intensity=True, limit=None, save=True,
                           **kwargs):
    """Scorecards of the regional bias (models x lead times, one card per region) for the cases
    in SCORECARD_SETS[which]. Fill = the bias itself (white = 0); black outline = bias
    significantly different from 0 (two-way clustered t-test, 5 %).

    intensity  True: lower-tail cases (cold extremes) get the sign flipped, so on every card
               negative = forecast less extreme than ERA5 (undershoot), positive = more extreme.
               False: plain forecast - ERA5 everywhere.
    limit      colour-bar limit in data units, one per card; None = from the 90th percentile of
               |bias| over the card's cells (larger values get the end colour).
    kwargs     to functions.bias_region (e.g. select_by='aifs').
    """
    leads = LEADS if leads is None else leads
    cases = SCORECARD_SETS[which]
    tabs = {c: {} for c in cases}
    for lead in leads:
        for c in sorted(cases, key=lambda c: CASES[c]['var']):
            if _usable(CASES[c]['var'], lead, None, models):
                tabs[c][lead] = bias_table(c, lead, models, **kwargs)
    panels = []
    for c in cases:
        flip = intensity and CASES[c]['quant'] is not None and not CASES[c]['greater']
        if flip:
            tabs[c] = {l: tb.assign(**{m: -tb[m] for m in fn.model_columns(tb)}) for l, tb in tabs[c].items()}
        unit = config.UNITS[CASES[c]['var']]
        # 90th percentile of |bias| over all cells, so a few large (Arctic) values don't wash out
        # the rest; cells beyond the limit get the end colour (the number is still written in them)
        vals = np.concatenate([np.abs(tb[fn.model_columns(tb)].values).ravel() for tb in tabs[c].values()])
        lim = limit or _nice_limit(np.nanpercentile(vals, 90))
        legend = (f'Intensity bias ({unit}), − = weaker than ERA5' if intensity and CASES[c]['quant'] is not None
                  else f'Bias, forecast − ERA5 ({unit})')
        panels.append(fn.scorecard_grid(tabs[c], title=CASES[c]['card'], reference=None, limit=lim,
                                        metric='bias', legend=legend))
    fig = fn.panel_grid(panels, ncol=len(panels), fontsize=50)
    sel = f'_sel-{kwargs["select_by"]}' if kwargs.get('select_by') else ''
    return _save(fig, f'{which}_bias_scorecard{sel}') if save else fig


@_timed
def figure_best_model_table(leads=None, models=None, results=None, save=True):
    """Best model per region and lead time for the 5 % and 1 % extremes and for all data.
    Black outline = significantly better than the runner-up."""
    layout = ['cold_05', 'hot_95', 'wind_95', 'cold_01', 'hot_99', 'wind_99', 'temp_all', 'wind_all']
    # the best model and its test do not depend on the reference; reuse the default tables
    tabs = tables(layout, leads, 'default', models, results)
    panels = [fn.plot_best_model(tabs[c], legend=CASES[c]['quant'] is None) + ggtitle(CASES[c]['title'])
              for c in layout]
    fig = fn.panel_grid(panels, ncol=3)
    return _save(fig, 'best_model_table') if save else fig


@_timed
def compare_models(a, b, cases=None, lead=3, models=None, results=None, plot=True, save=True):
    """% difference in regional RMSE of model a vs model b (positive = a is worse), per region
    and case. Generalises compare_my_graphcast(). Returns a DataFrame (rows = regions)."""
    import matplotlib.pyplot as plt

    cases = list(CASES) if cases is None else cases
    tabs = tables(cases, [lead], 'default', models, results)
    pct, raw = {}, {}
    for c in cases:
        if lead not in tabs[c]:
            continue
        df = tabs[c][lead]
        if a not in df or b not in df:
            warnings.warn(f'{c}: {a} or {b} missing at {lead}-day lead')
            continue
        out = df[fn.model_columns(df)].astype(float).copy()
        out['diff'] = out[a] - out[b]
        out['% diff'] = out['diff'] / out[b] * 100
        pct[c], raw[c] = out['% diff'], out[fn.model_columns(df)]
        print(f'\n=== {c}, {lead}-day ({config.UNITS[CASES[c]["var"]]}) ===')
        print(out.round(3).to_string())
    pct = pd.DataFrame(pct)
    la, lb = fn.label(a), fn.label(b)
    print(f'\n=== % diff in RMSE, {la} vs {lb} (rows = region, cols = case) ===')
    print(pct.round(1).to_string())

    if plot and not pct.empty:
        lim = max(1.0, np.nanmax(np.abs(pct.values)))
        fig, ax = plt.subplots(figsize=(1.4 * pct.shape[1] + 3, 0.45 * pct.shape[0] + 2))
        im = ax.imshow(pct.values, cmap='RdBu_r', vmin=-lim, vmax=lim, aspect='auto')
        ax.set_xticks(range(pct.shape[1]), pct.columns, rotation=45, ha='right')
        ax.set_yticks(range(pct.shape[0]), pct.index)
        for i, j in itertools.product(range(pct.shape[0]), range(pct.shape[1])):
            ax.text(j, i, f'{pct.values[i, j]:.1f}', ha='center', va='center', fontsize=8)
        fig.colorbar(im, ax=ax, label=f'% RMSE diff: {la} vs {lb}')
        ax.set_title(f'{lead}-day lead, {config.PERIOD}')
        fig.tight_layout()

        n = len(raw)
        ncols = min(3, n)
        nrows = int(np.ceil(n / ncols))
        fig2, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 4.5 * nrows), squeeze=False)
        for ax2, (c, df_raw) in zip(axes.flat, raw.items()):
            ms = list(df_raw.columns)
            colors = fn.palette(ms)
            width = 0.8 / len(ms)
            x = np.arange(len(df_raw))
            for k, m in enumerate(ms):
                ax2.bar(x + (k - (len(ms) - 1) / 2) * width, df_raw[m].values, width,
                        label=fn.label(m), color=colors[fn.label(m)])
            ax2.set_xticks(x, df_raw.index, rotation=60, ha='right', fontsize=8)
            ax2.set_ylabel(f'RMSE ({config.UNITS[CASES[c]["var"]]})')
            ax2.set_title(c)
            ax2.grid(axis='y', alpha=0.3)
        for ax2 in list(axes.flat)[n:]:
            ax2.set_visible(False)
        axes.flat[0].legend()
        fig2.suptitle(f'RMSE: {la} vs {lb} ({lead}-day lead, {config.PERIOD})')
        fig2.tight_layout()
        if save:
            os.makedirs(FIG_DIR, exist_ok=True)
            fig.savefig(os.path.join(FIG_DIR, f'compare_{a}_vs_{b}_heat_map{TAG}.png'))
            fig2.savefig(os.path.join(FIG_DIR, f'compare_{a}_vs_{b}_bar_chart{TAG}.png'))
    return pct


#%% Figures: QQ plots

@_timed
def figure_qq_regions(tail='cold', lead=5, models=None, reference='default', save=True):
    """QQ plots of the 10 % tail per region. Saves <name>_regions.png (all regions except
    Global) and <name>_macro.png (the six large regions). tail: a key of QQ_CASES."""
    reference = _resolve_reference(reference)
    c = QQ_CASES[tail]
    f = fields(c['var'], lead, models)
    name = f'qqplot_{c["var"]}_{lead}d_{tail}_q{int(c["quant"] * 100):02d}'
    macro = fn.qq_grid(f, c['quant'], c['greater'], regions=MACRO_REGIONS, ncol=2, letters=False,
                       reference=reference)
    regions = fn.qq_grid(f, c['quant'], c['greater'], ncol=3, reference=reference)
    if save:
        _save(macro, f'{name}_macro')
        _save(regions, f'{name}_regions')
    return regions, macro


@_timed
def figure_qq_global(leads=None, models=None, reference='default', save=True):
    """Global QQ plots: one row per lead time, columns cold / hot / wind (10 % tails)."""
    reference = _resolve_reference(reference)
    leads = LEADS if leads is None else leads
    panels = []
    for lead in leads:
        for i, (tail, c) in enumerate(QQ_CASES.items()):
            title = c['title'] + ', ' + _lead_title(lead) if lead == leads[0] else _lead_title(lead)
            panels.append(fn.plot_qq(fields(c['var'], lead, models), c['quant'], c['greater'], title=title,
                                     legend=(i == len(QQ_CASES) - 1), reference=reference))
    fig = fn.panel_grid(panels, ncol=len(QQ_CASES))
    return _save(fig, 'qqplot_global_all_leads') if save else fig


#%% Figures: grid-point maps

def _points(cases, leads, reference, models, results, along_lat=False):
    out = {}
    for lead in leads:
        for c in cases:
            if results is not None:
                if lead in results.get(c, {}):
                    out[(c, lead)] = results[c][lead]
            elif _usable(CASES[c]['var'], lead, reference, models):
                out[(c, lead)] = rmse_point(c, lead, reference, models,
                                            along_lat=along_lat)
    return out


def _map_figure(which, leads, reference, models, results, plot, name, legend_on, legend_below=False):
    """legend_below: the legends sit under the bottom row (magnitude maps); 'longitude' then goes
    on the bottom-row panels, between their axes and the legends, instead of under the figure."""
    reference = _resolve_reference(reference)
    leads = LEADS if leads is None else leads
    cases = GRID_SETS[which]
    pts = _points(cases, leads, reference, models, results)
    leads = [l for l in leads if any((c, l) in pts for c in cases)]
    panels = []
    for r, lead in enumerate(leads):
        for i, c in enumerate(cases):
            if (c, lead) not in pts:
                continue
            title = f'{CASES[c]["card"]}, {_lead_title(lead)}'
            p = plot(pts[(c, lead)], reference, title, legend_on(r == len(leads) - 1, i == len(cases) - 1))
            if legend_below and r == len(leads) - 1:
                p = p + labs(x='longitude') + theme(axis_title_x=fn.element_text(size=24, face='bold'))
            panels.append(p)
    fig = fn.panel_grid(panels, ncol=len(cases), fontsize=25)
    if not legend_below:
        fig.set_supxlabel('longitude', size=24, fontweight='bold')
    fig.set_supylabel('latitude', size=24, fontweight='bold')
    return _save(fig, name, reference)


@_timed
def figure_gridpoint_best(which='extremes', leads=None, reference='default', models=None, results=None,
                          significant_only=True):
    """Map of the best model per grid point; rows = lead times, columns = GRID_SETS[which]
    ('extremes' or 'all'). Gray = not significant after FDR correction.
    results: e.g. load_old_gridpoint() instead of computing."""
    def plot(df, ref, title, legend):
        return fn.plot_gridpoint_best(fn.p_val_cor(df), reference=ref, title=title, legend=legend,
                                      significant_only=significant_only)
    return _map_figure(which, leads, reference, models, results, plot,
                       f'gridpoint_best_model_all_leads_{"extremes" if which == "extremes" else "all_values"}',
                       legend_on=lambda last_row, last_col: last_col)


@_timed
def figure_gridpoint_magnitude(which='extremes', leads=None, reference='default', models=None, results=None,
                               pairwise=True):
    """Map of the RMSE difference per grid point (vs the reference, or best vs runner-up when
    reference=None); rows = lead times, columns = GRID_SETS[which].
    pairwise=True (with a reference): one figure per data-driven model, that model vs the
    reference (file name ends in _<model>). False: one figure, the best data-driven model at
    each point ('DL') vs the reference, as in the paper."""
    reference = _resolve_reference(reference)
    name = f'gridpoint_magnitude_all_leads_{"extremes" if which == "extremes" else "all_values"}'
    others = [m for m in _models(models) if m != reference]
    if reference is not None and pairwise and results is None and len(others) > 1:
        return [figure_gridpoint_magnitude(which, leads, reference, [reference, m], pairwise=False)
                for m in others]
    other = others[0] if reference is not None and len(others) == 1 else None

    def plot(df, ref, title, legend):
        return fn.plot_gridpoint_magnitude(df, reference=ref, title=title, legend=legend, other=other)
    return _map_figure(which, leads, reference, models, results, plot, name + (f'_{other}' if other else ''),
                       legend_on=lambda last_row, last_col: last_row, legend_below=True)


@_timed
def figure_lat_lines(leads=None, reference='default', models=None):
    """RMSE along latitude (% difference vs the reference, or plain RMSE when reference=None);
    rows = lead times (default: 1, 3 and 10 days, those of them in LEADS), columns = cold /
    hot / wind extremes (5 %)."""
    reference = _resolve_reference(reference)
    if leads is None:
        leads = [l for l in (1, 3, 10) if l in LEADS] or LEADS
    cases = GRID_SETS['extremes']
    pts = _points(cases, leads, reference, models, None, along_lat=True)
    panels = [fn.plot_lat_lines(pts[(c, l)], reference=reference, title=f'{CASES[c]["card"]}, {_lead_title(l)}',
                                legend=(i == len(cases) - 1))
              for l in leads for i, c in enumerate(cases) if (c, l) in pts]
    fig = fn.panel_grid(panels, ncol=len(cases), fontsize=25)
    return _save(fig, 'latitude_rmse_extremes', reference)


#%% Diagnostics: distributions and smoothness

def _region_cut(da, region):
    box = config.REGIONS[region]
    return da.isel(latitude=fn._box_mask(da['latitude'].values, box.get('lat')),
                   longitude=fn._box_mask(da['longitude'].values, box.get('lon')))


def _coslat(da):
    return np.cos(np.deg2rad(da['latitude']))


@_timed
def distribution_stats(var='temp', lead=3, models=None, ks=True):
    """Descriptive stats of ERA5 and each model's forecasts per region. Mean and std are
    cos(lat)-weighted, min/max plain; KS distance (unweighted) for every pair of models
    (0 = identical distributions, 1 = disjoint; p-values are meaningless with this many points)."""
    f = fields(var, lead, models)
    full = {'ERA5': f.to_xarray('era5').astype('float64')}
    full.update({m: f.to_xarray(m).astype('float64') for m in f.models})
    rows = []
    for region in config.REGIONS:
        sub = {k: _region_cut(da, region) for k, da in full.items()}
        for k, da in sub.items():
            w = _coslat(da)
            mean = da.weighted(w).mean()
            std = np.sqrt(((da - mean) ** 2).weighted(w).mean())
            rows.append({'Region': region, 'Model': fn.label(k), 'mean': float(mean), 'std': float(std),
                         'min': float(da.min()), 'max': float(da.max())})
        if ks:
            for a, b in itertools.combinations(f.models, 2):
                x, y = sub[a].values.ravel(), sub[b].values.ravel()
                rows.append({'Region': region, 'Model': f'KS D ({fn.label(a)} vs {fn.label(b)})',
                             'mean': stats.ks_2samp(x[~np.isnan(x)], y[~np.isnan(y)]).statistic})
    out = pd.DataFrame(rows).set_index(['Region', 'Model'])
    print(f'\n=== Distribution stats: {var} ({config.UNITS[var]}), {lead}-day lead ===')
    with pd.option_context('display.max_rows', None):
        print(out.round(3).to_string(na_rep=''))
    return out


@_timed
def blur_metrics(var='temp', lead=3, models=None, spec_lat=60, plot=True, save=True):
    """Smoothness diagnostics; a blurrier forecast scores lower than ERA5 on all of them.
    1. Spatial std: per-time cos(lat)-weighted std over the region, averaged over time.
    2. Gradient magnitude: mean |grad x| per 100 km (periodic in longitude, poles excluded).
    3. Zonal power spectrum for |lat| <= spec_lat, averaged over time and (cos-lat weighted)
       latitude. Blurring shows up as a drop-off at high wavenumbers vs ERA5."""
    import matplotlib.pyplot as plt

    f = fields(var, lead, models)
    full = {'ERA5': f.to_xarray('era5').astype('float64')}
    full.update({m: f.to_xarray(m).astype('float64') for m in f.models})
    R = 6371.0  # km
    units = config.UNITS[var]

    grads = {}
    for k, da in full.items():
        dlat = np.deg2rad(abs(float(da.latitude[1] - da.latitude[0])))
        dlon = np.deg2rad(float(da.longitude[1] - da.longitude[0]))
        dx = (da.roll(longitude=-1) - da.roll(longitude=1)) / (2 * dlon * R * _coslat(da))
        dy = (da.shift(latitude=-1) - da.shift(latitude=1)) / (2 * dlat * R)
        grads[k] = (np.sqrt(dx ** 2 + dy ** 2) * 100).where(np.abs(da.latitude) < 89)

    rows = []
    for region in config.REGIONS:
        for k in full:
            da, g = _region_cut(full[k], region), _region_cut(grads[k], region)
            w = _coslat(da)
            sp = ('latitude', 'longitude')
            m_t = da.weighted(w).mean(sp)
            sstd = float(np.sqrt(((da - m_t) ** 2).weighted(w).mean(sp)).mean())
            rows.append({'Region': region, 'Model': fn.label(k), 'spatial std': sstd,
                         'grad /100km': float(g.weighted(w).mean())})
    out = pd.DataFrame(rows).set_index(['Region', 'Model'])
    for col in ['spatial std', 'grad /100km']:
        era5 = out[col].xs('ERA5', level='Model')
        out[col + ' / ERA5'] = out[col] / era5.reindex(out.index.get_level_values('Region')).values
    print(f'\n=== Blur metrics: {var} ({units}), {lead}-day lead. Ratio < 1 = smoother than ERA5 ===')
    with pd.option_context('display.max_rows', None):
        print(out.round(3).to_string())

    spec = {}
    for k, da in full.items():
        band = da.where(np.abs(da.latitude) <= spec_lat, drop=True).transpose(..., 'latitude', 'longitude')
        x = band.values.reshape(-1, band.sizes['latitude'], band.sizes['longitude'])
        P = np.nanmean(np.abs(np.fft.rfft(x, axis=-1)) ** 2, axis=0)          # (lat, k)
        wl = _coslat(band).values[:, None]
        spec[k] = (P * wl).sum(0) / wl.sum()
    kk = np.arange(len(spec['ERA5']))
    bands = [(1, 10), (11, 40), (41, kk[-1])]
    tbl = pd.DataFrame({fn.label(m): [np.mean(spec[m][a:b + 1] / spec['ERA5'][a:b + 1]) for a, b in bands]
                        for m in f.models}, index=[f'k {a}-{b}' for a, b in bands])
    print(f'\nZonal spectrum ratio vs ERA5 (|lat| <= {spec_lat}), mean over wavenumber bands:')
    print(tbl.round(3).to_string())

    if plot:
        colors = {'ERA5': 'black', **fn.palette(f.models)}
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 7), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
        for k in full:
            a1.loglog(kk[1:], spec[k][1:], label=fn.label(k), color=colors[fn.label(k)])
        a1.set_ylabel(f'zonal power ({units}$^2$)')
        a1.legend()
        a1.grid(alpha=0.3, which='both')
        for m in f.models:
            a2.semilogx(kk[1:], spec[m][1:] / spec['ERA5'][1:], label=fn.label(m), color=colors[fn.label(m)])
        a2.axhline(1, color='black', lw=0.8)
        a2.set_ylabel('ratio to ERA5')
        a2.set_xlabel('zonal wavenumber k')
        a2.grid(alpha=0.3, which='both')
        fig.suptitle(f'{config.VAR_LABELS[var]}: zonal power spectrum, |lat| <= {spec_lat}, {lead}-day lead')
        fig.tight_layout()
        if save:
            os.makedirs(FIG_DIR, exist_ok=True)
            fig.savefig(os.path.join(FIG_DIR, f'zonal_power_spectra_{var}_{lead}d{TAG}.png'))
    return out, spec


#%% Run

def make_all():
    """Every figure of the paper, with the settings above."""
    for which in SCORECARD_SETS:
        figure_scorecards(which)
    figure_best_model_table()
    for tail in QQ_CASES:
        figure_qq_regions(tail, lead=QQ_LEAD)
    figure_qq_global()
    for which in GRID_SETS:
        figure_gridpoint_best(which, reference=None)   # each model its own colour
        figure_gridpoint_magnitude(which)              # one figure per model vs the reference
    figure_lat_lines()


if __name__ == '__main__':
    names = sys.argv[1:]
    if not names:
        make_all()
    for n in names:
        if not n.startswith('figure_') or not callable(globals().get(n)):
            sys.exit(f'unknown figure {n!r}; choose from: '
                     + ', '.join(k for k in globals() if k.startswith('figure_')))
        globals()[n]()
    log('all done')
