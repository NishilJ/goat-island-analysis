"""Standalone SSURGO trail-limitation assessment on the confirmed parcel boundary.

Retains USDA map-unit support and explicit missingness. Does not fit ML, change
the selected land-cover model, or modify the existing corridor cost function.
"""
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import textwrap
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from shapely import union_all

CRS = 'EPSG:26914'
ACRE = 4046.8564224
URL = 'https://sdmdataaccess.sc.egov.usda.gov/Tabular/post.rest'
SOURCES = {
    'ssurgo': 'https://www.nrcs.usda.gov/resources/data-and-reports/soil-survey-geographic-database-ssurgo',
    'sda': 'https://sdmdataaccess.nrcs.usda.gov/WebServiceHelp.aspx',
    'metadata': 'https://www.nrcs.usda.gov/sites/default/files/2022-08/SSURGO-Metadata-Table-Column-Descriptions-Report.pdf',
    'trail_interpretation': 'https://efotg.sc.egov.usda.gov/references/Public/NC/Soil_Interpretations.pdf#page=46',
}
HORIZONS = {
    'sandtotal_r': ('sand_pct', 'Sand', '%', 'Surface'),
    'silttotal_r': ('silt_pct', 'Silt', '%', 'Surface'),
    'claytotal_r': ('clay_pct', 'Clay', '%', 'Surface'),
    'ksat_r': ('ksat_um_s', 'Saturated hydraulic conductivity', 'micrometres/second', 'Surface'),
    'om_r': ('organic_matter_pct', 'Organic matter', '%', 'Ecological context'),
    'ph1to1h2o_r': ('ph', 'pH (1:1 water)', 'pH units', 'Ecological context'),
    'lep_r': ('linear_extensibility_pct', 'Linear extensibility / shrink-swell proxy', '%', 'Stability'),
    'kffact': ('erodibility_kf', 'Water erodibility Kf factor', 'US customary K-factor units', 'Stability'),
    'awc_r': ('available_water_capacity', 'Plant-available water capacity', 'cm/cm', 'Ecological context'),
    'dbthirdbar_r': ('bulk_density', 'Bulk density at 1/3 bar', 'g/cm3', 'Surface'),
    'pi_r': ('plasticity_index', 'Plasticity index', 'percentage points water content', 'Surface'),
    'll_r': ('liquid_limit_pct', 'Liquid limit', '% water content', 'Surface'),
}
MU = {
    'hydclprs': ('hydric_pct', 'Hydric component share', '%', 'Wetness'),
    'drclassdcd': ('drainage_class', 'Dominant drainage class', 'category', 'Wetness'),
    'flodfreqdcd': ('soil_flood_frequency', 'Soil-survey flooding frequency', 'category', 'Wetness'),
    'pondfreqprs': ('ponding_pct', 'Ponding presence component share', '%', 'Wetness'),
    'hydgrpdcd': ('soil_hydrologic_group', 'Dominant hydrologic soil group', 'category', 'Wetness'),
    'wtdepannmin': ('soil_water_table_min_cm', 'Minimum annual water-table depth', 'cm', 'Wetness'),
    'urbrecptdcd': ('soil_paths_trails_class', 'NRCS Paths and Trails limitation class', 'category', 'Overall interpretation'),
    'urbrecptwta': ('soil_paths_trails_score', 'NRCS Paths and Trails weighted-average rating', '0–1 limitation rating', 'Overall interpretation'),
    'forpehrtdcp': ('soil_road_trail_erosion_hazard', 'NRCS road/trail erosion-hazard rating', 'category', 'Stability'),
}
REASONS = {
    'clayey': ('Clayey surface', 'Surface'),
    'sandy': ('Sandy surface', 'Surface'),
    'large_stones': ('Large surface stones', 'Surface'),
    'small_stones': ('Small surface stones', 'Surface'),
    'dust': ('Dust generation', 'Surface'),
    'groundwater': ('Shallow groundwater', 'Wetness'),
    'flooding': ('Flooding', 'Wetness'),
    'slope': ('Slope', 'Terrain context'),
}
DURATION = {'none': 0, 'extremely brief': 1, 'very brief': 2, 'brief': 3, 'long': 4, 'very long': 5}
CLASS_COLORS = {'Not limited': '#4c9972', 'Somewhat limited': '#edc76e', 'Very limited': '#ba514e',
                'Not rated / unknown': '#bdbdbd', 'Water map unit': '#69a7ca'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')


def key(value):
    return None if pd.isna(value) or str(value).strip() == '' else str(int(float(value)))


def weighted(values, weights):
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    return float(np.average(v[ok], weights=w[ok])) if ok.any() else np.nan


def fetch(name, query, cache, refresh=False):
    signature = hashlib.sha256(query.encode()).hexdigest()
    path = cache / f'{name}_{signature[:12]}.json'
    if path.exists() and not refresh:
        record = json.loads(path.read_text(encoding='utf-8'))
    else:
        for attempt in range(3):
            try:
                response = requests.post(URL, json={'query': query, 'format': 'JSON+COLUMNNAME'}, timeout=90)
                response.raise_for_status()
                payload = response.json()
                if 'Table' not in payload and payload != {}:
                    raise RuntimeError(str(payload)[:500])
                table = payload.get('Table', [])
                record = {'endpoint': URL, 'query': query, 'query_sha256': signature,
                          'retrieved_utc': datetime.now(timezone.utc).isoformat(),
                          'columns': table[0] if table else [], 'rows': table[1:] if table else [],
                          'status': 'rows returned' if table and len(table) > 1 else 'no records returned'}
                dump(path, record)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
    result = pd.DataFrame(record['rows'], columns=record['columns'])
    for column in ['mukey', 'cokey', 'chkey', 'cointerpkey']:
        if column in result:
            result[column] = result[column].map(key)
    return name, result, {**record, 'rows': len(record['rows']), 'cache_file': str(path)}


def retrieve(keys, out, refresh=False):
    ids = ','.join("'" + value + "'" for value in sorted(keys))
    queries = {
        'mapunit': f"SELECT mukey, {', '.join(MU)} FROM muaggatt WHERE mukey IN ({ids})",
        'component': f'SELECT mukey, cokey, comppct_r, majcompflag, runoff FROM component WHERE mukey IN ({ids})',
        'horizon': f"SELECT c.mukey, h.cokey, h.chkey, h.hzdept_r, h.hzdepb_r, {', '.join('h.'+f for f in HORIZONS)} FROM component c INNER JOIN chorizon h ON c.cokey=h.cokey WHERE c.mukey IN ({ids}) AND h.hzdept_r < 30 AND h.hzdepb_r > 0",
        'monthly': f'SELECT c.mukey, m.cokey, m.monthseq, m.flodfreqcl, m.floddurcl, m.pondfreqcl, m.ponddurcl, m.ponddep_r FROM component c INNER JOIN comonth m ON c.cokey=m.cokey WHERE c.mukey IN ({ids})',
        'interpretation': f"SELECT c.mukey, c.cokey, c.comppct_r, i.cointerpkey, i.mrulename, i.rulename, i.ruledepth, i.interphr, i.interphrc FROM component c INNER JOIN cointerp i ON c.cokey=i.cokey WHERE c.mukey IN ({ids}) AND i.mrulename='URB/REC - Paths and Trails'",
        'restrictions': f'SELECT c.mukey, c.cokey, c.comppct_r, r.reskind, r.resdept_r FROM component c INNER JOIN corestrictions r ON c.cokey=r.cokey WHERE c.mukey IN ({ids})',
        'surface_fragments': f'SELECT c.mukey, c.cokey, c.comppct_r, f.sfragcov_r, f.sfragsize_r FROM component c INNER JOIN cosurffrags f ON c.cokey=f.cokey WHERE c.mukey IN ({ids})',
    }
    cache = out / 'cache' / 'sda'
    cache.mkdir(parents=True, exist_ok=True)
    tables, receipts = {}, {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(fetch, name, query, cache, refresh) for name, query in queries.items()]
        for task in tasks:
            name, frame, receipt = task.result()
            tables[name] = frame
            receipts[name] = receipt
            frame.to_csv(out / 'source_tables' / f'{name}.csv', index=False)
            print(f'USDA {name}: {len(frame)} source records', flush=True)
    dump(out / 'source_receipts.json', receipts)
    return tables


def horizon_average(part, source, top, bottom):
    thickness = np.maximum(0, np.minimum(part.hzdepb_r, bottom) - np.maximum(part.hzdept_r, top))
    values = part[source].to_numpy(float)
    if source == 'ksat_r':
        values = np.where(np.isfinite(values) & (values >= 0), np.log10(np.maximum(values, 1e-6)), np.nan)
    elif source == 'ph1to1h2o_r':
        values = np.where(np.isfinite(values), 10. ** (-values), np.nan)
    return weighted(values, thickness)


def reason_key(name):
    name = str(name).lower()
    for token, result in [('large stones', 'large_stones'), ('small stones', 'small_stones'),
                          ('clayey', 'clayey'), ('sandy', 'sandy'), ('dust', 'dust'),
                          ('ground water', 'groundwater'), ('flooding', 'flooding'), ('slope', 'slope')]:
        if token in name:
            return result
    raise ValueError(f'Unmapped NRCS reason: {name}')


def aggregate(tables, keys):
    mu = tables['mapunit'].rename(columns={s: d[0] for s, d in MU.items()}).copy()
    co = tables['component'].copy()
    hz = tables['horizon'].copy()
    mo = tables['monthly'].copy()
    interp = tables['interpretation'].copy()
    assert not mu.mukey.duplicated().any() and not co.cokey.duplicated().any() and not hz.chkey.duplicated().any()
    assert not mo.duplicated(['cokey', 'monthseq']).any()
    for column in ['comppct_r']:
        co[column] = pd.to_numeric(co[column], errors='coerce')
    for source, (name, _, units, _) in MU.items():
        if units != 'category':
            mu[name] = pd.to_numeric(mu[name], errors='coerce')
        else:
            mu[name] = mu[name].replace(r'^\s*$', np.nan, regex=True)
    for column in ['hzdept_r', 'hzdepb_r', *HORIZONS]:
        hz[column] = pd.to_numeric(hz[column], errors='coerce')
    component_records = []
    for cokey, part in hz.groupby('cokey'):
        rec = {'cokey': cokey}
        for source, (target, _, _, _) in HORIZONS.items():
            for top, bottom in [(0, 30), (0, 10)]:
                rec[f'{target}_{top}_{bottom}'] = horizon_average(part, source, top, bottom)
        component_records.append(rec)
    components = co.merge(pd.DataFrame(component_records), on='cokey', how='left', validate='one_to_one')
    for event, frequency, duration in [('flood', 'flodfreqcl', 'floddurcl'), ('pond', 'pondfreqcl', 'ponddurcl')]:
        values = mo[duration].fillna('').astype(str).str.strip().str.lower().map(DURATION)
        none = mo[frequency].fillna('').astype(str).str.strip().str.lower().eq('none')
        mo[f'soil_{event}_duration_max_code'] = values.mask(values.isna() & none, 0.)
    mo['soil_pond_depth_max_cm'] = pd.to_numeric(mo.ponddep_r, errors='coerce')
    none = mo.pondfreqcl.fillna('').astype(str).str.strip().str.lower().eq('none')
    mo.loc[none & mo.soil_pond_depth_max_cm.isna(), 'soil_pond_depth_max_cm'] = 0.
    monthly_fields = ['soil_flood_duration_max_code', 'soil_pond_duration_max_code', 'soil_pond_depth_max_cm']
    monthly = mo.groupby('cokey')[monthly_fields].max().reset_index()
    components = components.merge(monthly, on='cokey', how='left', validate='one_to_one')
    physical = [f'{target}_{top}_{bottom}' for target, *_ in HORIZONS.values() for top, bottom in [(0, 30), (0, 10)]]
    records = []
    for mukey, part in components.groupby('mukey'):
        rec = {'mukey': mukey}
        for column in physical:
            value = weighted(part[column], part.comppct_r)
            if column.startswith('ksat_') and np.isfinite(value):
                value = 10. ** value
            elif column.startswith('ph_') and np.isfinite(value) and value > 0:
                value = -np.log10(value)
            rec[column] = value
            rec[column + '_component_coverage_pct'] = float(part.loc[part[column].notna(), 'comppct_r'].sum())
        substantial = part.loc[part.comppct_r >= 15]
        for column in monthly_fields:
            rec[column] = substantial[column].max()
        available = part.loc[part.runoff.notna() & part.runoff.astype(str).str.strip().ne('')]
        if len(available):
            ranked = available.groupby('runoff').comppct_r.sum().sort_values(ascending=False, kind='stable')
            rec['runoff_class'] = str(ranked.index[0])
            rec['runoff_reported_component_pct'] = float(available.comppct_r.sum())
        else:
            rec['runoff_class'] = np.nan
            rec['runoff_reported_component_pct'] = 0.
        records.append(rec)
    result = pd.DataFrame({'mukey': sorted(keys)}).merge(mu, on='mukey', how='left', validate='one_to_one')
    result = result.merge(pd.DataFrame(records), on='mukey', how='left', validate='one_to_one')

    # Keep reason missingness. A missing numeric reason is never converted to no limitation.
    interp['comppct_r'] = pd.to_numeric(interp.comppct_r, errors='coerce')
    interp['interphr'] = pd.to_numeric(interp.interphr, errors='coerce')
    interp['ruledepth'] = pd.to_numeric(interp.ruledepth, errors='coerce')
    reasons = interp.loc[interp.ruledepth > 0].copy()
    reasons['reason'] = reasons.rulename.map(reason_key)
    reason_rows = []
    for mukey in sorted(keys):
        rec = {'mukey': mukey}
        part = reasons.loc[reasons.mukey.eq(mukey) & (reasons.comppct_r >= 15)]
        for reason in REASONS:
            p = part.loc[part.reason.eq(reason)]
            assert not p.cokey.duplicated().any()
            rec['reason_' + reason] = weighted(p.interphr, p.comppct_r)
            rec['reason_' + reason + '_reported_component_pct'] = float(p.loc[p.interphr.notna(), 'comppct_r'].sum())
        rec['reported_limiting_reasons'] = '; '.join(REASONS[k][0] for k in REASONS if np.isfinite(rec['reason_' + k]) and rec['reason_' + k] > 0)
        reason_rows.append(rec)
    result = result.merge(pd.DataFrame(reason_rows), on='mukey', validate='one_to_one')

    restrictions = tables['restrictions'].copy()
    result['restrictive_layer_depth_cm'] = np.nan
    result['restrictive_layer_kind'] = pd.Series(np.nan, index=result.index, dtype=object)
    if len(restrictions):
        for c in ['comppct_r', 'resdept_r']:
            restrictions[c] = pd.to_numeric(restrictions[c], errors='coerce')
        restrictions = restrictions.loc[(restrictions.comppct_r >= 15) & restrictions.resdept_r.notna()]
        for mukey, part in restrictions.groupby('mukey'):
            shallow = part.sort_values('resdept_r').iloc[0]
            result.loc[result.mukey.eq(mukey), 'restrictive_layer_depth_cm'] = shallow.resdept_r
            result.loc[result.mukey.eq(mukey), 'restrictive_layer_kind'] = shallow.reskind
    fragments = tables['surface_fragments'].copy()
    result['surface_fragment_cover_pct'] = np.nan
    if len(fragments):
        for c in ['comppct_r', 'sfragcov_r']:
            fragments[c] = pd.to_numeric(fragments[c], errors='coerce')
        by_component = fragments.groupby(['mukey', 'cokey', 'comppct_r'], dropna=False).sfragcov_r.sum(min_count=1).reset_index()
        for mukey, part in by_component.groupby('mukey'):
            result.loc[result.mukey.eq(mukey), 'surface_fragment_cover_pct'] = weighted(part.sfragcov_r, part.comppct_r)
    return result, components, reasons


def dictionary():
    rows = []
    for source, (field, label, units, group) in MU.items():
        rows.append({'field': field, 'label': label, 'units': units, 'group': group,
                     'source': 'muaggatt.' + source, 'aggregation': 'Published NRCS map-unit aggregate; retained without rescaling or reclassification.'})
    for source, (target, label, units, group) in HORIZONS.items():
        for top, bottom in [(0, 30), (0, 10)]:
            extra = 'Conductivity uses a geometric mean; zeros floored at 1e-6 micrometres/second.' if source == 'ksat_r' else 'pH aggregated through hydrogen activity.' if source == 'ph1to1h2o_r' else ''
            rows.append({'field': f'{target}_{top}_{bottom}', 'label': f'{label} ({top}–{bottom} cm)', 'units': units, 'group': group,
                         'source': 'chorizon.' + source, 'aggregation': f'Depth-overlap weighted within {top}–{bottom} cm, then component-percent weighted over available data. ' + extra})
    for field, label, units, group, source, method in [
        ('soil_flood_duration_max_code', 'Maximum reported flood-duration class', 'ordinal 0–5; not days', 'Wetness', 'comonth.floddurcl/flodfreqcl', 'Annual maximum reported monthly value over components >=15%; zero derived only from explicit None frequency.'),
        ('soil_pond_duration_max_code', 'Maximum reported ponding-duration class', 'ordinal 0–5; not days', 'Wetness', 'comonth.ponddurcl/pondfreqcl', 'Annual maximum reported monthly value over components >=15%; zero derived only from explicit None frequency.'),
        ('soil_pond_depth_max_cm', 'Maximum reported ponding depth', 'cm', 'Wetness', 'comonth.ponddep_r/pondfreqcl', 'Maximum reported monthly depth over components >=15%; zero derived only from explicit None frequency.'),
        ('runoff_class', 'Dominant reported runoff class', 'category', 'Wetness', 'component.runoff', 'Component-percentage plurality among reported categories; coverage exported.'),
        ('restrictive_layer_depth_cm', 'Shallowest reported restrictive layer', 'cm', 'Surface', 'corestrictions.resdept_r', 'Shallowest reported restriction among components >=15%; no row is unknown, not zero.'),
        ('restrictive_layer_kind', 'Kind of shallowest reported restriction', 'category', 'Surface', 'corestrictions.reskind', 'Kind paired with the selected reported depth.'),
        ('surface_fragment_cover_pct', 'Reported surface fragment cover', '%', 'Surface', 'cosurffrags.sfragcov_r', 'Summed within component, then component-percent weighted over reported data. Absent records stay unknown.'),
    ]:
        rows.append(dict(field=field, label=label, units=units, group=group, source=source, aggregation=method))
    for k, (label, group) in REASONS.items():
        rows.append({'field': 'reason_' + k, 'label': 'NRCS reported limitation: ' + label, 'units': '0–1 numeric limitation', 'group': group,
                     'source': 'cointerp.interphr; URB/REC - Paths and Trails subrule',
                     'aggregation': 'Component-percent weighted over numerically rated components >=15%. Missing reasons stay missing; positive values describe reported limitations, not mapped within-unit locations.'})
    return pd.DataFrame(rows)


def map_frame(ax, units, boundary):
    w, s, e, n = boundary.total_bounds
    ax.set_xlim(w - 140, e + 140)
    ax.set_ylim(s - 170, n + 170)
    ax.set_aspect('equal')
    boundary.boundary.plot(ax=ax, color='#303d47', linewidth=.65, zorder=8)
    ax.set_axis_off()
    x, y = w + 90, s - 70
    ax.plot([x, x + 500], [y, y], color='#25333d', lw=2)
    ax.text(x + 250, y + 25, '500 m', ha='center', fontsize=8)
    ax.annotate('Grid N', xy=(.955, .96), xytext=(.955, .84), xycoords='axes fraction', ha='center', fontsize=8,
                arrowprops={'arrowstyle': '-|>', 'color': '#25333d'})


def numeric_map(ax, fig, units, boundary, field, title, label, cmap='YlOrBr', limits=None, log=False, missing='Unknown / unreported'):
    from matplotlib.colors import Normalize, LogNorm
    from matplotlib.patches import Patch
    land = units.loc[~units.water_or_misc]
    good = land.loc[land[field].notna()]
    unknown = land.loc[land[field].isna()]
    if len(unknown):
        unknown.plot(ax=ax, color='#e1e1e1', edgecolor='#b8b8b8', hatch='///', linewidth=.25)
    finite = good[field].to_numpy(float)
    if limits is None:
        low, high = (float(finite.min()), float(finite.max())) if len(finite) else (0., 1.)
        if abs(high - low) < 1e-10:
            low, high = (0., max(high, 1.))
    else:
        low, high = limits
    norm = LogNorm(max(low, 1e-6), max(high, max(low, 1e-6) * 1.01)) if log else Normalize(low, high)
    if len(good):
        good.plot(ax=ax, column=field, cmap=cmap, norm=norm, edgecolor='white', linewidth=.25)
        cb = fig.colorbar(__import__('matplotlib').cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation='horizontal', fraction=.045, pad=.025, shrink=.8)
        cb.set_label(label, fontsize=8)
        cb.ax.tick_params(labelsize=7)
    for name, color in [('Water', '#69a7ca'), ('Pits and Dumps', '#a5a5a5')]:
        part = units.loc[units.muname.eq(name)]
        if len(part):
            part.plot(ax=ax, color=color, edgecolor='white', linewidth=.3)
    map_frame(ax, units, boundary)
    ax.set_title(title, fontsize=11, pad=5)
    if len(unknown):
        ax.legend(handles=[Patch(facecolor='#e1e1e1', edgecolor='#aaa', hatch='///', label=missing)], loc='upper left', fontsize=7, framealpha=.95)


def make_figures(units, boundary, out, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, (ax, side) = plt.subplots(1, 2, figsize=(13, 7.5), gridspec_kw={'width_ratios': [1.7, 1]})
    for category, color in CLASS_COLORS.items():
        part = units.loc[units.soil_constraint_class.eq(category)]
        if len(part):
            part.plot(ax=ax, color=color, edgecolor='white', linewidth=.5, hatch='///' if category == 'Not rated / unknown' else None)
    map_frame(ax, units, boundary)
    for row in units.loc[units.area_acres >= 10].itertuples():
        geom = max(row.geometry.geoms, key=lambda g: g.area) if row.geometry.geom_type == 'MultiPolygon' else row.geometry
        p = geom.representative_point()
        ax.text(p.x, p.y, row.MUSYM, fontsize=8, ha='center', va='center', weight='bold', bbox={'facecolor': 'white', 'alpha': .8, 'edgecolor': 'none', 'pad': 1.5})
    ax.set_title('NRCS Paths and Trails limitation class', fontsize=13)
    side.axis('off')
    side.text(0, .98, 'Eight parcels | 557.3 acres', fontsize=13, weight='bold', va='top')
    handles = []
    for row in summary.itertuples():
        if row.area_acres <= 0:
            continue
        acres = f'{row.area_acres:.1f}' if row.area_acres >= .05 else '<0.1'
        share = f'{row.parcel_pct:.1f}' if row.parcel_pct >= .05 else '<0.1'
        handles.append(Patch(facecolor=CLASS_COLORS[row.soil_constraint_class], label=f'{row.soil_constraint_class}\n{acres} acres ({share}%)'))
    side.legend(handles=handles, loc='upper left', bbox_to_anchor=(-.02, .91), fontsize=10, frameon=False, labelspacing=1.2)
    side.text(0, .43, 'How to use this map', fontsize=11, weight='bold')
    side.text(0, .39, textwrap.fill('Very limited indicates soil-related difficulties for the specified trail use; it does not mean trails are prohibited. Somewhat limited still requires site-specific attention.', 48), fontsize=10, va='top', linespacing=1.5)
    side.text(0, .18, textwrap.fill('Numbers label soil map units. Limiting reasons and soil properties are shown separately. Survey units do not identify precise wet patches or current trail conditions.', 48), fontsize=9, va='top', color='#46535c', linespacing=1.5)
    fig.suptitle('Goat Island Preserve | soil constraints for trail planning', fontsize=16, y=.98)
    fig.text(.035, .025, 'Source: USDA NRCS SSURGO / Soil Data Access. Full parcel boundary retained, including water.\nPublished limitation classes; no additional weighted index or ML classification. Areas measured in EPSG:26914.', fontsize=8.5)
    fig.subplots_adjust(left=.025, right=.975, top=.91, bottom=.12, wspace=.08)
    fig.savefig(out / 'soil_trail_constraints.png', dpi=190, facecolor='white')
    plt.close(fig)

    def panels(filename, heading, specs, note, figsize=(14, 10), cols=2):
        rows = int(np.ceil(len(specs) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=figsize, squeeze=False)
        for ax, spec in zip(axes.flat, specs):
            numeric_map(ax, fig, units, boundary, **spec)
        for ax in list(axes.flat)[len(specs):]:
            ax.axis('off')
        fig.suptitle(heading, fontsize=16, y=.98)
        if 'Blue =' not in note:
            note += '\nBlue = Water map unit; grey = miscellaneous land.'
        fig.text(.04, .025, note, fontsize=8.5, color='#46535c', va='bottom')
        fig.subplots_adjust(left=.03, right=.97, top=.91, bottom=.13, hspace=.33, wspace=.05)
        fig.savefig(out / filename, dpi=170, facecolor='white')
        plt.close(fig)

    panels('soil_wetness_context.png', 'Goat Island soils | wetness context', [
        dict(field='hydric_pct', title='Hydric component share', label='Reported map-unit components (%)', cmap='YlGnBu', limits=(0, 100)),
        dict(field='ponding_pct', title='Ponding presence share', label='Reported map-unit components (%)', cmap='YlGnBu', limits=(0, 100)),
        dict(field='soil_water_table_min_cm', title='Minimum annual water-table depth', label='Depth below ground (cm)', cmap='Blues_r', limits=(0, 100)),
        dict(field='reason_flooding', title='Reported NRCS trail limitation: flooding', label='Reported numeric limitation (0–1)', cmap='YlGnBu', limits=(0, 1), missing='No numeric reason reported'),
    ], 'Soil-survey wetness describes survey context, not FEMA zones or current moisture. Hydric/ponding shares are component proportions.\nUnknown depth/reason values remain hatched; they are not converted to favourable conditions. Blue = water map unit; grey = miscellaneous land.')

    panels('soil_surface_conditions.png', 'Goat Island soils | surface conditions (0–10 cm)', [
        dict(field='clay_pct_0_10', title='Clay content', label='Clay (%)', limits=(0, 100)),
        dict(field='sand_pct_0_10', title='Sand content', label='Sand (%)', cmap='YlOrBr', limits=(0, 100)),
        dict(field='plasticity_index_0_10', title='Plasticity index', label='Water-content interval (percentage points)', cmap='OrRd'),
        dict(field='ksat_um_s_0_10', title='Saturated hydraulic conductivity', label='Geometric mean (micrometres/second; log scale)', cmap='YlGnBu', log=True),
    ], 'Depth-overlap and component-percentage averages of reported values; mapped support remains the soil survey unit.\nPermeability, texture and plasticity are supporting properties, not independent equally weighted constraint scores.')

    erosion = {'Erosion hazard slight': 1., 'Erosion hazard moderate': 2., 'Erosion hazard severe': 3., 'Erosion hazard very severe': 4.}
    units = units.copy()
    units['erosion_display'] = units.soil_road_trail_erosion_hazard.map(erosion)
    panels('soil_stability_context.png', 'Goat Island soils | stability and density context', [
        dict(field='linear_extensibility_pct_0_30', title='Shrink–swell proxy: linear extensibility', label='Linear extensibility (%)', cmap='OrRd'),
        dict(field='erodibility_kf_0_30', title='Water erodibility factor Kf', label='US customary K-factor units', cmap='YlOrBr'),
        dict(field='bulk_density_0_10', title='Surface bulk density at 1/3 bar', label='Reported density (g/cm³)', cmap='Purples'),
        dict(field='reason_dust', title='Reported NRCS trail limitation: dust', label='Reported numeric limitation (0–1)', cmap='YlOrBr', limits=(0, 1), missing='No numeric reason reported'),
    ], 'These are soil-survey estimates. Bulk density does not establish current trail compaction or load-bearing capacity.\nErodibility and shrink–swell are distinct properties; they have not been converted into a new weighted stability index.')

    panels('soil_limiting_reasons.png', 'Goat Island soils | reported NRCS trail-limiting reasons', [
        dict(field='reason_' + k, title=REASONS[k][0], label='Reported numeric limitation (0–1)', cmap='YlOrRd', limits=(0, 1), missing='No numeric reason reported')
        for k in ['clayey', 'sandy', 'groundwater', 'flooding', 'dust', 'large_stones']
    ], 'Reason ratings are component-weighted over numerically rated components comprising at least 15% of a map unit.\nHatching means no numeric rating was reported; it does not establish that the limiting factor is absent. Soil components are not located within polygons.', figsize=(15, 11), cols=3)

    panels('soil_ecological_context.png', 'Goat Island soils | ecological context (0–30 cm)', [
        dict(field='organic_matter_pct_0_30', title='Organic matter', label='Organic matter (%)', cmap='YlGn'),
        dict(field='ph_0_30', title='Soil pH', label='pH (1:1 soil–water)', cmap='viridis'),
        dict(field='available_water_capacity_0_30', title='Plant-available water capacity', label='Available water (cm/cm)', cmap='YlGnBu'),
    ], 'Ecological context is retained alongside trail limitations. No automatic trail penalty is assigned to pH or organic matter.\nAvailable water capacity describes plant-available water, not flood duration or present ground moisture.', figsize=(15, 6), cols=3)

    # These categories have distinct meanings; display them without creating an ordinal score.
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fields = [('drainage_class', 'Dominant drainage class'), ('soil_flood_frequency', 'Soil flooding frequency'),
              ('soil_hydrologic_group', 'Dominant hydrologic soil group'), ('runoff_class', 'Dominant reported runoff class')]
    palette = ['#caa36a', '#87b7b0', '#718eae', '#ae8ba7', '#83a56c', '#dc9b80', '#b0a563']
    for ax, (field, title) in zip(axes.flat, fields):
        land = units.loc[~units.water_or_misc]
        categories = sorted(land[field].dropna().unique())
        colors = dict(zip(categories, palette))
        land.plot(ax=ax, color=land[field].map(colors).fillna('#dedede'), edgecolor='white', linewidth=.3)
        for name, color in [('Water', '#69a7ca'), ('Pits and Dumps', '#a5a5a5')]:
            part = units.loc[units.muname.eq(name)]
            if len(part):
                part.plot(ax=ax, color=color, edgecolor='white', linewidth=.3)
        map_frame(ax, units, boundary)
        ax.set_title(title, fontsize=12)
        handles = [Patch(facecolor=colors[v], label=v) for v in categories]
        if land[field].isna().any():
            handles.append(Patch(facecolor='#dedede', label='Unknown'))
        ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(0, -.025), ncol=2, fontsize=8, frameon=False)
    fig.suptitle('Goat Island soils | drainage, flooding and runoff context', fontsize=16, y=.98)
    fig.text(.04, .02, 'Soil-survey flooding frequency is distinct from FEMA flood zones. Hydrologic group describes runoff potential when wet.\nLiteral None means no reported flooding; unknown categories are retained. Blue = water map unit; grey = miscellaneous land.', fontsize=8.5)
    fig.subplots_adjust(left=.025, right=.975, top=.91, bottom=.16, hspace=.35, wspace=.06)
    fig.savefig(out / 'soil_drainage_runoff.png', dpi=170, facecolor='white')
    plt.close(fig)

    coverage = pd.read_csv(out / 'attribute_coverage.csv')
    chosen = ['hydric_pct', 'soil_paths_trails_score', 'clay_pct_0_10', 'plasticity_index_0_10', 'bulk_density_0_10',
              'soil_water_table_min_cm', 'soil_flood_duration_max_code', 'restrictive_layer_depth_cm', 'surface_fragment_cover_pct']
    d = coverage.set_index('field').loc[chosen].iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh(d.label, d.assessable_soil_area_known_pct, color='#367e92')
    for i, value in enumerate(d.assessable_soil_area_known_pct):
        ax.text(min(value + 1, 98), i, f'{value:.1f}%', va='center', ha='right' if value > 95 else 'left', color='white' if value > 95 else '#25333d', fontsize=9)
    ax.set_xlim(0, 105)
    ax.set_xlabel('Assessable soil-map-unit area with a reported value (%)')
    ax.set_title('Goat Island | soil attribute availability', fontsize=14)
    fig.text(.02, .025, 'Water and Pits/Dumps excluded from denominator. Availability does not locate components or establish measurement precision.', fontsize=8)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(out / 'soil_data_coverage.png', dpi=180, facecolor='white')
    plt.close(fig)


def verify_aggregation():
    part = pd.DataFrame({'hzdept_r': [0., 10.], 'hzdepb_r': [10., 40.], 'claytotal_r': [10., 40.], 'ksat_r': [1., 100.], 'ph1to1h2o_r': [6., 8.]})
    assert abs(horizon_average(part, 'claytotal_r', 0, 30) - 30) < 1e-10
    assert abs(horizon_average(part, 'claytotal_r', 0, 10) - 10) < 1e-10
    assert abs(weighted([30., 50.], [70., 30.]) - 36) < 1e-10
    assert np.isnan(weighted([np.nan], [100.]))
    assert abs(horizon_average(part, 'ksat_r', 0, 30) - 4/3) < 1e-10


def run(root, refresh_sources=False):
    root = Path(root).resolve()
    data = root / 'goat_island_outputs'
    out = data / 'soils'
    out.mkdir(exist_ok=True)
    (out / 'source_tables').mkdir(exist_ok=True)
    protected_paths = [data / 'ml_land_cover_v2/selection.json', data / 'ml_land_cover_v2/land_cover_2022_2m.tif',
                       data / 'environmental_constraints/manifest.json', root / 'notebooks/trail_corridor_screening.py',
                       root / 'notebooks/Final goat island data.ipynb']
    protected = {str(p): sha(p) for p in protected_paths if p.exists()}
    verify_aggregation()
    boundary_path = data / 'preserve_boundary.geojson'
    boundary = gpd.read_file(boundary_path).to_crs(CRS)
    assert int(boundary.parcel_count.iloc[0]) == 8, 'Expected the confirmed eight-parcel boundary.'
    roi = union_all(boundary.geometry)
    source = data / 'soils/goat_island_soils.gpkg'
    units = gpd.read_file(source, layer='soil_units').to_crs(CRS)[['mukey', 'MUSYM', 'muname', 'geometry']]
    units.geometry = units.geometry.intersection(roi)
    units = units.loc[~units.geometry.is_empty & (units.area > 0)].copy()
    units.mukey = units.mukey.map(key)
    units = units.dissolve(by=['mukey', 'MUSYM', 'muname'], dropna=False).reset_index()
    assert len(units) == 9 and units.mukey.is_unique
    coverage = union_all(units.geometry)
    assert roi.symmetric_difference(coverage).area < 1., 'Soil geometries do not cover the confirmed boundary.'
    assert abs(units.area.sum() - coverage.area) < 1., 'Overlapping soil polygons would inflate acreage.'
    tables = retrieve(set(units.mukey), out, refresh_sources)
    attributes, components, reasons = aggregate(tables, set(units.mukey))
    units = units.merge(attributes, on='mukey', how='left', validate='one_to_one')
    units['area_acres'] = units.area / ACRE
    units['parcel_pct'] = units.area / roi.area * 100
    units['water_or_misc'] = units.muname.isin(['Water', 'Pits and Dumps'])
    allowed = ['Not limited', 'Somewhat limited', 'Very limited']
    units['soil_constraint_class'] = units.soil_paths_trails_class.where(units.soil_paths_trails_class.isin(allowed), 'Not rated / unknown')
    units.loc[units.muname.eq('Water'), 'soil_constraint_class'] = 'Water map unit'
    units['soil_constraint_index'] = units.soil_paths_trails_score.where(units.soil_paths_trails_class.isin(allowed) & ~units.water_or_misc)
    units['assessable_soil'] = ~units.water_or_misc
    units = units.sort_values('area_acres', ascending=False).reset_index(drop=True)
    assert units.soil_constraint_index.dropna().between(0, 1).all()
    for name in ['sand_pct', 'silt_pct', 'clay_pct', 'organic_matter_pct']:
        for depth in ['0_10', '0_30']:
            assert units[f'{name}_{depth}'].dropna().between(0, 100).all()
    units.to_file(out / 'soil_constraints.gpkg', layer='soil_constraints', driver='GPKG')
    units.to_crs(4326).to_file(out / 'soil_trail_limitations.geojson', driver='GeoJSON')
    units.drop(columns='geometry').to_csv(out / 'map_unit_attributes.csv', index=False)
    components.to_csv(out / 'component_attributes.csv', index=False)
    reasons.to_csv(out / 'component_limiting_reasons.csv', index=False)
    info = dictionary()
    info.to_csv(out / 'data_dictionary.csv', index=False)
    area = units.groupby('soil_constraint_class')[['area_acres', 'parcel_pct']].sum().reindex(CLASS_COLORS, fill_value=0).reset_index()
    area.to_csv(out / 'soil_constraint_area_summary.csv', index=False)
    official = units.groupby('soil_paths_trails_class', dropna=False)[['area_acres', 'parcel_pct']].sum().reset_index()
    official.to_csv(out / 'nrcs_rating_area_summary.csv', index=False)
    availability = []
    for row in info.itertuples():
        values = units[row.field]
        known = values.notna()
        if row.units == 'category':
            known &= ~values.fillna('').astype(str).str.contains('not rated|unknown', case=False, regex=True)
        availability.append({'field': row.field, 'label': row.label, 'group': row.group,
                             'map_units_with_values': int(known.sum()), 'known_parcel_acres': float(units.loc[known, 'area_acres'].sum()),
                             'parcel_area_known_pct': float(units.loc[known, 'parcel_pct'].sum()),
                             'assessable_soil_area_known_pct': float(100 * units.loc[known & units.assessable_soil, 'area_acres'].sum() / units.loc[units.assessable_soil, 'area_acres'].sum())})
    pd.DataFrame(availability).to_csv(out / 'attribute_coverage.csv', index=False)
    reason_summary = []
    for k, (label, _) in REASONS.items():
        reported = units['reason_' + k].notna() & units.assessable_soil
        positive = (units['reason_' + k] > 0) & units.assessable_soil
        reason_summary.append({'reason': label, 'reported_rating_acres': float(units.loc[reported, 'area_acres'].sum()),
                               'map_unit_acres_with_positive_limitation': float(units.loc[positive, 'area_acres'].sum()),
                               'meaning': 'Whole map units containing reported limiting components; reasons overlap and are not additive or precisely located.'})
    pd.DataFrame(reason_summary).to_csv(out / 'limiting_reason_area_summary.csv', index=False)
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'boundary_path': str(boundary_path),
                'boundary_file_sha256': sha(boundary_path), 'boundary_hash': hashlib.sha256(gpd.read_file(boundary_path).geometry.iloc[0].wkb).hexdigest(),
                'parcel_count': 8, 'parcel_ids': sorted(str(boundary.parcel_ids.iloc[0]).split(';')),
                'selected_parcel_acres': roi.area / ACRE, 'soil_coverage_pct': coverage.area / roi.area * 100,
                'soil_map_units': len(units), 'soil_geometry_source': str(source), 'soil_geometry_sha256': sha(source),
                'sources': SOURCES, 'source_receipts': 'source_receipts.json', 'property_fields': len(info),
                'original_20_attributes': 'All retained; Ksat stored as a geometric mean in micrometres/second instead of its log10 transform.',
                'primary_score': 'Published muaggatt.urbrecptwta; no custom sum of all properties. NRCS class and score kept separately.',
                'supporting_maps': 'Raw or published supporting properties/reasons, not additional independently weighted indices.',
                'resolution': 'SSURGO vector map-unit support. No artificial 2 m or 10 m soil detail; no raster output.',
                'missingness': 'Unknown retained; no regional median imputation. Literal None flooding means no reported flooding. Missing fragments/reasons/depth are never set to zero.',
                'pH_and_organic_matter': 'Retained as ecological context without automatic trail-constraint weights.',
                'duration': 'Ordinal codes, not days: None=0, extremely brief=1, very brief=2, brief=3, long=4, very long=5; reported maxima may have incomplete information.',
                'soil_vs_flood': 'Soil survey flooding/ponding context remains distinct from FEMA exposure and hydrography.',
                'component_support': 'Components are not geographically located within map units; reported reason acres overlap.',
                'integration': 'Ready for explicit future integration through soil_constraint_index/class and uncertainty fields. Existing Notebook 03 and 09 scores are unchanged.',
                'limits': 'Exploratory trail planning context; not measured trail conditions, field-validated routing, a legal restriction or an inundation-depth model.'}
    dump(out / 'soil_assessment_manifest.json', manifest)
    for path, expected in protected.items():
        assert sha(path) == expected, f'Protected project file changed: {path}'
    dump(out / 'verification.json', {'geometry_coverage_verified': True, 'no_polygon_overlap': True, 'parcel_count': 8,
                                   'area_summary_sums_to_parcel_area': bool(abs(area.area_acres.sum() - roi.area / ACRE) < 1e-6),
                                   'aggregation_hand_calculations_passed': True, 'missing_values_not_imputed': True,
                                   'protected_artifacts_unchanged': True, 'protected_hashes': protected})
    (out / 'README.txt').write_text(
        'Goat Island soil constraints\n\n'
        'Run notebooks/02c_Soil_Constraints.ipynb. Outputs cover eight parcels (~557.3 acres).\n'
        'The main map and soil_constraint_index retain published NRCS Paths and Trails ratings.\n'
        'Supporting tables show wetness, surface properties, stability and reported limiting reasons.\n'
        'All 20 prior soil attributes are retained, with additional 0–10 cm profiles, plasticity, liquid limit, bulk density, available water capacity, runoff, restrictions and surface fragments where reported.\n'
        'Read data_dictionary.csv for all field definitions and aggregation rules. Do not treat all fields as independent scores.\n'
        'Missing values stay unknown. No field validation, artificial fine soil detail, or flood-duration estimate is implied.\n'
        'Component/reason acreage describes whole map units and is not additive. Review source_receipts.json for exact queries and retrieval dates.\n'
        'The new assessment does not alter the selected ML model, existing environmental score, trail-corridor weights, or the teammate flood notebook.\n', encoding='utf-8')
    print(area.to_string(index=False), flush=True)
    print('Saved standalone soil assessment:', out, flush=True)
    return out


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--refresh-sources', action='store_true')
    args = parser.parse_args()
    run(args.root, args.refresh_sources)
