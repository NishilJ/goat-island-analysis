"""Map cached SSURGO polygons without inventing finer-resolution soil detail."""
from pathlib import Path
import hashlib
import json
import textwrap
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely import union_all

ACRE=4046.8564224
CRS=26914
SOURCE_URL='https://www.nrcs.usda.gov/resources/data-and-reports/soil-survey-geographic-database-ssurgo'

def map_frame(ax,boundary,drainage=None):
    from matplotlib.offsetbox import AnchoredText
    boundary.boundary.plot(ax=ax,color='#343c43',linewidth=.65,zorder=4)
    if drainage is not None and len(drainage):
        drainage.plot(ax=ax,color='#146fa8',linewidth=1.3,linestyle='--',zorder=5)
    w,s,e,n=boundary.total_bounds
    ax.set_xlim(w-120,e+120);ax.set_ylim(s-130,n+130)
    ax.set_aspect('equal');ax.set_xlabel('UTM easting (m)');ax.set_ylabel('UTM northing (m)')
    ax.ticklabel_format(style='plain',useOffset=False)
    ax.tick_params(labelsize=8);ax.tick_params(axis='x',labelrotation=20)
    x=w+80;y=s+60
    ax.plot([x,x+500],[y,y],color='#28323c',lw=2)
    for xx in [x,x+500]:ax.plot([xx,xx],[y-15,y+15],color='#28323c',lw=1)
    ax.text(x+250,y+32,'500 m',ha='center',fontsize=8)
    ax.annotate('Grid N',xy=(.955,.95),xytext=(.955,.84),xycoords='axes fraction',
        ha='center',fontsize=8,arrowprops={'arrowstyle':'-|>','color':'#28323c'})

def run(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.colors import Normalize
    root=Path(root);data=root/'goat_island_outputs';out=data/'soils';out.mkdir(exist_ok=True)
    source=data/'ml_land_cover_v2/soils/goat_soils.gpkg'
    boundary=gpd.read_file(data/'preserve_boundary.geojson').to_crs(CRS)
    parcel_count=int(boundary.parcel_count.iloc[0]) if 'parcel_count' in boundary else 7
    hydro_path=data/'hydrography/parsons_slough.geojson'
    drainage=gpd.read_file(hydro_path).to_crs(CRS) if hydro_path.exists() else None
    roi=union_all(boundary.geometry)
    raw=gpd.read_file(source,layer='soil_units').to_crs(CRS)
    for field in ['drainage_class','soil_flood_frequency']:
        raw[field]=raw[field].replace(r'^\s*$',pd.NA,regex=True)
    units=raw.loc[raw.intersects(roi)].copy()
    units.geometry=units.geometry.intersection(roi)
    units=units.loc[~units.geometry.is_empty & (units.area>0)].copy()
    keys=['mukey','MUSYM','muname','hydric_pct','drainage_class','soil_flood_frequency','ponding_pct']
    units=units[keys+['geometry']].dissolve(by=keys,dropna=False).reset_index()
    units['area_acres']=units.area/ACRE
    units['parcel_pct']=100*units.area/roi.area
    units=units.sort_values('area_acres',ascending=False).reset_index(drop=True)
    units['map_label']=units.MUSYM.astype(str)
    units['source']='USDA NRCS SSURGO; cached local export'
    units['water_or_misc']=units.muname.str.lower().isin(['water','pits and dumps'])
    units.to_crs(4326).to_file(out/'soil_units_selected_parcels.geojson',driver='GeoJSON')
    units.to_file(out/'goat_island_soils.gpkg',layer='soil_units',driver='GPKG')
    units.drop(columns='geometry').to_csv(out/'soil_map_unit_summary.csv',index=False)
    for col in ['drainage_class','soil_flood_frequency']:
        table=units.assign(rating=units[col].fillna('Not rated / missing')).groupby('rating',dropna=False)[['area_acres','parcel_pct']].sum().reset_index()
        table.to_csv(out/f'{col}_summary.csv',index=False)
    coverage=union_all(units.geometry)
    manifest={'source':str(source),'source_url':SOURCE_URL,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'crs_for_area':'EPSG:26914','selected_parcel_acres':roi.area/ACRE,
        'covered_acres':coverage.area/ACRE,'coverage_pct':100*coverage.area/roi.area,
        'polygon_overlap_acres':(units.area.sum()-coverage.area)/ACRE,
        'map_unit_count':len(units),'mapped_support':'Original SSURGO vector map-unit polygons, clipped to selected parcels; no upsampling.',
        'interpretation':'Hydric share is map-unit component composition, not spatially located subpolygon hydric soil or present ground moisture. Water/miscellaneous units are separately styled.',
        'flooding':'SSURGO dominant soil flooding-frequency rating; not FEMA flood zone or modeled depth.',
        'source_provenance':json.loads((source.parent/'local_soil_provenance.json').read_text(encoding='utf-8'))}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(units[['MUSYM','muname','area_acres','parcel_pct','hydric_pct','drainage_class','soil_flood_frequency']].to_string(index=False),flush=True)
    print(json.dumps({k:manifest[k] for k in ['selected_parcel_acres','covered_acres','coverage_pct','polygon_overlap_acres','map_unit_count']},indent=2),flush=True)
    return out

if __name__=='__main__':
    run(Path(r'C:/Users/Nishil/Documents/GitHub/goat-island-analysis'))
