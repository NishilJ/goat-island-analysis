"""Load the confirmed project parcels, including the supplemental eastern tract."""
from pathlib import Path
import json
import geopandas as gpd
import pandas as pd
from shapely import force_2d, union_all, normalize

GOAT_ISLAND_PARCEL_IDS = [
    '65079661510030000', '65130905010020000', '65130905010030000',
    '65130905010050000', '65130905010060000', '65146334010100000',
    '65146334010140000', '65055362010020100',
]
BOUNDARY_SOURCE = ('Park_Parcels/Park_Parcles.shp plus supplemental_project_parcels.geojson; '
                   'eight project-confirmed parcels, including full recorded eastern tract')

def load_project_parcels(parcel_path):
    parcel_path=Path(parcel_path)
    parcels=gpd.read_file(parcel_path)
    if parcels.crs is None:
        raise ValueError('Park parcel source has no CRS.')
    supplemental=parcel_path.parent/'supplemental_project_parcels.geojson'
    if supplemental.exists():
        extra=gpd.read_file(supplemental).to_crs(parcels.crs)
        existing=set(parcels.Parcel_Num.astype(str).str.strip())
        extra=extra.loc[~extra.Parcel_Num.astype(str).str.strip().isin(existing)]
        if len(extra):
            parcels=gpd.GeoDataFrame(pd.concat([parcels,extra],ignore_index=True),crs=parcels.crs)
    return parcels

def load_selected_parcels(root):
    parcels=load_project_parcels(Path(root)/'Park_Parcels/Park_Parcles.shp')
    ids=parcels.Parcel_Num.astype(str).str.strip()
    missing=set(GOAT_ISLAND_PARCEL_IDS)-set(ids)
    if missing:raise ValueError(f'Missing project parcels: {sorted(missing)}')
    selected=parcels.loc[ids.isin(GOAT_ISLAND_PARCEL_IDS)].copy()
    if selected.Parcel_Num.duplicated().any():raise ValueError('Duplicate selected parcel IDs.')
    selected.geometry=selected.geometry.map(force_2d).make_valid()
    return selected.sort_values('Parcel_Num').reset_index(drop=True)

def dissolve_project_parcels(selected):
    selected=selected.copy().to_crs(26914).sort_values('Parcel_Num')
    selected.geometry=selected.geometry.map(force_2d).make_valid()
    geom=normalize(union_all(selected.geometry))
    if geom.is_empty or not geom.is_valid or geom.geom_type not in ['Polygon','MultiPolygon']:
        raise ValueError('Invalid project polygon union.')
    return gpd.GeoDataFrame({
        'project':['Goat Island Preserve study area'],
        'parcel_count':[len(selected)],
        'parcel_ids':[';'.join(sorted(selected.Parcel_Num.astype(str)))],
        'area_acres':[geom.area/4046.8564224],
        'boundary_source':[BOUNDARY_SOURCE],
        'water_policy':['Full parcel geometry retained, including mapped water/drainage features; trail screening excludes water separately.'],
    },geometry=[geom],crs=26914).to_crs(4326)

def export_project_boundary(root):
    root=Path(root);out=root/'goat_island_outputs'
    selected=load_selected_parcels(root)
    boundary=dissolve_project_parcels(selected)
    boundary.to_file(out/'preserve_boundary.geojson',driver='GeoJSON')
    selected.to_crs(4326).to_file(out/'selected_project_parcels.geojson',driver='GeoJSON')
    metric=boundary.to_crs(26914)
    gpd.GeoDataFrame(geometry=metric.buffer(1609.344),crs=26914).to_crs(4326).to_file(out/'one_mile_study_area.geojson',driver='GeoJSON')
    return boundary
