"""Terrain-informed, continuous 10 m soil-related screening; explicit assumptions.

This is a relative planning index, not a fine-resolution soil survey, flood model,
measured moisture surface, trafficability probability, or field-validated rating.
"""
from pathlib import Path
from datetime import datetime, timezone
import heapq
import hashlib
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize, geometry_mask
from scipy.ndimage import binary_erosion, uniform_filter, distance_transform_edt
from scipy.stats import spearmanr
from shapely import union_all

ACRE = 4046.8564224
NODATA = -9999.
SOIL_FIELDS = ['ksat_um_s_0_10', 'hydric_pct', 'drainage_class', 'clay_pct_0_10',
               'plasticity_index_0_10', 'linear_extensibility_pct_0_30',
               'sand_pct_0_10', 'erodibility_kf_0_30']
DRAINAGE = {'Excessively drained': 0., 'Somewhat excessively drained': .05,
            'Well drained': .10, 'Moderately well drained': .45,
            'Somewhat poorly drained': .65, 'Poorly drained': .85,
            'Very poorly drained': 1.}
SCENARIOS = {
    'baseline': {'wet_ground': .45, 'surface': .35, 'erosion': .20},
    'wetness_emphasis': {'wet_ground': .60, 'surface': .25, 'erosion': .15},
    'surface_emphasis': {'wet_ground': .30, 'surface': .55, 'erosion': .15},
    'erosion_emphasis': {'wet_ground': .30, 'surface': .25, 'erosion': .45},
}
RULES = {
    'core_soil_fields': SOIL_FIELDS,
    'drainage_category_scores': DRAINAGE,
    'low_conductivity': 'clip((1-log10(Ksat_um_s))/2,0,1): Ksat <=0.1 ->1; >=10 ->0; geometric mean at 0–10 cm.',
    'soil_wetness': '0.60*low_conductivity + 0.25*(hydric_pct/100) + 0.15*drainage_category_score.',
    'local_terrain_wetness': '0.60*TWI_scaled + 0.25*low_position + 0.15*depression_storage_proxy.',
    'TWI': 'ln(a/tan(beta)); a=local D8 contributing cells*10 m; beta=slope with 0.5 degree floor; scaled between full valid-DEM-domain 5th/95th percentiles.',
    'low_position': 'clip((1-relative_elevation_m)/3,0,1), using elevation minus a nodata-aware 410 m moving mean. <=-2m ->1; >=+1m ->0.',
    'depression_storage_proxy': 'clip((priority_flood_fill_depth_m-0.05)/0.45,0,1). This is a DEM depression proxy, not water depth.',
    'wet_ground': '0.50*soil_wetness + 0.50*local_terrain_wetness.',
    'clay_plasticity': '0.50*clip((clay_pct-20)/40,0,1) + 0.50*clip((plasticity_index-7)/33,0,1).',
    'surface_deformation': '0.65*clay_plasticity + 0.35*clip((linear_extensibility_pct-3)/9,0,1).',
    'loose_sand': 'clip((sand_pct-70)/20,0,1).',
    'surface': 'maximum(surface_deformation,loose_sand); sand and clay-related limitations are alternatives rather than additional votes.',
    'erosion': 'clip((Kf-0.10)/0.30,0,1) * (0.50*clip(slope_percent/15,0,1) + 0.50*local_flow_convergence).',
    'local_flow_convergence': 'log1p(local contributing area per unit contour width), scaled between full valid-DEM-domain 5th/95th percentiles.',
    'baseline': SCENARIOS['baseline'],
    'weight_scenarios': SCENARIOS,
    'terrain_blend_sensitivity': {'terrain_detail_low': .30, 'terrain_detail_high': .70},
    'display_bands': '0–<1/3, 1/3–<2/3, 2/3–1; equal score intervals only, not calibrated risk or safety thresholds.',
    'missingness': 'All eight core soil fields and terrain must be known. No median filling, no missing-to-low conversion; water/miscellaneous units excluded from land scores.',
    'inputs_not_scored': 'NRCS overall rating and its subrule ratings are comparison references, not additional predictors. FEMA, ML predictions, land-cover classes, pH, organic matter, hydrologic group, bulk density, sparse depth/duration and other retained properties are not assigned extra weights.',
    'status_codes': {'1': 'Scored land', '2': 'Mapped open water', '3': 'Unrated/miscellaneous soil unit',
                     '4': 'Missing core soil properties', '5': 'Missing terrain', '255': 'Outside selected parcels'},
    'interpretation': 'All thresholds and weights above are declared project screening assumptions, not NRCS engineering thresholds or fitted coefficients. No independent accuracy is claimed.',
}
NEIGHBORS = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')


def ramp(values, low, high):
    return np.clip((values-low)/(high-low), 0., 1.)


def scaled(values, mask):
    low, high = np.quantile(values[mask], [.05, .95])
    if high <= low:
        raise ValueError('Terrain index is constant; cannot establish relative scaling.')
    return ramp(values, low, high), [float(low), float(high)]


def priority_flood_d8(dem, valid, resolution):
    """Fill pits; route D8 downhill, using flood parents for level flats.

    The finite DEM boundary is treated as an open outlet. Contributing areas
    therefore describe this local domain, not the full Trinity River catchment.
    """
    height, width = dem.shape
    outlet = valid & ~binary_erosion(valid, structure=np.ones((3,3)), border_value=0)
    visited = ~valid.copy()
    filled = np.full(dem.shape, np.nan, dtype=float)
    parent = np.full(dem.size, -1, dtype=np.int64)
    order = []
    heap = []
    for r, c in zip(*np.where(outlet)):
        idx = r*width+c
        visited[r,c] = True
        filled[r,c] = dem[r,c]
        heapq.heappush(heap, (float(dem[r,c]), int(idx)))
    while heap:
        elevation, idx = heapq.heappop(heap)
        order.append(idx)
        r, c = divmod(idx, width)
        for dr, dc in NEIGHBORS:
            nr, nc = r+dr, c+dc
            if 0 <= nr < height and 0 <= nc < width and not visited[nr,nc]:
                visited[nr,nc] = True
                value = max(float(dem[nr,nc]), elevation)
                filled[nr,nc] = value
                ni = nr*width+nc
                parent[ni] = idx
                heapq.heappush(heap, (value, ni))
    order = np.asarray(order, dtype=np.int64)
    assert len(order) == int(valid.sum())
    rank = np.full(dem.size, -1, dtype=np.int64)
    rank[order] = np.arange(len(order))
    receiver = np.full(dem.shape, -1, dtype=np.int64)
    best = np.zeros(dem.shape, dtype=float)
    indices = np.arange(dem.size).reshape(dem.shape)
    for dr, dc in NEIGHBORS:
        rs=slice(max(0,-dr), min(height,height-dr)); cs=slice(max(0,-dc), min(width,width-dc))
        nr=slice(max(0,dr), min(height,height+dr)); nc=slice(max(0,dc), min(width,width+dc))
        drop=(filled[rs,cs]-filled[nr,nc])/(resolution*np.hypot(dr,dc))
        good=valid[rs,cs]&valid[nr,nc]&(drop>best[rs,cs])&~outlet[rs,cs]
        best[rs,cs][good]=drop[good]
        receiver[rs,cs][good]=indices[nr,nc][good]
    flat = valid & ~outlet & (receiver < 0)
    receiver[flat] = parent.reshape(dem.shape)[flat]
    receivers = receiver.ravel()
    routed = order[receivers[order] >= 0]
    assert (rank[receivers[routed]] < rank[routed]).all(), 'D8 routing cycle or incorrect flat handling.'
    accumulation = np.zeros(dem.size, dtype=float)
    accumulation[order] = 1.
    for idx in order[::-1]:
        destination = receivers[idx]
        if destination >= 0:
            accumulation[destination] += accumulation[idx]
    assert abs(accumulation[outlet.ravel()].sum()-valid.sum()) < 1e-6, 'Contributing-area mass balance failed.'
    return filled, accumulation.reshape(dem.shape), receiver, outlet


def verify_hydrology():
    planar = np.array([[8.,7.,6.,5.,4.],[7.,6.,5.,4.,3.],[6.,5.,4.,3.,2.],[5.,4.,3.,2.,1.],[4.,3.,2.,1.,0.]])
    filled, area, _, _ = priority_flood_d8(planar, np.ones(planar.shape,bool), 10.)
    assert np.array_equal(filled,planar) and area.max()>1
    bowl=np.full((5,5),5.);bowl[1:4,1:4]=1.;bowl[2,2]=0.
    filled, _, _, _=priority_flood_d8(bowl,np.ones(bowl.shape,bool),10.)
    assert filled[2,2]==5. and filled[2,2]-bowl[2,2]==5.
    broken=planar.copy();ok=np.ones(planar.shape,bool);ok[2,2]=False;broken[2,2]=np.nan
    priority_flood_d8(broken,ok,10.)
    assert np.isnan(ramp(np.array([np.nan]),0,1)[0])


def plots(boundary, inside, status, scores, transform, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.colors import ListedColormap
    from matplotlib import colormaps
    from rasterio.transform import array_bounds
    h,w=inside.shape
    west,south,east,north=array_bounds(h,w,transform)
    extent=[west,east,south,north]
    bb=boundary.total_bounds
    def frame(ax):
        boundary.boundary.plot(ax=ax,color='#253746',linewidth=.6,zorder=8)
        ax.set_xlim(bb[0]-100,bb[2]+100);ax.set_ylim(bb[1]-160,bb[3]+110)
        ax.set_aspect('equal');ax.axis('off')
        sx,sy=bb[0]+80,bb[1]-70
        ax.plot([sx,sx+500],[sy,sy],color='#253746',lw=2)
        ax.text(sx+250,sy+25,'500 m',ha='center',fontsize=8)
        ax.annotate('Grid N',xy=(.96,.96),xytext=(.96,.84),xycoords='axes fraction',ha='center',fontsize=8,arrowprops={'arrowstyle':'-|>','color':'#253746'})
    def draw(ax, values):
        shown=np.where(status==1,values,np.nan)
        im=ax.imshow(np.ma.masked_invalid(shown),extent=extent,cmap='YlOrRd',vmin=0,vmax=1,interpolation='nearest')
        ax.imshow(np.ma.masked_where(status!=2,status),extent=extent,cmap=ListedColormap(['#66a8ca']),vmin=0,vmax=255,interpolation='nearest')
        ax.imshow(np.ma.masked_where(~np.isin(status,[3,4,5]),status),extent=extent,cmap=ListedColormap(['#bdbdbd']),vmin=0,vmax=255,interpolation='nearest')
        frame(ax)
        return im
    fig, ax = plt.subplots(figsize=(11, 6.5))
    im = draw(ax, scores['baseline'])
    cb = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=.065, pad=.06, shrink=.62)
    cb.set_ticks([0, .25, .5, .75, 1], labels=['0', '.25', '.50', '.75', '1'])
    cb.set_label('Relative constraint score · higher values indicate more limitations', fontsize=10)
    handles = [Patch(facecolor='#66a8ca', label='Mapped water')]
    if np.isin(status, [3, 4, 5]).any():
        handles.append(Patch(facecolor='#bdbdbd', label='Missing data'))
    ax.legend(handles=handles, loc='lower right', frameon=False)
    fig.suptitle('Goat Island Preserve · Soil constraints', fontsize=18, y=.96)
    fig.text(.5, .89, 'Score weights: 45% wet-ground potential  ·  35% surface limitations  ·  20% erosion potential',
             ha='center', fontsize=10)
    fig.text(.5, .035, '10 m screening grid · USDA SSURGO soils and USGS 3DEP terrain',
             ha='center', fontsize=9)
    fig.subplots_adjust(left=.045, right=.955, top=.85, bottom=.16)
    fig.savefig(out / 'soil_constraints_10m.png', dpi=190, facecolor='white')
    plt.close(fig)


def run(root):
    root = Path(root).resolve()
    data = root / 'goat_island_outputs'
    soils = data / 'soils'
    out = soils / 'archive' / 'terrain_screening_10m'
    out.mkdir(parents=True, exist_ok=True)
    if not (soils / 'soil_constraints.gpkg').exists():raise FileNotFoundError('Run the soil-source section of Notebook 02c first.')
    protected_paths=[data/'ml_land_cover_v2/selection.json',data/'ml_land_cover_v2/land_cover_2022_2m.tif',
                     data/'environmental_constraints/manifest.json',root/'notebooks/trail_corridor_screening.py',
                     root/'notebooks/Final goat island data.ipynb']
    protected={str(p):sha(p) for p in protected_paths if p.exists()}
    boundary_path=data/'preserve_boundary.geojson';soil_path=soils/'soil_constraints.gpkg';terrain_path=data/'terrain/terrain_one_mile_10m.tif'
    contract={'declared_utc':datetime.now(timezone.utc).isoformat(),'rules':RULES,'input_hashes':{str(p):sha(p) for p in [boundary_path,soil_path,terrain_path]},
              'local_flow_domain':'Entire available finite, buffered 10 m DEM. Upstream contributing areas are truncated at the finite DEM edge. No full-river catchment or flood simulation is claimed.'}
    dump(out/'soil_screening_rules_10m.json',contract)
    verify_hydrology()
    with rasterio.open(terrain_path) as src:
        terrain=src.read(masked=True).filled(np.nan).astype(float)
        transform=src.transform;crs=src.crs;profile=src.profile.copy();res=abs(src.transform.a)
    assert res==10. and abs(transform.e)==10. and crs.to_epsg()==26914
    dem,slope_deg=terrain;valid=np.isfinite(dem)&np.isfinite(slope_deg)
    boundary=gpd.read_file(boundary_path).to_crs(crs);assert int(boundary.parcel_count.iloc[0])==8
    roi=union_all(boundary.geometry);inside=geometry_mask([roi.__geo_interface__],out_shape=dem.shape,transform=transform,invert=True)
    soils=gpd.read_file(soil_path,layer='soil_constraints').to_crs(crs)
    soils['drainage_score']=soils.drainage_class.map(DRAINAGE)
    maps={}
    for field in SOIL_FIELDS:
        use='drainage_score' if field=='drainage_class' else field
        maps[field]=rasterize([(g,float(v)) for g,v in zip(soils.geometry,soils[use]) if pd.notna(v)],out_shape=dem.shape,transform=transform,fill=np.nan,dtype='float32')
    soil_ids=rasterize([(g,int(k)) for g,k in zip(soils.geometry,soils.mukey)],out_shape=dem.shape,transform=transform,fill=0,dtype='int32')
    misc=rasterize([(g,1) for g,m in zip(soils.geometry,soils.water_or_misc) if m],out_shape=dem.shape,transform=transform,fill=0,dtype='uint8').astype(bool)
    water=rasterize([(g,1) for g,n in zip(soils.geometry,soils.muname) if n=='Water'],out_shape=dem.shape,transform=transform,fill=0,dtype='uint8').astype(bool)
    water_path=data/'hydrography/mapped_open_water.geojson'
    if water_path.exists():
        hydro=gpd.read_file(water_path).to_crs(crs)
        if len(hydro):water|=rasterize([(g,1) for g in hydro.geometry if g is not None and not g.is_empty],out_shape=dem.shape,transform=transform,fill=0,dtype='uint8').astype(bool)
        contract['input_hashes'][str(water_path)]=sha(water_path)
    dump(out/'soil_screening_rules_10m.json',contract)
    status=np.full(dem.shape,255,dtype='uint8')
    core_known=np.isfinite(np.stack(list(maps.values()))).all(axis=0)
    status[inside]=1;status[inside&~valid]=5;status[inside&valid&~core_known]=4
    status[inside&misc]=3;status[inside&water]=2
    scored=status==1
    assert scored.any() and not (inside&~valid&~water&~misc).any(),'DEM does not cover all assessable parcel land.'
    print('Computing local flow convergence and terrain wetness...',flush=True)
    filled,accumulation,_,outlets=priority_flood_d8(dem,valid,res)
    depression=filled-dem
    smooth=uniform_filter(np.where(valid,dem,0.),size=41,mode='constant',cval=0.)/np.maximum(uniform_filter(valid.astype(float),size=41,mode='constant',cval=0.),1e-12)
    relative=dem-smooth
    tan_beta=np.tan(np.deg2rad(np.maximum(slope_deg,.5)))
    specific_area=accumulation*res
    twi=np.log(np.maximum(specific_area,1e-6)/tan_beta)
    twi_score,twi_bounds=scaled(twi,valid)
    convergence,flow_bounds=scaled(np.log1p(specific_area),valid)
    low_position=ramp(1-relative,0,3)
    storage=ramp(depression,.05,.5)
    topo_wet=.60*twi_score+.25*low_position+.15*storage
    low_k=np.clip((1-np.log10(np.maximum(maps['ksat_um_s_0_10'],1e-6)))/2,0,1)
    soil_wet=.60*low_k+.25*maps['hydric_pct']/100+.15*maps['drainage_class']
    wet=.50*soil_wet+.50*topo_wet
    clay_plastic=.50*ramp(maps['clay_pct_0_10'],20,60)+.50*ramp(maps['plasticity_index_0_10'],7,40)
    deformation=.65*clay_plastic+.35*ramp(maps['linear_extensibility_pct_0_30'],3,12)
    surface=np.maximum(deformation,ramp(maps['sand_pct_0_10'],70,90))
    slope_pct=np.tan(np.deg2rad(slope_deg))*100
    erosion=ramp(maps['erodibility_kf_0_30'],.10,.40)*(.50*ramp(slope_pct,0,15)+.50*convergence)
    components={'wet_ground':wet,'surface':surface,'erosion':erosion}
    scores={name:sum(weights[k]*components[k] for k in weights) for name,weights in SCENARIOS.items()}
    for name,alpha in RULES['terrain_blend_sensitivity'].items():
        altered={**components,'wet_ground':(1-alpha)*soil_wet+alpha*topo_wet}
        scores[name]=sum(weight*altered[k] for k,weight in SCENARIOS['baseline'].items())
    for values in scores.values():assert np.isfinite(values[scored]).all() and ((values[scored]>=0)&(values[scored]<=1)).all()
    def write(path,arrays,names,mask=scored,dtype='float32',nodata=NODATA):
        target={**profile,'count':len(arrays),'dtype':dtype,'nodata':nodata,'compress':'deflate'}
        with rasterio.open(out/path,'w',**target) as dst:
            for i,(array,name) in enumerate(zip(arrays,names),1):
                dst.write(np.where(mask,array,nodata).astype(dtype),i);dst.set_band_description(i,name)
    write('soil_constraint_index_10m.tif',[scores['baseline']],['relative_soil_ground_constraint'])
    write('soil_constraint_components_10m.tif',list(components.values())+[soil_wet,topo_wet],list(components)+['soil_wetness_context','local_terrain_wetness'])
    edge_distance=distance_transform_edt(valid,sampling=res)
    write('soil_terrain_derivatives_10m.tif',[relative,twi,accumulation,depression,slope_pct,edge_distance],
          ['relative_elevation_410m_m','local_topographic_wetness_index','local_D8_contributing_cells','DEM_fill_depth_proxy_m','slope_percent','distance_to_finite_DEM_edge_m'],mask=inside&valid)
    write('soil_constraint_scenarios_10m.tif',list(scores.values()),list(scores))
    write('soil_screening_status_10m.tif',[status],['screening_status'],mask=inside,dtype='uint8',nodata=255)
    display=np.digitize(scores['baseline'],[1/3,2/3])
    summaries=[]
    cell_acres=res*res/ACRE
    labels=['Lower score [0, 1/3)','Middle score [1/3, 2/3)','Higher score [2/3, 1]']
    for i,label in enumerate(labels):
        count=int((scored&(display==i)).sum())
        summaries.append({'category':label,'pixels':count,'raster_acres':count*cell_acres,'percent_scored_land':count/scored.sum()*100})
    for code,label in [(2,'Mapped open water'),(3,'Unrated/miscellaneous soil'),(4,'Missing core soil properties'),(5,'Missing terrain')]:
        count=int((status==code).sum());summaries.append({'category':label,'pixels':count,'raster_acres':count*cell_acres,'percent_scored_land':np.nan})
    summary=pd.DataFrame(summaries);summary.to_csv(out/'soil_constraints_10m_area_summary.csv',index=False)
    base=scores['baseline'][scored];sensitivity=[]
    for name,values in scores.items():
        v=values[scored]
        sensitivity.append({'scenario':name,'mean_score':float(v.mean()),'p90_score':float(np.quantile(v,.9)),
                            'spearman_vs_baseline':float(spearmanr(base,v).statistic),
                            'mean_absolute_score_difference':float(np.abs(v-base).mean()),
                            'band_change_pct':float(100*np.mean(np.digitize(v,[1/3,2/3])!=display[scored]))})
    sensitivity=pd.DataFrame(sensitivity);sensitivity.to_csv(out/'soil_constraints_10m_sensitivity.csv',index=False)
    by_unit=[]
    for row in soils.itertuples():
        chosen=scored&(soil_ids==int(row.mukey));v=scores['baseline'][chosen]
        if not len(v):continue
        by_unit.append({'mukey':row.mukey,'MUSYM':row.MUSYM,'soil_name':row.muname,'nrcs_class':row.soil_paths_trails_class,
                        'nrcs_rating':row.soil_paths_trails_score,'scored_pixels':len(v),'scored_raster_acres':len(v)*cell_acres,
                        'score_p05':float(np.quantile(v,.05)),'score_median':float(np.median(v)),'score_p95':float(np.quantile(v,.95)),
                        'within_unit_score_sd':float(v.std()),'meaning':'Modeled within-unit terrain variation; comparison with NRCS is not independent validation.'})
    pd.DataFrame(by_unit).to_csv(out/'soil_constraints_10m_map_unit_summary.csv',index=False)
    stats={'scored_pixels':int(scored.sum()),'scored_raster_acres':float(scored.sum()*cell_acres),
           'parcel_grid_acres':float(inside.sum()*cell_acres),'vector_parcel_acres':float(roi.area/ACRE),
           'score_min':float(base.min()),'score_p05':float(np.quantile(base,.05)),'score_median':float(np.median(base)),
           'score_p95':float(np.quantile(base,.95)),'score_max':float(base.max()),
           'minimum_parcel_distance_to_finite_DEM_edge_m':float(edge_distance[inside&valid].min()),
           'unrated_raster_cells':int(np.isin(status,[3,4,5]).sum())}
    assert abs(stats['parcel_grid_acres']-stats['vector_parcel_acres'])/stats['vector_parcel_acres']<.01
    assert summary.pixels.sum()==inside.sum()
    assert pd.DataFrame(by_unit).loc[lambda d:d.MUSYM.astype(str).eq('73'),'within_unit_score_sd'].iloc[0]>.001
    plots(boundary,inside,status,scores,transform,out)
    for p,h in protected.items():assert sha(p)==h,f'Protected file changed: {p}'
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'title':'Continuous 10 m soil-related ground-constraint screening',
              'grid_crs':str(crs),'grid_transform':list(transform)[:6],'resolution_m':res,'boundary_hash':hashlib.sha256(gpd.read_file(boundary_path).geometry.iloc[0].wkb).hexdigest(),
              'rules_file':'soil_screening_rules_10m.json','sources':contract['input_hashes'],
              'original_terrain_metadata':json.loads((data/'terrain/manifest.json').read_text()),
              'terrain_coverage':'The cached buffered raster is independently checked against the current eight-parcel mask; its historical parcel-summary metadata is not relabeled as refreshed.',
              'normalization_bounds':{'TWI_5_95':twi_bounds,'log_specific_contributing_area_5_95':flow_bounds},'stats':stats,
              'validity':'Exploratory relative index; no fitted labels or independent field accuracy. Fine-scale variation is terrain-derived, not measured soil variation.',
              'local_flow_limit':'Upstream contributing area is truncated at finite buffered DEM edges. Results describe local relative wetness/convergence, not full-catchment hydrology or flood depth.',
              'integration':'Separate screening product. Avoid adding its terrain/wetness terms again at full weight in the corridor model. Existing trail-corridor costs are unchanged.',
              'uncertainty':'All core soil inputs required; missing values are not imputed or assigned low scores. DEM artifacts, conditioning, soil aggregation and chosen scales/weights affect results.',
              'raster_area_accounting':'Cell-center parcel membership; raster acres count full 100 m2 cells and differ slightly from the vector parcel area. Features smaller than a grid cell may not be represented.',
              'reference':'Published NRCS rating retained for descriptive comparison only; not added to the property-based score and not treated as independent ground truth.',
              'method_source':'https://data.usgs.gov/datacatalog/data/USGS%3A56f97be4e4b0a6037df06b70',
              'scenarios':list(scores),'status_codes':RULES['status_codes']}
    dump(out/'soil_screening_manifest_10m.json',manifest)
    dump(out/'soil_screening_verification_10m.json',{'priority_flood_and_D8_synthetic_checks_passed':True,'D8_mass_balance_and_acyclic_routing_verified':True,
         'all_scores_finite_and_within_0_1':True,'area_totals_match_raster_parcel_mask':True,'raster_vs_vector_area_difference_under_1pct':True,
         'within_Trinity_map_unit_variation_verified':True,'unknown_inputs_not_scored':True,'core_soil_predictors':len(SOIL_FIELDS),'scenario_count':len(scores),
         'protected_artifacts_unchanged':True,'protected_hashes':protected})
    print(json.dumps(stats,indent=2),flush=True)
    print(sensitivity.to_string(index=False),flush=True)
    return out


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    run(parser.parse_args().root)
