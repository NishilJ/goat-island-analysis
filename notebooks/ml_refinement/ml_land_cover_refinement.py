"""Reproducible, isolated second land-cover experiment for Goat Island.

Existing model and constraints are read-only. All new products live in ml_land_cover_v2.
"""
from pathlib import Path
from datetime import datetime, timezone
import concurrent.futures
import csv
import io
import json
import hashlib
import math
import time
import zipfile

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.features import rasterize,geometry_mask
from rasterio.warp import transform_bounds
from shapely import union_all
from shapely.geometry import box

SEED = 6379
EE_PROJECT = 'stalwart-glider-279103'
BASE = ['red','green','blue','nir','N_contrast','N_ent','N_idm','naip_ndvi',
        'winter_evi','winter_ndmi','winter_swir1','winter_swir2',
        'summer_evi','summer_ndmi','summer_swir1','summer_swir2','relative_elevation','slope']
SOIL_NUMERIC = ['hydric_pct','ponding_pct']
SOIL_CATEGORICAL = ['drainage_class','soil_flood_frequency']
WATER = 'distance_persistent_water_m'
EMBEDDINGS = [f'A{i:02d}' for i in range(64)]
CLASSES = {11:'Open Water',21:'Developed',31:'Barren Land (Rock/Sand/Clay)',41:'Non-wetland forest',
           52:'Low vegetation',81:'Agriculture',90:'Woody Wetlands',95:'Emergent Herbaceous Wetlands'}
COLORS = {11:'#3269b5',21:'#db574d',31:'#b6a78b',41:'#3d803d',52:'#b8cf67',81:'#e6bb45',90:'#087b77',95:'#72c3cf'}
CLASS_MAP = {11:11,21:21,22:21,23:21,24:21,31:31,41:41,42:41,43:41,52:52,71:52,81:81,82:81,90:90,95:95}
# These rectangles are declared before any model prediction on their samples.
FRESH_SITES = [
    ('pg_central_fresh','prince_georges',[-76.77,38.81,-76.71,38.87]),
    ('dorchester_east_fresh','dorchester',[-76.05,38.38,-75.99,38.44]),
]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2,default=str),encoding='utf-8')

def setup(root):
    root=Path(root).resolve()
    out=root/'goat_island_outputs/ml_land_cover_v2'
    out.mkdir(parents=True,exist_ok=True)
    for name in ['cache','soils','fresh_reference','figures','models','local_reference_review']:
        (out/name).mkdir(exist_ok=True)
    return root,out

def original_module(root):
    import importlib.util
    p=root/'notebooks/chesapeake_test.py'
    spec=importlib.util.spec_from_file_location('goat_chesapeake_reference',p)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def prepare(root, soil_zip=None):
    root,out=setup(root)
    old=root/'goat_island_outputs/ml_land_cover'
    ch=old/'chesapeake_test'
    contract={
        'original_model_sha256':sha(old/'selected_model.joblib'),
        'original_samples_sha256':sha(old/'training_and_holdout_samples.csv'),
        'old_fine_samples_sha256':sha(ch/'samples_with_predictors.csv'),
        'constraints_manifest_sha256':sha(root/'goat_island_outputs/environmental_constraints/manifest.json'),
        'fresh_sites':FRESH_SITES,'seed':SEED,
        'selection_rule':'Maximize macro F1 on pg_north development samples; ties within 0.001 prefer fewer raw predictors. Fresh-test predictions are evaluated only after selection is frozen.',
        'training':'Original NLCD train split (source weight 0.5) plus fine-reference pg_south and blackwater samples (weight 1).',
        'development':'Previously examined pg_north fine-reference samples; not an untouched test.',
        'test':'New spatial windows outside all old Chesapeake windows and all original NLCD regions; same counties, not a new-state generalization test.',
        'model_parameters':{'n_estimators':300,'min_samples_leaf':3,'max_features':'sqrt','class_weight':'balanced_subsample','random_state':SEED},
        'candidates':['reference_augmented_18','soils_water_23','soils_water_embeddings_87'],
        'water_feature':'Distance to JRC GSW 1.4 occurrence >=75%, on a fixed 30 m EPSG:5070 grid, capped at 3000 m. Proximity proxy, not connected-drainage HAND or flood depth.',
        'embeddings':'GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL, matching year, all 64 axes. Evaluated on a fixed 10 m EPSG:5070 grid; native information remains 10 m. Pretraining includes NLCD targets.',
        'source_policy':'No NWI, FEMA, coordinates, map-unit IDs or source IDs enter features. NWI is not assumed to be independent wetland truth.',
    }
    contract['signature']=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
    path=out/'experiment_contract.json'
    if path.exists():
        previous=json.loads(path.read_text())
        if previous['signature']!=contract['signature']:
            raise ValueError('Experiment contract changed; preserve the existing experiment before starting another.')
    else:dump(path,{**contract,'declared_utc':datetime.now(timezone.utc).isoformat()})
    module=original_module(root)
    meta=json.loads((ch/'test_manifest.json').read_text())
    prior=json.loads((old/'run_manifest.json').read_text())
    frames=[]
    for site,county,bounds in FRESH_SITES:
        for name,info in meta['sites'].items():
            if box(*bounds).distance(box(*info['bounds_wgs84']))<.009:
                raise ValueError(f'Insufficient geographic separation from {name}')
        for name,split,bb in prior['training_regions']:
            if box(*bounds).intersects(box(*bb)):raise ValueError(f'Overlap with {name}')
        path=ch/'reference'/meta['reference_sources'][county]['file']
        reference,transform,crs,audit,raw,raw_four=module.site_reference(path,bounds)
        points,population=module.sample_reference(reference,transform,crs,site,raw_four)
        points['year']=2021
        points['source']='chesapeake_fine'
        points['split']='fresh_test'
        frames.append(points)
        with rasterio.open(out/'fresh_reference'/f'{site}_reference_2m.tif','w',driver='GTiff',
                height=reference.shape[0],width=reference.shape[1],count=1,dtype='uint8',
                crs=crs,transform=transform,nodata=255,compress='deflate') as dst:dst.write(reference,1)
        dump(out/'fresh_reference'/f'{site}_metadata.json',{'bounds':bounds,'crs':crs.to_string(),
            'transform':list(transform)[:6],'coverage':audit,'population':population,'raw_areas':raw})
    fresh=pd.concat(frames,ignore_index=True)
    if set(fresh.label)!=set(CLASSES):raise ValueError('Fresh reference does not support all eight categories.')
    fresh.to_csv(out/'fresh_reference/reference_samples.csv',index=False)
    old_samples=pd.read_csv(old/'training_and_holdout_samples.csv')
    old_samples['sample_id']=['nlcd_'+str(i) for i in range(len(old_samples))]
    old_samples['source']='nlcd_weak'
    old_samples['year']=2022
    old_samples['site']=old_samples.region
    old_samples['split']=old_samples['split'].replace({'test':'historical_nlcd_diagnostic'})
    fine=pd.read_csv(ch/'samples_with_predictors.csv')
    fine['source']='chesapeake_fine'
    fine['year']=2021
    fine['split']=np.where(fine.site.eq('pg_north'),'development','train')
    combined=pd.concat([old_samples,fine],ignore_index=True)
    if not np.isfinite(combined[BASE].to_numpy(float)).all():raise ValueError('Invalid original predictors')
    combined.to_csv(out/'existing_samples.csv',index=False)
    print('Prepared reference design:',fresh.groupby(['site','label']).size().unstack(fill_value=0).to_string(),flush=True)
    print('Existing sample splits:',combined.groupby(['source','split']).size().to_dict(),flush=True)
    if soil_zip is None:
        soil_zip=Path.home()/'Downloads/soils data.zip'
        if not soil_zip.exists():soil_zip=out/'soils/source_ssurgo.zip'
    prepare_local_soils(root,out,Path(soil_zip))
    return out

def soil_rows(z,name):
    path=next(n for n in z.namelist() if n.endswith('/'+name))
    return [r for r in csv.reader(io.StringIO(z.read(path).decode('utf-8',errors='replace')),delimiter='|') if r]

def prepare_local_soils(root,out,soil_zip):
    z=zipfile.ZipFile(soil_zip)
    metadata=soil_rows(z,'mstabcol.txt')
    columns=sorted([r for r in metadata if r[0]=='muaggatt'],key=lambda r:int(r[1]))
    values=soil_rows(z,'muaggatt.txt')
    if len(columns)!=len(values[0]):raise ValueError('SSURGO table schema mismatch')
    mu=pd.DataFrame(values,columns=[r[2] for r in columns])
    shp=next(n for n in z.namelist() if n.endswith('/soilmu_a_aoi.shp'))
    soil=gpd.read_file('/vsizip/'+str(soil_zip).replace('\\','/')+'/'+shp).to_crs(26914)
    soil=soil.merge(mu[['mukey','muname','hydclprs','drclassdcd','flodfreqdcd','pondfreqprs']],left_on='MUKEY',right_on='mukey',validate='many_to_one')
    soil=soil.drop(columns='MUKEY')  # GeoPackage field names are case-insensitive.
    soil=soil.rename(columns={'hydclprs':'hydric_pct','drclassdcd':'drainage_class','flodfreqdcd':'soil_flood_frequency','pondfreqprs':'ponding_pct'})
    for col in SOIL_NUMERIC:soil[col]=pd.to_numeric(soil[col],errors='coerce')
    roi=union_all(gpd.read_file(root/'goat_island_outputs/preserve_boundary.geojson').to_crs(26914).geometry)
    soil['parcel_acres']=soil.geometry.intersection(roi).area/4046.8564224
    soil.to_file(out/'soils/goat_soils.gpkg',layer='soil_units',driver='GPKG')
    soil.drop(columns='geometry').to_csv(out/'soils/local_soil_attributes.csv',index=False)
    units=soil.groupby(['mukey','muname','hydric_pct','drainage_class','soil_flood_frequency'],dropna=False).parcel_acres.sum().reset_index()
    units.loc[units.parcel_acres>0].to_csv(out/'soils/parcel_soil_summary.csv',index=False)
    coverage=union_all(soil.geometry)
    dump(out/'soils/local_soil_provenance.json',{'zip':str(soil_zip),'zip_sha256':sha(soil_zip),
        'preserve_coverage_pct':100*coverage.intersection(roi).area/roi.area,
        'buffer_coverage_pct':100*coverage.intersection(roi.buffer(1609.344)).area/roi.buffer(1609.344).area,
        'interpretation':'Hydric percentage describes map-unit components; components are not located at precise subpixel positions. Unknown ratings remain missing.'})

def sda(query):
    url='https://sdmdataaccess.sc.egov.usda.gov/Tabular/post.rest'
    for attempt in range(3):
        try:
            r=requests.post(url,json={'query':query,'format':'JSON+COLUMNNAME'},timeout=180)
            r.raise_for_status()
            value=r.json()
            if 'Table' not in value:raise RuntimeError(str(value)[:500])
            table=value['Table']
            return pd.DataFrame(table[1:],columns=table[0])
        except Exception:
            if attempt==2:raise
            time.sleep(3)

def soil_points(frame,out):
    cache=out/'cache/soil_points'
    cache.mkdir(exist_ok=True)
    def batch(start):
        part=frame.iloc[start:start+100]
        values=','.join(f"('{r.sample_id}','POINT({r.longitude:.9f} {r.latitude:.9f})')" for r in part.itertuples())
        query=f"""SELECT p.id, s.mukey, m.hydclprs, m.drclassdcd, m.flodfreqdcd, m.pondfreqprs
        FROM (VALUES {values}) AS p(id,wkt)
        OUTER APPLY SDA_Get_Mukey_from_intersection_with_WktWgs84(p.wkt) AS s
        LEFT JOIN muaggatt m ON m.mukey=s.mukey"""
        signature=hashlib.sha256(query.encode()).hexdigest()
        path=cache/f'{signature}.json'
        if path.exists():
            record=json.loads(path.read_text())
            result=pd.DataFrame(record['rows'])
        else:
            result=sda(query)
            dump(path,{'query':query,'retrieved_utc':datetime.now(timezone.utc).isoformat(),'rows':result.to_dict('records')})
        rows=[]
        for sample_id,group in result.groupby('id',dropna=False):
            # A point on multiple map-unit boundaries is explicitly ambiguous.
            valid=group.mukey.dropna().unique()
            if len(valid)>1:
                rows.append({'sample_id':sample_id,'soil_ambiguous':True})
            else:
                r=group.iloc[0]
                rows.append({'sample_id':sample_id,'soil_mukey':r.mukey,'hydric_pct':r.hydclprs,
                    'drainage_class':r.drclassdcd,'soil_flood_frequency':r.flodfreqdcd,
                    'ponding_pct':r.pondfreqprs,'soil_ambiguous':False})
        return pd.DataFrame(rows)
    parts=[]
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        tasks={pool.submit(batch,i):i for i in range(0,len(frame),100)}
        for number,future in enumerate(concurrent.futures.as_completed(tasks),1):
            parts.append(future.result())
            if number%10==0 or number==len(tasks):print(f'Soil batches {number}/{len(tasks)}',flush=True)
    result=pd.concat(parts,ignore_index=True)
    if result.sample_id.duplicated().any() or set(result.sample_id)!=set(frame.sample_id):raise ValueError('Soil lookup IDs differ')
    for col in SOIL_NUMERIC:
        result[col]=pd.to_numeric(result[col],errors='coerce')
        if result[col].dropna().lt(0).any() or result[col].dropna().gt(100).any():raise ValueError(f'Invalid soil percentage {col}')
    for col in SOIL_CATEGORICAL:result[col]=result[col].replace('',np.nan)
    return result

def auxiliary_image(year,region=None):
    import ee
    projection=ee.Projection('EPSG:5070').atScale(30)
    persistent=ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence').unmask(0).gte(75).reproject(projection)
    distance=persistent.distance(ee.Kernel.euclidean(3000,'meters'),skipMasked=False).reproject(projection).unmask(3000).min(3000).rename(WATER)
    # The full collection mosaic is evaluated lazily only at requested locations.
    collection=ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL').filterDate(f'{year}-01-01',f'{year+1}-01-01')
    if region is not None:collection=collection.filterBounds(region)
    embedding=collection.mosaic().select(EMBEDDINGS)
    return distance.addBands(embedding).toFloat()

def auxiliary_points(frame,out):
    import ee
    cache=out/'cache/auxiliary_points'
    cache.mkdir(exist_ok=True)
    rows=[]
    projection=ee.Projection('EPSG:5070').atScale(10)
    for year,group in frame.groupby('year'):
        for start in range(0,len(group),200):
            part=group.iloc[start:start+200]
            coordinates=[(r.sample_id,float(r.longitude),float(r.latitude)) for r in part.itertuples()]
            signature=hashlib.sha256(json.dumps({'year':int(year),'coordinates':coordinates,'method':'JRC75_distance3000_epsg5070_30m_embeddings_v1_aux10m'}).encode()).hexdigest()
            path=cache/f'{signature}.json'
            if path.exists():record=json.loads(path.read_text())
            else:
                region=ee.Geometry.MultiPoint([[x,y] for _,x,y in coordinates]).bounds(100).buffer(100)
                image=auxiliary_image(int(year),region)
                fc=ee.FeatureCollection([ee.Feature(ee.Geometry.Point([x,y]),{'sample_id':name}) for name,x,y in coordinates])
                response=image.sampleRegions(collection=fc,properties=['sample_id'],projection=projection,geometries=False,tileScale=4).getInfo()
                record={'rows':[f['properties'] for f in response['features']],'year':int(year),'signature':signature}
                dump(path,record)
            rows.extend(record['rows'])
            print(f'Auxiliary {year}: {min(start+200,len(group))}/{len(group)}',flush=True)
    result=pd.DataFrame(rows)
    if result.sample_id.duplicated().any():raise ValueError('Duplicate auxiliary IDs')
    # Missing embeddings are retained as missing; candidate C will require complete coverage.
    return result

def extract(root):
    import ee
    root,out=setup(root)
    ee.Initialize(project=EE_PROJECT)
    module=original_module(root)
    frames=[]
    fresh=pd.read_csv(out/'fresh_reference/reference_samples.csv')
    for site,county,bounds in FRESH_SITES:
        namespace,source_hash=module.predictor_functions(root)
        namespace['METRIC_CRS']='EPSG:5070'
        image,provenance=namespace['predictors'](ee.Geometry.Rectangle(bounds,geodesic=False))
        if image.bandNames().getInfo()!=BASE:raise ValueError('Base predictor schema changed')
        metadata=json.loads((out/'fresh_reference'/f'{site}_metadata.json').read_text())
        projection=ee.Projection('EPSG:5070',metadata['transform'])
        subset=fresh.loc[fresh.site==site]
        rows=[]
        for start in range(0,len(subset),150):
            part=subset.iloc[start:start+150]
            path=out/'cache'/f'{site}_base_{start:04d}.json'
            signature=hashlib.sha256(json.dumps({'source':source_hash,'ids':provenance,'samples':part.sample_id.tolist()}).encode()).hexdigest()
            record=json.loads(path.read_text()) if path.exists() else {}
            if record.get('signature')!=signature:
                fc=ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.longitude,r.latitude]),{'sample_id':r.sample_id}) for r in part.itertuples()])
                response=image.sampleRegions(collection=fc,properties=['sample_id'],projection=projection,tileScale=4).getInfo()
                record={'signature':signature,'rows':[f['properties'] for f in response['features']]}
                dump(path,record)
            rows.extend(record['rows'])
            print(f'Fresh base {site}: {min(start+150,len(subset))}/{len(subset)}',flush=True)
        frame=subset.merge(pd.DataFrame(rows),on='sample_id',how='left',validate='one_to_one')
        frames.append(frame)
        dump(out/'fresh_reference'/f'{site}_imagery_provenance.json',provenance)
    all_data=pd.concat([pd.read_csv(out/'existing_samples.csv'),*frames],ignore_index=True)
    if all_data.sample_id.duplicated().any():raise ValueError('Repeated sample IDs')
    all_data.to_csv(out/'samples_base.csv',index=False)
    # Independent data services may run concurrently; every future is awaited.
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        soil_future=pool.submit(soil_points,all_data,out)
        aux_future=pool.submit(auxiliary_points,all_data,out)
        soil=soil_future.result()
        aux=aux_future.result()
    data=all_data.merge(soil,on='sample_id',how='left',validate='one_to_one').merge(aux,on='sample_id',how='left',validate='one_to_one')
    data['base_valid']=np.isfinite(data[BASE].to_numpy(float)).all(axis=1)
    data['aux_valid']=np.isfinite(data[[WATER]+EMBEDDINGS].to_numpy(float)).all(axis=1)
    data.to_csv(out/'samples_with_predictors.csv',index=False)
    coverage=data.groupby(['source','site','split']).agg(samples=('sample_id','size'),base_valid=('base_valid','sum'),aux_valid=('aux_valid','sum'),hydric_known=('hydric_pct','count'))
    coverage.to_csv(out/'sample_coverage.csv')
    dump(out/'extraction_manifest.json',{'completed_utc':datetime.now(timezone.utc).isoformat(),
        'sample_sha256':sha(out/'samples_with_predictors.csv'),'soil_service':'https://sdmdataaccess.sc.egov.usda.gov/Tabular/post.rest',
        'base_feature_source':'Original notebook predictor functions, no training cells executed.',
        'auxiliary_projection':'EPSG:5070, 10 m output; source water grid 30 m and embedding grid 10 m.',
        'fine_labels':'Same declared conservative Chesapeake crosswalk; four native 1 m labels must map to one class.'})
    return data

def model_features(name):
    extra=SOIL_NUMERIC+SOIL_CATEGORICAL+[WATER]
    return BASE if name=='reference_augmented_18' else BASE+extra if name=='soils_water_23' else BASE+extra+EMBEDDINGS

def read_samples(path):
    # SSURGO's literal "None" is a valid no-flooding category, not a missing cell.
    return pd.read_csv(path,keep_default_na=False,na_values=[''],low_memory=False)

def fit(root):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import f1_score,accuracy_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    root,out=setup(root)
    contract=json.loads((out/'experiment_contract.json').read_text())
    data_path=out/'samples_with_predictors.csv'
    data_sha=sha(data_path)
    chosen=out/'selection.json'
    if chosen.exists():
        record=json.loads(chosen.read_text())
        if record.get('soil_category_parsing_revision')!=2:
            raise ValueError('An earlier CSV-category implementation is archived; apply the documented category correction before refitting.')
        if record['sample_sha256']!=data_sha or record['contract_signature']!=contract['signature']:
            raise ValueError('Selected model is frozen for different data. Do not retune against the fresh test.')
        if sha(out/record['model_file'])!=record['model_sha256']:raise ValueError('Selected model changed')
        return record
    data=read_samples(data_path)
    # Equal comparison populations across all three candidates.
    common=data.base_valid & data.aux_valid
    data.assign(common_valid=common).groupby(['split','source']).agg(requested=('sample_id','size'),common_valid=('common_valid','sum')).to_csv(out/'model_population.csv')
    train=data.loc[common & data.split.eq('train')].copy()
    dev=data.loc[common & data.split.eq('development')].copy()
    for frame in [train,dev]:
        if set(frame.label)!=set(CLASSES):raise ValueError('Training/development class support incomplete')
    weights=np.where(train.source.eq('nlcd_weak'),.5,1.)
    summary=[]
    for name in contract['candidates']:
        features=model_features(name)
        categorical=[f for f in features if f in SOIL_CATEGORICAL]
        numeric=[f for f in features if f not in categorical]
        transforms=[('numeric',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),numeric)]
        if categorical:
            transforms.append(('categorical',Pipeline([
                ('missing',SimpleImputer(strategy='constant',fill_value='Unknown',keep_empty_features=True)),
                ('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),categorical))
        model=Pipeline([('prepare',ColumnTransformer(transforms,remainder='drop')),
                        ('forest',RandomForestClassifier(**contract['model_parameters'],n_jobs=-1))])
        model.fit(train[features],train.label.astype(int),forest__sample_weight=weights)
        predicted=model.predict(dev[features])
        f1=f1_score(dev.label,predicted,labels=list(CLASSES),average='macro',zero_division=0)
        summary.append({'candidate':name,'raw_predictors':len(features),'train_samples':len(train),
            'development_samples':len(dev),'development_macro_f1':f1,'development_agreement':accuracy_score(dev.label,predicted)})
        bundle={'model':model,'features':features,'classes':CLASSES,'training_sources':contract['training'],
            'sample_sha256':data_sha,'contract_signature':contract['signature'],'candidate':name,'soil_category_parsing_revision':2,
            'limitations':['External mapped labels; not field truth.','Local independent reference review pending.']}
        joblib.dump(bundle,out/'models'/f'{name}.joblib')
        report(root,dev,predicted,f'development_{name}')
        importance=pd.Series(model.named_steps['forest'].feature_importances_,index=model.named_steps['prepare'].get_feature_names_out()).sort_values(ascending=False)
        importance.to_csv(out/'models'/f'{name}_training_importance.csv',header=['importance'])
        print(f'{name}: development F1 {f1:.3f}',flush=True)
    scores=pd.DataFrame(summary)
    scores.to_csv(out/'development_model_comparison.csv',index=False)
    maximum=scores.development_macro_f1.max()
    best=scores.loc[scores.development_macro_f1>=maximum-.001].sort_values('raw_predictors').iloc[0]
    model_file=Path('models')/f'{best.candidate}.joblib'
    record={'candidate':best.candidate,'development_macro_f1':float(best.development_macro_f1),
            'model_file':str(model_file),'model_sha256':sha(out/model_file),'sample_sha256':data_sha,
            'contract_signature':contract['signature'],'selected_utc':datetime.now(timezone.utc).isoformat(),
            'fresh_test_used_for_selection':False,'soil_category_parsing_revision':2}
    dump(chosen,record)
    print('Selection frozen:',record['candidate'],flush=True)
    return record

def report(root,frame,predicted,name):
    from sklearn.metrics import classification_report,confusion_matrix
    _,out=setup(root)
    labels=list(CLASSES)
    result=classification_report(frame.label,predicted,labels=labels,target_names=list(CLASSES.values()),output_dict=True,zero_division=0)
    report_dir = out / 'evaluation_reports'
    report_dir.mkdir(exist_ok=True)
    pd.DataFrame(result).T.to_csv(report_dir/f'{name}_class_report.csv')
    matrix=confusion_matrix(frame.label,predicted,labels=labels)
    pd.DataFrame(matrix,index=pd.Index(labels,name='reference'),columns=labels).to_csv(report_dir/f'{name}_confusion_matrix.csv')

def native_nlcd_predictions(frame,out):
    rows=[]
    cache=out/'cache/native_nlcd'
    cache.mkdir(exist_ok=True)
    for site,group in frame.groupby('site'):
        bounds=next(bounds for name,county,bounds in FRESH_SITES if name==site)
        b=transform_bounds(4326,5070,*bounds)
        left=math.floor((b[0]+2415585)/30)*30-2415585
        bottom=math.floor((b[1]-164805)/30)*30+164805
        width,height=math.ceil((b[2]-left)/30),math.ceil((b[3]-bottom)/30)
        layer='Land-Cover-Native_conus_year_data'
        workspace='mrlc_'+layer
        url=f'https://dmsdata.cr.usgs.gov/geoserver/{workspace}/wcs'
        params={'service':'WCS','request':'GetCoverage','version':'1.0.0','coverage':f'{workspace}:{layer}',
            'crs':'EPSG:5070','response_crs':'EPSG:5070','bbox':f'{left},{bottom},{left+width*30},{bottom+height*30}',
            'width':width,'height':height,'format':'GeoTIFF','time':'2021-01-01T00:00:00.000Z','interpolation':'nearest neighbor'}
        path=cache/f'{site}_2021.tif'
        if not path.exists():
            response=requests.get(url,params=params,timeout=180)
            response.raise_for_status()
            if 'tiff' not in response.headers.get('Content-Type','').lower():raise RuntimeError(response.text[:300])
            partial=path.with_suffix('.partial')
            partial.write_bytes(response.content)
            with rasterio.open(partial) as src:
                if src.count!=1 or src.shape!=(height,width) or not np.allclose(src.res,(30,30)):raise ValueError('Unexpected NLCD grid')
            partial.replace(path)
            dump(path.with_suffix('.json'),{'url':response.url,'params':params,'sha256':sha(path),'retrieved_utc':datetime.now(timezone.utc).isoformat()})
        with rasterio.open(path) as src:
            raw=[int(v[0]) for v in src.sample(zip(group.x,group.y))]
        rows.extend({'sample_id':sample_id,'native_nlcd':CLASS_MAP.get(value),'native_nlcd_raw':value} for sample_id,value in zip(group.sample_id,raw))
    return pd.DataFrame(rows)

def evaluate(root):
    from sklearn.metrics import f1_score,accuracy_score
    root,out=setup(root)
    selected=json.loads((out/'selection.json').read_text())
    if sha(out/selected['model_file'])!=selected['model_sha256']:raise ValueError('Frozen selection changed')
    if sha(out/'samples_with_predictors.csv')!=selected['sample_sha256']:raise ValueError('Input table changed')
    data=read_samples(out/'samples_with_predictors.csv')
    fresh=data.loc[data.split.eq('fresh_test') & data.base_valid & data.aux_valid].copy()
    new=joblib.load(out/selected['model_file'])
    old=joblib.load(root/'goat_island_outputs/ml_land_cover/selected_model.joblib')
    fresh['selected_prediction']=new['model'].predict(fresh[new['features']])
    fresh['original_prediction']=old['model'].predict(fresh[BASE])
    fresh=fresh.merge(native_nlcd_predictions(fresh,out),on='sample_id',how='left',validate='one_to_one')
    if fresh.native_nlcd.isna().any():raise ValueError('Native NLCD missing at test points; review common comparison coverage')
    fresh.to_csv(out/'fresh_test_predictions.csv',index=False)
    results=[]
    scopes=[('all_fresh',fresh)]+[(site,fresh.loc[fresh.site==site]) for site,_,_ in FRESH_SITES]
    for scope,frame in scopes:
        for name,column in [('selected_v2','selected_prediction'),('original_rf','original_prediction'),('native_nlcd','native_nlcd')]:
            y=frame[column].astype(int)
            results.append({'scope':scope,'method':name,'samples':len(frame),'reference_classes':frame.label.nunique(),
                'macro_f1_all_8':f1_score(frame.label,y,labels=list(CLASSES),average='macro',zero_division=0),
                'macro_f1_supported':f1_score(frame.label,y,labels=sorted(frame.label.unique()),average='macro',zero_division=0),
                'sample_agreement':accuracy_score(frame.label,y)})
            report(root,frame,y,f'{scope}_{name}')
    metrics=pd.DataFrame(results)
    metrics.to_csv(out/'fresh_test_metrics.csv',index=False)
    historical=data.loc[data.split.eq('historical_nlcd_diagnostic') & data.base_valid & data.aux_valid].copy()
    y=new['model'].predict(historical[new['features']])
    report(root,historical,y,'historical_nlcd_selected_v2')
    dump(out/'historical_nlcd_diagnostic.json',{'samples':len(historical),'macro_f1':f1_score(historical.label,y,labels=list(CLASSES),average='macro',zero_division=0),
        'note':'Previously examined NLCD-labelled samples, diagnostic only; not used for final selection.'})
    make_figures(root)
    print(metrics.to_string(index=False),flush=True)
    return metrics

def make_figures(root):
    import matplotlib.pyplot as plt
    root,out=setup(root)
    scores=pd.read_csv(out/'development_model_comparison.csv')
    fig,ax=plt.subplots(figsize=(9,5))
    names={'reference_augmented_18':'Improved references\n18 predictors','soils_water_23':'+ soils and water\n23 predictors','soils_water_embeddings_87':'+ embeddings\n87 predictors'}
    ax.bar([names[n] for n in scores.candidate],scores.development_macro_f1,color=['#777777','#1b9e77','#377eb8'])
    ax.set(ylim=(0,1),ylabel='Development macro F1',title='Candidate comparison on the predeclared development site')
    for i,v in enumerate(scores.development_macro_f1):ax.text(i,v+.02,f'{v:.3f}',ha='center')
    fig.tight_layout()
    fig.savefig(out/'figures/development_model_comparison.png',dpi=180)
    plt.close(fig)
    test_figures(root)

def download_local_auxiliary(root,out,bands):
    import ee
    root,out=setup(root)
    base=root/'goat_island_outputs/ml_land_cover/goat_predictors_2022_2m.tif'
    with rasterio.open(base) as src:
        b=transform_bounds(src.crs,'EPSG:5070',*src.bounds,densify_pts=21)
    left,bottom=math.floor(b[0]/10)*10,math.floor(b[1]/10)*10
    right,top=math.ceil(b[2]/10)*10,math.ceil(b[3]/10)*10
    width,height=round((right-left)/10),round((top-bottom)/10)
    transform=[10,0,left,0,-10,top]
    preserve=gpd.read_file(root/'goat_island_outputs/preserve_boundary.geojson').to_crs(4326)
    roi=ee.Geometry(json.loads(json.dumps(union_all(preserve.geometry).__geo_interface__)))
    image=auxiliary_image(2022,roi.buffer(100)).reproject(ee.Projection('EPSG:5070').atScale(10)).clip(roi.buffer(40)).unmask(-9999)
    paths=[]
    for start in range(0,len(bands),16):
        group=bands[start:start+16]
        signature=hashlib.sha256(json.dumps({'image':image.select(group).serialize(),'grid':transform,'shape':[width,height],'bands':group}).encode()).hexdigest()
        path=out/'cache'/f'goat_auxiliary_2022_{start:02d}_{signature[:12]}.tif'
        receipt=path.with_suffix('.json')
        previous=json.loads(receipt.read_text()) if receipt.exists() else {}
        if not path.exists() or previous.get('signature')!=signature or sha(path)!=previous.get('sha256'):
            url=image.select(group).getDownloadURL({'crs':'EPSG:5070','crs_transform':transform,'dimensions':[width,height],'format':'GEO_TIFF'})
            response=requests.get(url,timeout=300)
            response.raise_for_status()
            partial=path.with_suffix('.partial.tif')
            partial.write_bytes(response.content)
            with rasterio.open(partial) as src:
                if src.count!=len(group) or src.shape!=(height,width):raise ValueError('Auxiliary download grid mismatch')
            for attempt in range(5):
                try:
                    partial.replace(path)
                    break
                except PermissionError:
                    if attempt==4:raise
                    time.sleep(1)
            dump(receipt,{'signature':signature,'sha256':sha(path),'bands':group,'transform':transform,'source_year':2022,'nodata':-9999})
        paths.append((path,group))
        print('Local auxiliary downloaded:',start+len(group),'/',len(bands),flush=True)
    return paths

def predict_goat(root):
    import ee
    from contextlib import ExitStack
    from rasterio.vrt import WarpedVRT
    from rasterio.enums import Resampling
    from rasterio.windows import Window
    root,out=setup(root)
    ee.Initialize(project=EE_PROJECT)
    selection=json.loads((out/'selection.json').read_text())
    if sha(out/selection['model_file'])!=selection['model_sha256']:raise ValueError('Selected model changed')
    bundle=joblib.load(out/selection['model_file'])
    features=bundle['features']
    aux_bands=[f for f in [WATER]+EMBEDDINGS if f in features]
    auxiliary=download_local_auxiliary(root,out,aux_bands) if aux_bands else []
    soil=gpd.read_file(out/'soils/goat_soils.gpkg',layer='soil_units')
    keys=sorted(soil.mukey.astype(str).unique())
    if not all(k.isdigit() for k in keys):raise ValueError('Non-numeric SSURGO keys')
    # Use current SDA attributes, matching the training snapshot; keep WSS originals for comparison.
    attr_path=out/'soils/local_sda_attributes.json'
    if attr_path.exists():attributes=pd.DataFrame(json.loads(attr_path.read_text())['rows'])
    else:
        quoted=','.join("'"+k+"'" for k in keys)
        query=f'SELECT mukey, hydclprs, drclassdcd, flodfreqdcd, pondfreqprs FROM muaggatt WHERE mukey IN ({quoted})'
        attributes=sda(query)
        dump(attr_path,{'query':query,'rows':attributes.to_dict('records'),'retrieved_utc':datetime.now(timezone.utc).isoformat()})
    attributes=attributes.rename(columns={'hydclprs':'hydric_pct','drclassdcd':'drainage_class','flodfreqdcd':'soil_flood_frequency','pondfreqprs':'ponding_pct'})
    attributes.mukey=attributes.mukey.astype(str)
    for col in SOIL_NUMERIC:attributes[col]=pd.to_numeric(attributes[col],errors='coerce')
    for col in SOIL_CATEGORICAL:attributes[col]=attributes[col].replace({'':np.nan,None:np.nan})
    attributes=attributes.set_index('mukey')
    base_path=root/'goat_island_outputs/ml_land_cover/goat_predictors_2022_2m.tif'
    old_path=root/'goat_island_outputs/ml_land_cover/land_cover.tif'
    with ExitStack() as stack:
        src=stack.enter_context(rasterio.open(base_path))
        old=stack.enter_context(rasterio.open(old_path))
        if src.transform!=old.transform or src.shape!=old.shape:raise ValueError('Original prediction and predictor grids differ')
        profile=src.profile.copy()
        profile.update(count=1,dtype='uint8',nodata=255,compress='deflate')
        dst=stack.enter_context(rasterio.open(out/'land_cover_2022_2m.tif','w',**profile))
        disagreement_dst=stack.enter_context(rasterio.open(out/'disagreement_with_original_2m.tif','w',**profile))
        confidence_profile={**profile,'dtype':'float32','nodata':-9999}
        conf_dst=stack.enter_context(rasterio.open(out/'model_confidence_2m.tif','w',**confidence_profile))
        hydric_dst=stack.enter_context(rasterio.open(out/'soils/hydric_map_unit_pct_2m.tif','w',**confidence_profile))
        vrt_groups=[]
        for path,band_names in auxiliary:
            aux_src=stack.enter_context(rasterio.open(path))
            vrt=stack.enter_context(WarpedVRT(aux_src,crs=src.crs,transform=src.transform,width=src.width,height=src.height,
                resampling=Resampling.nearest,src_nodata=-9999,nodata=-9999))
            vrt_groups.append((vrt,band_names))
        soil_grid=rasterize([(g,int(k)) for g,k in zip(soil.geometry,soil.mukey)],out_shape=src.shape,transform=src.transform,fill=0,dtype='int32')
        boundary=gpd.read_file(root/'goat_island_outputs/preserve_boundary.geojson').to_crs(src.crs)
        parcel_mask=geometry_mask([union_all(boundary.geometry).__geo_interface__],out_shape=src.shape,transform=src.transform,invert=True)
        counts={c:0 for c in CLASSES}
        valid_count=0
        changed_count=0
        for row in range(0,src.height,128):
            window=Window(0,row,src.width,min(128,src.height-row))
            array=src.read(window=window)
            valid=np.isfinite(array).all(axis=0) & (array!=-9999).all(axis=0) & parcel_mask[row:row+int(window.height)]
            data=pd.DataFrame({name:array[i][valid] for i,name in enumerate(BASE)})
            local_keys=soil_grid[row:row+int(window.height)][valid].astype(str)
            for field in SOIL_NUMERIC+SOIL_CATEGORICAL:
                data[field]=pd.Series(local_keys).map(attributes[field]).to_numpy()
            for vrt,band_names in vrt_groups:
                values=vrt.read(window=window)
                for i,name in enumerate(band_names):
                    v=values[i][valid].astype(float)
                    v[v==-9999]=np.nan
                    data[name]=v
            eligible=np.isfinite(data[[f for f in aux_bands]].to_numpy(float)).all(axis=1) if aux_bands else np.ones(len(data),dtype=bool)
            prediction=np.full(valid.shape,255,dtype='uint8')
            confidence=np.full(valid.shape,-9999,dtype='float32')
            hydric=np.full(valid.shape,-9999,dtype='float32')
            change=np.full(valid.shape,255,dtype='uint8')
            flat_valid=np.flatnonzero(valid)
            flat=flat_valid[eligible]
            values=[]
            certainty=[]
            usable=data.loc[eligible,features]
            for start in range(0,len(usable),50000):
                part=usable.iloc[start:start+50000]
                values.append(bundle['model'].predict(part))
                certainty.append(bundle['model'].predict_proba(part).max(axis=1))
            if values:
                predicted=np.concatenate(values).astype('uint8')
                prediction.ravel()[flat]=predicted
                confidence.ravel()[flat]=np.concatenate(certainty)
                prior=old.read(1,window=window).ravel()[flat]
                changed=predicted!=prior
                change.ravel()[flat]=changed.astype('uint8')
                changed_count+=int(changed.sum())
                valid_count+=len(predicted)
                for code in CLASSES:counts[code]+=int((predicted==code).sum())
            known=np.isfinite(data.hydric_pct.to_numpy(float))
            hydric.ravel()[flat_valid[known]]=data.loc[known,'hydric_pct'].to_numpy(float)
            dst.write(prediction,1,window=window)
            disagreement_dst.write(change,1,window=window)
            conf_dst.write(confidence,1,window=window)
            hydric_dst.write(hydric,1,window=window)
            print(f'Local prediction rows {min(row+128,src.height)}/{src.height}',flush=True)
    pd.DataFrame([{'class':c,'class_name':CLASSES[c],'pixels':n,'raster_acres':n*4/4046.8564224} for c,n in counts.items()]).to_csv(out/'class_areas.csv',index=False)
    dump(out/'prediction_manifest.json',{'year':2022,'model':selection['candidate'],'model_sha256':selection['model_sha256'],
        'output_scale_m':2,'coarse_auxiliary_scale_m':10,'water_source_scale_m':30,
        'parcel_mask':'Cell-center geometry mask on the original EPSG:26914 2 m grid.',
        'valid_pixels':valid_count,'disagreement_original_pixels':changed_count,'disagreement_original_pct':100*changed_count/max(valid_count,1),
        'confidence':'Uncalibrated classifier maximum probability; not measured accuracy.',
        'limitations':['SSURGO map-unit context, not pixel-scale soil measurements.','No local independent reference labels completed yet.',
            'No environmental constraints output changed.','2022 model products are not a 2026 map.']})
    local_figures(root)
    prepare_local_review(root)
    return out/'land_cover_2022_2m.tif'

def test_figures(root):
    import matplotlib.pyplot as plt
    root,out=setup(root)
    test=pd.read_csv(out/'fresh_test_metrics.csv')
    test=test.loc[test.scope.eq('all_fresh')]
    fig,ax=plt.subplots(figsize=(8,5))
    labels={'selected_v2':'Selected refinement','original_rf':'Original Random Forest','native_nlcd':'Native 2021 NLCD'}
    ax.bar([labels[n] for n in test.method],test.macro_f1_all_8,color=['#1b9e77','#999999','#377eb8'])
    ax.set(ylim=(0,1),ylabel='Macro F1 against mapped fine reference',title='Fresh geographic test: same samples for every method')
    for i,v in enumerate(test.macro_f1_all_8):ax.text(i,v+.02,f'{v:.3f}',ha='center')
    fig.text(.03,.015,'Sample-based map agreement; not local field accuracy or area-weighted accuracy.',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,1))
    fig.savefig(out/'figures/fresh_test_comparison.png',dpi=180)
    plt.close(fig)
    cm=pd.read_csv(out/'evaluation_reports'/'all_fresh_selected_v2_confusion_matrix.csv',index_col=0).to_numpy()
    normalized=cm/np.maximum(cm.sum(axis=1,keepdims=True),1)
    fig,ax=plt.subplots(figsize=(9,8))
    im=ax.imshow(normalized,cmap='Blues',vmin=0,vmax=1)
    labels=['Water','Developed','Barren','Forest','Low vegetation','Agriculture','Woody wetlands','Herbaceous wetlands']
    ax.set(xticks=range(8),yticks=range(8),xticklabels=labels,yticklabels=labels,xlabel='Selected model prediction',ylabel='Chesapeake mapped reference',title='Selected refinement: fresh-test confusion matrix')
    plt.setp(ax.get_xticklabels(),rotation=40,ha='right')
    for i in range(8):
        for j in range(8):ax.text(j,i,f'{normalized[i,j]:.0%}\n({cm[i,j]})',ha='center',va='center',fontsize=8,color='white' if normalized[i,j]>.5 else 'black')
    fig.colorbar(im,ax=ax,label='Share of reference class')
    fig.tight_layout()
    fig.savefig(out/'figures/fresh_test_confusion_matrix.png',dpi=180)
    plt.close(fig)

def local_figures(root):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap,BoundaryNorm
    from matplotlib.patches import Patch
    from rasterio.plot import plotting_extent
    root,out=setup(root)
    labels=list(CLASSES)
    palette=ListedColormap([COLORS[c] for c in labels])
    fig,axes=plt.subplots(1,2,figsize=(14,6))
    for ax,path,title in [(axes[0],root/'goat_island_outputs/ml_land_cover/land_cover.tif','Original model'),
                          (axes[1],out/'land_cover_2022_2m.tif','Selected refinement')]:
        with rasterio.open(path) as src:
            data=src.read(1)
            display=np.full(data.shape,np.nan)
            for i,c in enumerate(labels):display[data==c]=i
            extent=plotting_extent(src)
            extent=[v/1000 for v in extent]
            ax.imshow(np.ma.masked_invalid(display),cmap=palette,vmin=-.5,vmax=7.5,extent=extent,interpolation='nearest')
            ax.set(title=title,xlabel='UTM easting (km)',ylabel='UTM northing (km)')
            ax.ticklabel_format(useOffset=False,style='plain')
    fig.suptitle('Goat Island · 2022 experimental land-cover predictions on a 2 m grid',fontsize=15)
    fig.legend(handles=[Patch(facecolor=COLORS[c],label=CLASSES[c]) for c in labels],loc='lower center',ncol=4,fontsize=8)
    fig.tight_layout(rect=(0,.1,1,.93))
    fig.savefig(out/'figures/goat_original_vs_refined.png',dpi=180)
    plt.close(fig)
    with rasterio.open(out/'soils/hydric_map_unit_pct_2m.tif') as src:
        array=src.read(1,masked=True)
        fig,ax=plt.subplots(figsize=(10,6))
        im=ax.imshow(array,cmap='YlGnBu',vmin=0,vmax=100,extent=[v/1000 for v in plotting_extent(src)],interpolation='nearest')
        ax.set(title='Goat Island: SSURGO map-unit hydric component percentage',xlabel='UTM easting (km)',ylabel='UTM northing (km)')
        ax.ticklabel_format(useOffset=False,style='plain')
        fig.colorbar(im,ax=ax,label='Hydric components within soil map unit (%)')
        fig.text(.04,.025,'Map-unit context, not the measured wetland status of each 2 m pixel.',fontsize=9)
        fig.tight_layout(rect=(0,.06,1,1))
        fig.savefig(out/'figures/soil_hydric_context.png',dpi=180)
        plt.close(fig)

def prepare_local_review(root):
    import matplotlib.pyplot as plt
    from rasterio.windows import Window
    root,out=setup(root)
    folder=out/'local_reference_review'
    label_path=folder/'review_labels.csv'
    if label_path.exists():
        print('Preserving existing local review labels.',flush=True)
        return label_path
    original=root/'goat_island_outputs/ml_land_cover'
    rng=np.random.default_rng(SEED)
    records,design=[],[]
    with rasterio.open(original/'land_cover.tif') as src:
        data=src.read(1)
        transform,crs=src.transform,src.crs
        for code in CLASSES:
            candidates=np.flatnonzero(data==code)
            chosen=rng.choice(candidates,min(40,len(candidates)),replace=False)
            for flat in chosen:
                row,col=np.unravel_index(flat,data.shape)
                x,y=rasterio.transform.xy(transform,row,col)
                sample_id=f'GI_{len(records)+1:03d}'
                records.append({'sample_id':sample_id,'x':x,'y':y,'row':int(row),'col':int(col),
                    'reference_label':None,'visible_cover':None,'wetland_status':None,
                    'reference_confidence':None,'evidence_source':None,'evidence_date':None,'reviewer':None,'notes':None})
                design.append({'sample_id':sample_id,'sampling_stratum_original_prediction':code,'stratum_population_cells':len(candidates),
                    'stratum_sample_cells':len(chosen),'inclusion_probability':len(chosen)/len(candidates)})
    frame=pd.DataFrame(records)
    geo=gpd.GeoDataFrame(frame,geometry=gpd.points_from_xy(frame.x,frame.y),crs=crs).to_crs(4326)
    geo['longitude'],geo['latitude']=geo.geometry.x,geo.geometry.y
    geo.to_file(folder/'review_points.geojson',driver='GeoJSON')
    geo.drop(columns=['geometry','row','col']).to_csv(label_path,index=False)
    pd.DataFrame(design).to_csv(folder/'sampling_design_DO_NOT_USE_AS_REFERENCE.csv',index=False)
    with rasterio.open(original/'goat_predictors_2022_2m.tif') as imagery:
        for start in range(0,len(frame),20):
            part=frame.iloc[start:start+20]
            fig,axes=plt.subplots(5,4,figsize=(13,16))
            for ax in axes.ravel():ax.set_axis_off()
            for ax,r in zip(axes.ravel(),part.itertuples()):
                image=imagery.read([1,2,3],window=Window(r.col-64,r.row-64,128,128),boundless=True,fill_value=-9999)
                rgb=np.moveaxis(image,0,-1)
                rgb=np.where(rgb<-1,1,rgb)
                ax.imshow(np.clip(rgb,0,1))
                ax.plot([64],[64],marker='+',color='#f00000',markersize=12,markeredgewidth=1.2)
                ax.set_title(r.sample_id,fontsize=11)
            fig.suptitle('Blind local reference review · 2022 NAIP-derived RGB\nLabel the center 2 m cell; each image covers approximately 256 m',fontsize=13)
            fig.tight_layout(rect=(0,0,1,.95))
            fig.savefig(folder/f'review_sheet_{start//20+1:02d}.png',dpi=120)
            plt.close(fig)
    instructions='''Local reference review — labels intentionally blank

Use review_labels.csv or review_points.geojson with the numbered PNG sheets. They show only 2022 NAIP-derived RGB, never model predictions. This is a stratified random pixel sample from the original model map; the hidden design table stores inclusion probabilities for later area-weighted estimates. Spatial autocorrelation still affects uncertainty. There are no sampled original Barren pixels because that class was absent from the original map; absence in this sample does not establish absence on the ground.

Record visible_cover (water, woody vegetation, low vegetation, built surface, bare ground, agriculture, or uncertain), wetland_status (supported wetland, supported non-wetland, or uncertain), evidence_source/date, confidence, reviewer, and notes. Only enter reference_label when evidence supports the complete eight-class definition: 11 Open Water; 21 Developed; 31 Barren Land (Rock/Sand/Clay); 41 Non-wetland forest; 52 Low vegetation; 81 Agriculture; 90 Woody Wetlands; 95 Emergent Herbaceous Wetlands. Leave unresolved labels blank. Aerial appearance alone does not establish wetland status or agricultural land use.

Do not use model outputs or the NLCD training map as reference labels. If soils, NWI, or another model input informs the reference, record that fact; agreement will not establish independent validation of that input. Field observations or separate authoritative evidence are needed for stronger wetland verification. The PNGs provide context and may not resolve every 2 m cell; use original imagery when needed.

This entire local sample remains excluded from fitting and model selection. No independent local accuracy has been calculated because no reference labels have been supplied. The training and external-reference automation is complete independently of this human review.
'''
    (folder/'README.txt').write_text(instructions,encoding='utf-8')
    dump(folder/'review_manifest.json',{'samples':len(frame),'labels_completed':0,'year':2022,'seed':SEED,
        'original_prediction_sha256':sha(original/'land_cover.tif'),'imagery_sha256':sha(original/'goat_predictors_2022_2m.tif'),
        'role':'Local validation only, not training or development.','stratification':'40 random cells per available original predicted class; design weights in a separate hidden table.'})
    print('Prepared blind local reference package:',len(frame),'unlabelled cells',flush=True)
    return label_path
