"""Refresh notebook 07 predictions after a boundary change without refitting its RF."""
from pathlib import Path
from datetime import datetime, timezone
import ast
import hashlib
import json
import math
import shutil
import time
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import reproject, transform_bounds
from rasterio.enums import Resampling
import requests
import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

CLIENT_DATE='2026-12-07'
CRS='EPSG:26914'
ACRE=4046.8564224
CLASSES={21:'Developed',41:'Non-wetland forest',90:'Woody Wetlands',52:'Low vegetation',81:'Agriculture',95:'Emergent Herbaceous Wetlands',11:'Open Water',31:'Barren Land (Rock/Sand/Clay)'}
COLORS={21:'#d73027',41:'#358b45',90:'#b8d9eb',52:'#b8d982',81:'#e6bf45',95:'#6c9fb8',11:'#244c86',31:'#b3a286'}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,default=str),encoding='utf-8')

def predictor_namespace(root):
    import ee
    from IPython.core.inputtransformer2 import TransformerManager
    doc=json.loads((root/'notebooks/07_ML_Land_Cover.ipynb').read_text(encoding='utf-8'))
    manager=TransformerManager();nodes=[]
    for cell in doc['cells']:
        if cell['cell_type']=='code':
            tree=ast.parse(manager.transform_cell(''.join(cell['source'])))
            nodes.extend(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['clear_s2','predictors'])
    if len(nodes)!=2:raise ValueError('Expected original predictor definitions exactly once')
    source=ast.unparse(ast.Module(body=nodes,type_ignores=[]))
    ns={'ee':ee,'YEAR':2022,'METRIC_CRS':CRS,'SOIL_PATH':None,'gpd':gpd,'json':json}
    exec(compile(source,'07_predictor_definitions','exec'),ns)
    return ns,hashlib.sha256(source.encode()).hexdigest()

def download_window(image,transform,width,height,bands,path):
    if path.exists():
        with rasterio.open(path) as s:
            if s.shape==(height,width) and s.count==len(bands) and s.transform.almost_equals(transform) and s.crs==rasterio.crs.CRS.from_string(CRS):
                return s.read()
    for attempt in range(3):
        try:
            params={'crs':CRS,'crs_transform':list(transform)[:6],'dimensions':[width,height],'format':'GEO_TIFF'}
            url=image.getDownloadURL(params)
            response=requests.get(url,timeout=300);response.raise_for_status()
            partial=path.with_suffix('.partial.tif');partial.write_bytes(response.content)
            with rasterio.open(partial) as src:
                if src.count!=len(bands) or src.shape!=(height,width) or not src.transform.almost_equals(transform):
                    raise ValueError('Downloaded grid mismatch')
                array=src.read()
            partial.replace(path)
            return array
        except Exception:
            if attempt==2:raise
            time.sleep(2*(attempt+1))

def run(root):
    import ee
    root=Path(root).resolve();out=root/'goat_island_outputs/ml_land_cover'
    boundary=gpd.read_file(root/'goat_island_outputs/preserve_boundary.geojson').to_crs(CRS)
    roi=boundary.geometry.union_all()
    # Hash the saved WGS84 geometry directly, avoiding a round-trip coordinate change.
    saved_boundary=gpd.read_file(root/'goat_island_outputs/preserve_boundary.geojson')
    boundary_hash=hashlib.sha256(saved_boundary.geometry.iloc[0].wkb).hexdigest()
    selected=gpd.read_file(root/'goat_island_outputs/selected_project_parcels.geojson')
    parcel_ids=sorted(selected.Parcel_Num.astype(str).str.strip())
    model_path=out/'selected_model.joblib';model_hash=sha(model_path)
    artifact=joblib.load(model_path);model=artifact['model'];bands=list(artifact['features'])
    if artifact['year']!=2022 or len(bands)!=18 or set(model.classes_)!=set(CLASSES):raise ValueError('Unexpected main model schema')
    manifest=json.loads((out/'run_manifest.json').read_text(encoding='utf-8'))
    samples=pd.read_csv(out/'training_and_holdout_samples.csv')
    points=gpd.GeoSeries(gpd.points_from_xy(samples.longitude,samples.latitude),crs=4326).to_crs(CRS)
    min_distance=float(points.distance(roi).min())
    if min_distance<10000:raise ValueError('Cached samples violate expanded study exclusion; new sample design required')
    ee.Initialize(project='stalwart-glider-279103')
    ns,predictor_hash=predictor_namespace(root)
    ee_roi=ee.Geometry(json.loads(json.dumps(saved_boundary.geometry.iloc[0].__geo_interface__)))
    print('Building original 2022 predictors for eight-parcel footprint...',flush=True)
    image,provenance=ns['predictors'](ee_roi)
    if image.bandNames().getInfo()!=bands:raise ValueError('Predictor order differs from trained model')
    left=math.floor(roi.bounds[0]/2)*2;top=math.ceil(roi.bounds[3]/2)*2
    width=math.ceil((roi.bounds[2]-left)/2);height=math.ceil((top-roi.bounds[1])/2)
    transform=rasterio.Affine(2,0,left,0,-2,top)
    inside=geometry_mask([roi.__geo_interface__],out_shape=(height,width),transform=transform,invert=True)
    archive=out/'archive'/f'before_eight_parcel_refresh_{CLIENT_DATE}'
    archive.mkdir(parents=True,exist_ok=True)
    for name in ['goat_predictors_2022_2m.tif','land_cover.tif','model_confidence.tif','land_cover.png','model_confidence.png','class_areas.csv','prediction_coverage.json','run_manifest.json','boundary_refresh_required.json']:
        if (out/name).exists() and not (archive/name).exists():shutil.copy2(out/name,archive/name)
    old_features=archive/'goat_predictors_2022_2m.tif'
    old_manifest=json.loads((archive/'run_manifest.json').read_text(encoding='utf-8'))
    array=np.full((len(bands),height,width),-9999,dtype='float32')
    reuse=False;audit={'scene_ids_match':provenance==old_manifest['imagery_provenance']['goat_island']}
    if old_features.exists() and audit['scene_ids_match']:
        with rasterio.open(old_features) as src:
            old=src.read();old_valid=(old!=-9999).all(axis=0)&np.isfinite(old).all(axis=0)
            rows,cols=np.where(old_valid)
            rng=np.random.default_rng(6379)
            locations=rng.choice(len(rows),min(24,len(rows)),replace=False)
            features=[];expected={}
            for j,k in enumerate(locations):
                x,y=rasterio.transform.xy(src.transform,int(rows[k]),int(cols[k]))
                features.append(ee.Feature(ee.Geometry.Point([x,y],CRS),{'audit_id':j}))
                expected[j]=old[:,rows[k],cols[k]]
            check=image.sampleRegions(collection=ee.FeatureCollection(features),properties=['audit_id'],projection=ee.Projection(CRS,list(src.transform)[:6]),geometries=False,tileScale=4).getInfo()
            errors=[]
            for f in check['features']:
                p=f['properties'];errors.append(np.max(np.abs(np.array([p[b] for b in bands])-expected[p['audit_id']])))
            audit.update({'checked_old_cells':len(errors),'max_abs_predictor_difference':float(max(errors)) if errors else None})
            reuse=len(errors)==len(features) and max(errors)<1e-5
            if reuse:
                for i in range(len(bands)):
                    reproject(old[i],array[i],src_transform=src.transform,src_crs=src.crs,src_nodata=-9999,
                        dst_transform=transform,dst_crs=CRS,dst_nodata=-9999,resampling=Resampling.nearest)
    valid=(array!=-9999).all(axis=0)&np.isfinite(array).all(axis=0)
    missing=inside&~valid
    audit['reused_existing_cells']=int((inside&valid).sum())
    audit['requested_new_cells']=int(missing.sum())
    audit['reuse_verified']=bool(reuse)
    print('Cache audit:',audit,flush=True)
    signature=hashlib.sha256((image.serialize()+json.dumps([boundary_hash,list(transform)[:6],width,height,bands])).encode()).hexdigest()[:20]
    cache=out/'cache/boundary_refresh'/signature;cache.mkdir(parents=True,exist_ok=True)
    export=image.select(bands).toFloat().clip(ee_roi).unmask(-9999,False)
    if missing.any():
        rr,cc=np.where(missing);rmin,rmax=int(rr.min()),int(rr.max())+1;cmin,cmax=int(cc.min()),int(cc.max())+1
        windows=[]
        for row in range(rmin,rmax,512):
            for col in range(cmin,cmax,512):
                h,w=min(512,rmax-row),min(512,cmax-col)
                if missing[row:row+h,col:col+w].any():windows.append((row,col,h,w))
        for k,(row,col,h,w) in enumerate(windows,1):
            grid=transform*rasterio.Affine.translation(col,row)
            print(f'Downloading predictor window {k}/{len(windows)} ({w} x {h}, 18 bands)...',flush=True)
            values=download_window(export,grid,w,h,bands,cache/f'predictors_{row}_{col}.tif')
            take=missing[row:row+h,col:col+w]
            view=array[:,row:row+h,col:col+w];view[:,take]=values[:,take]
    valid=inside&(array!=-9999).all(axis=0)&np.isfinite(array).all(axis=0)
    if valid.sum()/inside.sum()<.99:raise ValueError(f'Incomplete predictor coverage: {valid.sum()}/{inside.sum()}')
    array[:,~inside]=-9999
    profile={'driver':'GTiff','width':width,'height':height,'crs':CRS,'transform':transform,'compress':'deflate'}
    feature_path=out/'goat_predictors_2022_2m.tif'
    temporary=feature_path.with_suffix('.partial.tif')
    with rasterio.open(temporary,'w',**profile,count=len(bands),dtype='float32',nodata=-9999) as dst:
        dst.write(array);dst.descriptions=tuple(bands)
    temporary.replace(feature_path)
    prediction=np.full((height,width),255,dtype='uint8');probability=np.full((height,width),-9999,dtype='float32')
    flat=np.flatnonzero(valid)
    for offset in range(0,len(flat),100000):
        cells=flat[offset:offset+100000]
        X=pd.DataFrame(array.reshape(len(bands),-1)[:,cells].T,columns=bands)
        p=model.predict_proba(X)
        prediction.ravel()[cells]=model.classes_[p.argmax(axis=1)];probability.ravel()[cells]=p.max(axis=1)
        print(f'Predicted {min(offset+100000,len(flat)):,}/{len(flat):,} cells',flush=True)
    for name,values,dtype,nodata in [('land_cover.tif',prediction,'uint8',255),('model_confidence.tif',probability,'float32',-9999)]:
        temp=out/(name+'.partial.tif')
        with rasterio.open(temp,'w',**profile,count=1,dtype=dtype,nodata=nodata) as dst:dst.write(values,1)
        temp.replace(out/name)
    areas=pd.DataFrame([{'code':int(c),'class':CLASSES[int(c)],'raster_acres':float((prediction==c).sum()*4/ACRE),'raster_pct':float(100*(prediction==c).sum()/valid.sum())} for c in model.classes_])
    areas.to_csv(out/'class_areas.csv',index=False)
    coverage={'valid_cells':int(valid.sum()),'parcel_cells':int(inside.sum()),'valid_pct':float(100*valid.sum()/inside.sum()),
        'boundary_hash':boundary_hash,'parcel_count':len(parcel_ids),'vector_acres':roi.area/ACRE,'raster_acres':valid.sum()*4/ACRE}
    dump(out/'prediction_coverage.json',coverage)
    holdout=samples.loc[samples.split.eq('test')];held_pred=model.predict(holdout[bands]);codes=sorted(CLASSES)
    held={'samples':len(holdout),'agreement':accuracy_score(holdout.label,held_pred),'macro_f1':f1_score(holdout.label,held_pred,labels=codes,average='macro',zero_division=0)}
    pd.DataFrame(classification_report(holdout.label,held_pred,labels=codes,target_names=[CLASSES[c] for c in codes],output_dict=True,zero_division=0)).T.to_csv(out/'refreshed_holdout_class_report.csv')
    pd.DataFrame(confusion_matrix(holdout.label,held_pred,labels=codes),index=codes,columns=codes).to_csv(out/'refreshed_holdout_confusion_matrix.csv')
    dump(out/'refreshed_holdout_metrics.json',held)
    manifest.update({'run_utc':datetime.now(timezone.utc).isoformat(),'client_refresh_date':CLIENT_DATE,'boundary_hash':boundary_hash,
        'parcel_ids':parcel_ids,'spatial_refresh_only':True,'model_sha256':model_hash,'model_refitted':False,
        'predictor_function_sha256':predictor_hash,'predictor_cache_audit':audit,'prediction_coverage':coverage,
        'refreshed_holdout_metrics':held,'sample_exclusion_audit':{'minimum_distance_m':min_distance,'samples_inside_10km':0,'training_rows':int(samples.split.eq('train').sum()),'holdout_rows':len(holdout)}})
    manifest['imagery_provenance']['goat_island']=provenance
    dump(out/'run_manifest.json',manifest)
    make_maps(out,boundary,prediction,probability,transform,roi.area/ACRE)
    if sha(model_path)!=model_hash:raise RuntimeError('Saved model changed during prediction refresh')
    dump(out/'spatial_refresh_verification.json',{'model_unchanged':True,'model_sha256':model_hash,'boundary_hash':boundary_hash,
        'sample_sha256':sha(out/'training_and_holdout_samples.csv'),'predictor_sha256':sha(feature_path),
        'old_predictions_archived':str(archive),'coverage':coverage,'holdout':held,'audit':audit})
    print(areas.to_string(index=False),flush=True);print('Coverage:',coverage,flush=True);print('Holdout:',held,flush=True)
    return coverage

def make_maps(out,boundary,prediction,probability,transform,acres):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    extent=[transform.c,transform.c+prediction.shape[1]*2,transform.f-prediction.shape[0]*2,transform.f]
    codes=list(CLASSES);indexed=np.full(prediction.shape,np.nan)
    for i,c in enumerate(codes):indexed[prediction==c]=i
    fig,ax=plt.subplots(figsize=(13,8))
    ax.imshow(np.ma.masked_invalid(indexed),extent=extent,cmap=ListedColormap([COLORS[c] for c in codes]),vmin=-.5,vmax=len(codes)-.5,interpolation='nearest')
    boundary.boundary.plot(ax=ax,color='#292929',linewidth=.65)
    ax.set(title=f'Goat Island experimental ML land cover | 2022 | eight parcels ({acres:.1f} acres)',xlabel='UTM easting (m)',ylabel='UTM northing (m)')
    ax.ticklabel_format(style='plain',useOffset=False)
    w,s,e,n=boundary.total_bounds;x=w+100;y=s+80
    ax.plot([x,x+500],[y,y],color='#222222',lw=2);ax.text(x+250,y+35,'500 m',ha='center',fontsize=9)
    ax.annotate('Grid N',xy=(.95,.95),xytext=(.95,.82),xycoords='axes fraction',ha='center',arrowprops={'arrowstyle':'-|>'})
    fig.legend(handles=[Patch(facecolor=COLORS[c],label=CLASSES[c]+(' (0 mapped)' if not (prediction==c).any() else '')) for c in codes],loc='lower center',bbox_to_anchor=(.5,.085),ncol=4,fontsize=9)
    fig.text(.055,.025,'Original eight-class Random Forest; 18 NAIP, seasonal Sentinel-2 and terrain predictors. Full parcel footprint includes water/slough portions.\n2 m output spacing does not establish independently validated 2 m accuracy. NLCD supplied weak training labels.',fontsize=9,color='#444444')
    fig.tight_layout(rect=(0,.21,1,.97));fig.savefig(out/'land_cover.png',dpi=180,facecolor='white');plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,8))
    im=ax.imshow(np.ma.masked_where(probability==-9999,probability),extent=extent,cmap='viridis',vmin=0,vmax=1,interpolation='nearest')
    boundary.boundary.plot(ax=ax,color='#292929',linewidth=.6)
    ax.set(title='Goat Island ML class score | expanded eight-parcel footprint',xlabel='UTM easting (m)',ylabel='UTM northing (m)')
    ax.ticklabel_format(style='plain',useOffset=False)
    fig.colorbar(im,ax=ax,label='Maximum RF class score (uncalibrated)',shrink=.8)
    fig.text(.08,.03,'High model scores do not establish local classification accuracy. Water and slough remain inside the parcel boundary.',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,.97));fig.savefig(out/'model_confidence.png',dpi=180,facecolor='white');plt.close(fig)

if __name__=='__main__':
    run(Path(r'C:/Users/Nishil/Documents/GitHub/goat-island-analysis'))
