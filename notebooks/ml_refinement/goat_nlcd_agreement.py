"""Same-year Goat Island map agreement with native NLCD, not field accuracy."""
from pathlib import Path
from datetime import datetime,timezone
import json
import hashlib
import math
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import requests
import shapely
from rasterio.warp import transform_bounds,reproject
from rasterio.enums import Resampling
from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix

CLASS_MAP={11:11,21:21,22:21,23:21,24:21,31:31,41:41,42:41,43:41,52:52,71:52,81:81,82:81,90:90,95:95}
CLASSES={11:'Open Water',21:'Developed',31:'Barren Land (Rock/Sand/Clay)',41:'Non-wetland forest',52:'Low vegetation',81:'Agriculture',90:'Woody Wetlands',95:'Emergent Herbaceous Wetlands'}

def run(root):
    root=Path(root).resolve()
    out=root/'goat_island_outputs/ml_land_cover_v2/goat_nlcd_agreement'
    out.mkdir(exist_ok=True)
    original=root/'goat_island_outputs/ml_land_cover/land_cover.tif'
    refined=root/'goat_island_outputs/ml_land_cover_v2/land_cover_2022_2m.tif'
    with rasterio.open(refined) as src:
        bounds=transform_bounds(src.crs,5070,*src.bounds,densify_pts=21)
        shape,transform,crs=src.shape,src.transform,src.crs
    left=math.floor((bounds[0]+2415585)/30)*30-2415585
    bottom=math.floor((bounds[1]-164805)/30)*30+164805
    width,height=math.ceil((bounds[2]-left)/30),math.ceil((bounds[3]-bottom)/30)
    layer='Land-Cover-Native_conus_year_data'
    workspace='mrlc_'+layer
    url=f'https://dmsdata.cr.usgs.gov/geoserver/{workspace}/wcs'
    params={'service':'WCS','request':'GetCoverage','version':'1.0.0','coverage':f'{workspace}:{layer}',
        'crs':'EPSG:5070','response_crs':'EPSG:5070','bbox':f'{left},{bottom},{left+width*30},{bottom+height*30}',
        'width':width,'height':height,'format':'GeoTIFF','time':'2022-01-01T00:00:00.000Z','interpolation':'nearest neighbor'}
    path=out/'goat_nlcd_2022_native_30m.tif'
    if not path.exists():
        response=requests.get(url,params=params,timeout=180)
        response.raise_for_status()
        if 'tiff' not in response.headers.get('Content-Type','').lower():raise RuntimeError(response.text[:300])
        partial=path.with_suffix('.partial.tif')
        partial.write_bytes(response.content)
        with rasterio.open(partial) as check:
            assert check.count==1 and check.shape==(height,width) and np.allclose(check.res,(30,30))
        partial.replace(path)
        path.with_suffix('.json').write_text(json.dumps({'url':response.url,'params':params,
            'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'retrieved_utc':datetime.now(timezone.utc).isoformat()},indent=2))
    with rasterio.open(path) as src:
        native=src.read(1)
        native_transform,native_crs=src.transform,src.crs
    lookup=np.full(256,255,dtype='uint8')
    for source,target in CLASS_MAP.items():lookup[source]=target
    reference=lookup[native]
    reference2=np.full(shape,255,dtype='uint8')
    reproject(reference,reference2,src_transform=native_transform,src_crs=native_crs,src_nodata=255,
              dst_transform=transform,dst_crs=crs,dst_nodata=255,resampling=Resampling.nearest)
    roi=shapely.union_all(gpd.read_file(root/'goat_island_outputs/preserve_boundary.geojson').to_crs(native_crs).geometry)
    rows,cols=np.indices(native.shape)
    x=native_transform.c+cols*native_transform.a
    y=native_transform.f+rows*native_transform.e
    cells=shapely.box(x,y+native_transform.e,x+native_transform.a,y)
    coverage=shapely.area(shapely.intersection(cells,roi))/abs(native_transform.a*native_transform.e)
    metrics=[]
    for name,model_path in [('original_rf',original),('refined_rf',refined)]:
        with rasterio.open(model_path) as src:
            prediction=src.read(1)
            assert src.shape==shape and src.transform==transform and src.crs==crs
        common=(prediction!=255)&(reference2!=255)
        majority=np.full(native.shape,255,dtype='uint8')
        reproject(prediction,majority,src_transform=transform,src_crs=crs,src_nodata=255,
                  dst_transform=native_transform,dst_crs=native_crs,dst_nodata=255,resampling=Resampling.mode)
        for scale,y,pred in [
            ('2m_grid_area_agreement',reference2[common],prediction[common]),
            ('native_30m_majority_min50pct_parcel',reference[(coverage>=.5)&(reference!=255)&(majority!=255)],majority[(coverage>=.5)&(reference!=255)&(majority!=255)]),
        ]:
            supported=sorted(set(y))
            metrics.append({'model':name,'comparison':scale,'cells':len(y),'reference_classes':len(supported),
                'agreement':accuracy_score(y,pred),'macro_f1_reference_present':f1_score(y,pred,labels=supported,average='macro',zero_division=0),
                'macro_f1_all_8':f1_score(y,pred,labels=list(CLASSES),average='macro',zero_division=0)})
            report=classification_report(y,pred,labels=list(CLASSES),target_names=list(CLASSES.values()),output_dict=True,zero_division=0)
            pd.DataFrame(report).T.to_csv(out/f'{name}_{scale}_class_report.csv')
            cm=confusion_matrix(y,pred,labels=list(CLASSES))
            pd.DataFrame(cm,index=list(CLASSES),columns=list(CLASSES)).to_csv(out/f'{name}_{scale}_confusion_matrix.csv')
        with rasterio.open(out/f'{name}_majority_on_nlcd_grid.tif','w',driver='GTiff',count=1,dtype='uint8',
                width=width,height=height,crs=native_crs,transform=native_transform,nodata=255,compress='deflate') as dst:
            dst.write(majority,1)
    results=pd.DataFrame(metrics)
    results.to_csv(out/'agreement_metrics.csv',index=False)
    (out/'README.txt').write_text('Same-year 2022 comparison on the selected Goat Island parcels, using the model eight-class crosswalk. These are map-agreement scores, not independent field accuracy. NLCD supplies original weak training labels and also contributes targets to the satellite-embedding pretraining. The 2 m comparison repeats coarse reference labels and is an area-agreement calculation, not hundreds of thousands of independent validation observations. The native comparison aggregates predictions by majority and retains NLCD cells with at least 50% exact parcel overlap. No confidence intervals or 2 m reference precision are claimed. Native NLCD cells can mix cover and differ from finer boundaries. Macro F1 reference_present averages only classes actually present in the reference; all_8 also includes absent classes as zero. Use agreement and per-class tables alongside either macro score.\n',encoding='utf-8')
    print(results.to_string(index=False),flush=True)
    return results

if __name__=='__main__':
    run(Path(r'C:/Users/Nishil/Documents/GitHub/goat-island-analysis'))
