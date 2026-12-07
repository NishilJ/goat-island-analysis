"""Native 30 m NLCD agreement for notebook 07's refreshed map; no V2 dependency."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,math
import requests
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.warp import transform_bounds,reproject
from rasterio.enums import Resampling
import shapely
from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix

CROSSWALK={11:11,21:21,22:21,23:21,24:21,31:31,41:41,42:41,43:41,52:52,71:52,81:81,82:81,90:90,95:95}
CLASSES={11:'Open Water',21:'Developed',31:'Barren Land',41:'Non-wetland forest',52:'Low vegetation',81:'Agriculture',90:'Woody Wetlands',95:'Emergent Herbaceous Wetlands'}

def run(root):
    root=Path(root);parent=root/'goat_island_outputs/ml_land_cover';out=parent/'local_nlcd_agreement';out.mkdir(exist_ok=True)
    with rasterio.open(parent/'land_cover.tif') as src:
        prediction=src.read(1);grid,crs=src.transform,src.crs
        b=transform_bounds(src.crs,5070,*src.bounds,densify_pts=21)
    left=math.floor((b[0]+2415585)/30)*30-2415585;bottom=math.floor((b[1]-164805)/30)*30+164805
    width=math.ceil((b[2]-left)/30);height=math.ceil((b[3]-bottom)/30)
    layer='Land-Cover-Native_conus_year_data';workspace='mrlc_'+layer
    url=f'https://dmsdata.cr.usgs.gov/geoserver/{workspace}/wcs'
    params={'service':'WCS','request':'GetCoverage','version':'1.0.0','coverage':f'{workspace}:{layer}',
        'crs':'EPSG:5070','response_crs':'EPSG:5070','bbox':f'{left},{bottom},{left+width*30},{bottom+height*30}',
        'width':width,'height':height,'format':'GeoTIFF','time':'2022-01-01T00:00:00.000Z','interpolation':'nearest neighbor'}
    signature=hashlib.sha256(json.dumps(params,sort_keys=True).encode()).hexdigest()
    path=out/'nlcd_2022_native_30m.tif';receipt=out/'nlcd_source.json'
    previous=json.loads(receipt.read_text()) if receipt.exists() else {}
    if not path.exists() or previous.get('signature')!=signature:
        response=requests.get(url,params=params,timeout=180);response.raise_for_status()
        if 'tiff' not in response.headers.get('Content-Type','').lower():raise RuntimeError(response.text[:500])
        partial=path.with_suffix('.partial.tif');partial.write_bytes(response.content)
        with rasterio.open(partial) as check:
            expected=rasterio.Affine(30,0,left,0,-30,bottom+height*30)
            if check.count!=1 or check.shape!=(height,width) or not np.allclose(check.res,(30,30)) or not check.transform.almost_equals(expected) or check.crs.to_epsg()!=5070:
                raise ValueError('Unexpected native reference grid')
        partial.replace(path)
        receipt.write_text(json.dumps({'source':response.url,'params':params,'signature':signature,
            'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'retrieved_utc':datetime.now(timezone.utc).isoformat()},indent=2),encoding='utf-8')
    with rasterio.open(path) as src:
        raw=src.read(1);native_grid,native_crs=src.transform,src.crs
    lookup=np.full(256,255,dtype='uint8')
    for a,b in CROSSWALK.items():lookup[a]=b
    reference=lookup[raw]
    majority=np.full(reference.shape,255,dtype='uint8')
    reproject(prediction,majority,src_transform=grid,src_crs=crs,src_nodata=255,
        dst_transform=native_grid,dst_crs=native_crs,dst_nodata=255,resampling=Resampling.mode)
    boundary=gpd.read_file(root/'goat_island_outputs/preserve_boundary.geojson')
    roi=boundary.to_crs(native_crs).geometry.union_all()
    rows,cols=np.indices(reference.shape);x=native_grid.c+cols*30;y=native_grid.f-rows*30
    cells=shapely.box(x,y-30,x+30,y)
    cover=shapely.area(shapely.intersection(cells,roi))/900
    valid=(cover>=.5)&(reference!=255)&(majority!=255)
    actual,predicted=reference[valid],majority[valid];codes=list(CLASSES);present=sorted(set(actual))
    metrics={'comparison':'2022 NLCD; native 30 m majority; >=50% exact parcel overlap','cells':int(valid.sum()),
        'agreement':accuracy_score(actual,predicted),
        'macro_f1_reference_present':f1_score(actual,predicted,labels=present,average='macro',zero_division=0),
        'macro_f1_all_eight':f1_score(actual,predicted,labels=codes,average='macro',zero_division=0),
        'reference_classes_present':[int(c) for c in present],
        'boundary_hash':hashlib.sha256(boundary.geometry.iloc[0].wkb).hexdigest(),
        'interpretation':'Map agreement with weak-label source, not independent local accuracy or 2 m validation.'}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    report=classification_report(actual,predicted,labels=codes,target_names=list(CLASSES.values()),output_dict=True,zero_division=0)
    pd.DataFrame(report).T.to_csv(out/'class_report.csv')
    matrix=confusion_matrix(actual,predicted,labels=codes)
    pd.DataFrame(matrix,index=codes,columns=codes).to_csv(out/'confusion_matrix.csv')
    with rasterio.open(out/'prediction_majority_native_30m.tif','w',driver='GTiff',count=1,dtype='uint8',
        width=width,height=height,crs=native_crs,transform=native_grid,nodata=255,compress='deflate') as dst:dst.write(majority,1)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    totals=matrix.sum(axis=1,keepdims=True)
    normalized=np.divide(matrix,totals,out=np.zeros(matrix.shape,dtype=float),where=totals!=0)
    fig,ax=plt.subplots(figsize=(11,9));im=ax.imshow(normalized,cmap='Blues',vmin=0,vmax=1)
    labels=['Water','Developed','Barren','Forest','Low vegetation','Agriculture','Woody wetlands','Emergent wetlands']
    ax.set_xticks(range(8),labels,rotation=45,ha='right');ax.set_yticks(range(8),labels)
    for row in range(8):
        for col in range(8):
            text=f'{normalized[row,col]:.0%}\n({matrix[row,col]})' if totals[row,0] else '—'
            ax.text(col,row,text,ha='center',va='center',fontsize=8,color='white' if normalized[row,col]>.5 else '#222222')
    ax.set(title=f'Expanded Goat Island | agreement with 2022 NLCD ({valid.sum():,} native cells)',xlabel='Predicted class',ylabel='NLCD reference class')
    fig.colorbar(im,ax=ax,label='Share of each reference class',shrink=.7)
    fig.text(.08,.025,'30 m majority aggregation and >=50% parcel overlap. Counts are native NLCD cells; this is map agreement, not independent field accuracy.',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.98));fig.savefig(out/'confusion_matrix.png',dpi=170,facecolor='white');plt.close(fig)
    print(json.dumps(metrics,indent=2),flush=True)
    return metrics
