"""Post-correction geographic confirmation; never fits or selects a model."""
from pathlib import Path
from datetime import datetime,timezone
import json
import hashlib
import numpy as np
import pandas as pd
import rasterio
import joblib
import ee
from shapely.geometry import box
from sklearn.metrics import f1_score,accuracy_score,classification_report,confusion_matrix
import ml_land_cover_refinement as m

SITES=[('pg_southwest_confirm','prince_georges',[-76.98,38.65,-76.92,38.71]),
       ('dorchester_north_confirm','dorchester',[-76.09,38.53,-76.03,38.59])]

def run(root):
    root,parent=m.setup(root)
    out=parent/'confirmation_test'
    (out/'cache').mkdir(parents=True,exist_ok=True)
    selection=json.loads((parent/'selection.json').read_text())
    if selection.get('soil_category_parsing_revision')!=2:raise ValueError('Corrected model is required')
    if m.sha(parent/selection['model_file'])!=selection['model_sha256']:raise ValueError('Frozen model changed')
    declaration={'sites':SITES,'model_sha256':selection['model_sha256'],
        'selection_sha256':m.sha(parent/'selection.json'),
        'policy':'Selected corrected model only; no fitting, tuning, or candidate reselection. This check follows the documented CSV-category implementation correction.',
        'classes':list(m.CLASSES),'seed':m.SEED}
    declaration['signature']=hashlib.sha256(json.dumps(declaration,sort_keys=True).encode()).hexdigest()
    declared=out/'declaration.json'
    if declared.exists():
        if json.loads(declared.read_text())['signature']!=declaration['signature']:raise ValueError('Confirmation model or sites changed')
    else:m.dump(declared,{**declaration,'declared_utc':datetime.now(timezone.utc).isoformat()})
    if (out/'metrics.csv').exists():
        return pd.read_csv(out/'metrics.csv')
    ee.Initialize(project=m.EE_PROJECT)
    old=root/'goat_island_outputs/ml_land_cover'
    metadata=json.loads((old/'chesapeake_test/test_manifest.json').read_text())
    helper=m.original_module(root)
    prior_rectangles=[info['bounds_wgs84'] for info in metadata['sites'].values()]+[b for _,_,b in m.FRESH_SITES]
    frames=[]
    for site,county,bounds in SITES:
        if any(box(*bounds).distance(box(*b))<.009 for b in prior_rectangles):raise ValueError('Confirmation site overlaps an examined window')
        source=old/'chesapeake_test/reference'/metadata['reference_sources'][county]['file']
        reference,transform,crs,coverage,raw,raw_four=helper.site_reference(source,bounds)
        points,population=helper.sample_reference(reference,transform,crs,site,raw_four)
        points['year']=2021
        points.to_csv(out/f'{site}_reference_samples.csv',index=False)
        m.dump(out/f'{site}_reference_metadata.json',{'bounds':bounds,'coverage':coverage,'population':population,
            'source_sha256':m.sha(source),'projection':crs.to_string(),'transform':list(transform)[:6]})
        namespace,source_hash=helper.predictor_functions(root)
        namespace['METRIC_CRS']='EPSG:5070'
        image,provenance=namespace['predictors'](ee.Geometry.Rectangle(bounds,geodesic=False))
        projection=ee.Projection('EPSG:5070',list(transform)[:6])
        rows=[]
        for start in range(0,len(points),150):
            part=points.iloc[start:start+150]
            signature=hashlib.sha256(json.dumps({'ids':provenance,'source_hash':source_hash,'sample_ids':part.sample_id.tolist()}).encode()).hexdigest()
            path=out/'cache'/f'{site}_{start:04d}.json'
            record=json.loads(path.read_text()) if path.exists() else {}
            if record.get('signature')!=signature:
                fc=ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.longitude,r.latitude]),{'sample_id':r.sample_id}) for r in part.itertuples()])
                response=image.sampleRegions(collection=fc,properties=['sample_id'],projection=projection,tileScale=4).getInfo()
                record={'signature':signature,'rows':[f['properties'] for f in response['features']]}
                m.dump(path,record)
            rows.extend(record['rows'])
            print(f'Confirmation {site}: {min(start+150,len(points))}/{len(points)}',flush=True)
        frames.append(points.merge(pd.DataFrame(rows),on='sample_id',how='left',validate='one_to_one'))
        m.dump(out/f'{site}_imagery_provenance.json',provenance)
    data=pd.concat(frames,ignore_index=True)
    soil=m.soil_points(data,out)
    auxiliary=m.auxiliary_points(data,out)
    data=data.merge(soil,on='sample_id',how='left',validate='one_to_one').merge(auxiliary,on='sample_id',how='left',validate='one_to_one')
    data['valid']=np.isfinite(data[m.BASE+[m.WATER]+m.EMBEDDINGS].to_numpy(float)).all(axis=1)
    data.to_csv(out/'samples_with_predictors.csv',index=False)
    test=data.loc[data.valid].copy()
    chosen=joblib.load(parent/selection['model_file'])
    original=joblib.load(old/'selected_model.joblib')
    test['selected_prediction']=chosen['model'].predict(test[chosen['features']])
    test['original_prediction']=original['model'].predict(test[m.BASE])
    # The native-baseline helper uses a site registry only to locate each window.
    original_sites=m.FRESH_SITES
    try:
        m.FRESH_SITES=SITES
        native=m.native_nlcd_predictions(test,out)
    finally:m.FRESH_SITES=original_sites
    test=test.merge(native,on='sample_id',validate='one_to_one')
    if test.native_nlcd.isna().any():raise ValueError('Native NLCD coverage incomplete')
    test.to_csv(out/'predictions.csv',index=False)
    results=[]
    scopes=[('all_confirmation',test)]+[(site,test.loc[test.site==site]) for site,_,_ in SITES]
    for scope,frame in scopes:
        for name,column in [('selected_v2','selected_prediction'),('original_rf','original_prediction'),('native_nlcd','native_nlcd')]:
            y=frame[column].astype(int)
            results.append({'scope':scope,'method':name,'samples':len(frame),'reference_classes':frame.label.nunique(),
                'macro_f1_all_8':f1_score(frame.label,y,labels=list(m.CLASSES),average='macro',zero_division=0),
                'macro_f1_supported':f1_score(frame.label,y,labels=sorted(frame.label.unique()),average='macro',zero_division=0),
                'sample_agreement':accuracy_score(frame.label,y)})
            report=classification_report(frame.label,y,labels=list(m.CLASSES),target_names=list(m.CLASSES.values()),output_dict=True,zero_division=0)
            pd.DataFrame(report).T.to_csv(out/f'{scope}_{name}_class_report.csv')
            cm=confusion_matrix(frame.label,y,labels=list(m.CLASSES))
            pd.DataFrame(cm,index=list(m.CLASSES),columns=list(m.CLASSES)).to_csv(out/f'{scope}_{name}_confusion_matrix.csv')
    metrics=pd.DataFrame(results)
    metrics.to_csv(out/'metrics.csv',index=False)
    m.dump(out/'verification.json',{'selected_model_unchanged':m.sha(parent/selection['model_file'])==selection['model_sha256'],
        'model_frozen_before_declaration':(parent/'selection.json').stat().st_mtime<=declared.stat().st_mtime,
        'requested_samples':len(data),'valid_samples':len(test),'all_eight_classes_represented':set(test.label)==set(m.CLASSES),
        'sample_sha256':m.sha(out/'samples_with_predictors.csv'),'model_sha256':selection['model_sha256'],
        'limitations':'Same-counties mapped-reference agreement; not field truth or independent local Texas accuracy.'})
    plot(parent,metrics)
    print(metrics.to_string(index=False),flush=True)
    return metrics

def plot(parent,metrics):
    import matplotlib.pyplot as plt
    frame=metrics.loc[metrics.scope.eq('all_confirmation')]
    fig,ax=plt.subplots(figsize=(9,5))
    names={'selected_v2':'Corrected refinement','original_rf':'Original Random Forest','native_nlcd':'Native 2021 NLCD'}
    ax.bar([names[n] for n in frame.method],frame.macro_f1_all_8,color=['#1b9e77','#999999','#377eb8'])
    ax.set(ylim=(0,1),ylabel='Macro F1 against mapped fine reference',title='Additional geographic confirmation: same samples for every method')
    for i,v in enumerate(frame.macro_f1_all_8):ax.text(i,v+.02,f'{v:.3f}',ha='center')
    fig.text(.03,.015,'Model frozen after category correction; no further fitting. Sample-based map agreement.',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,1))
    fig.savefig(parent/'figures/confirmation_comparison.png',dpi=180)
    plt.close(fig)

if __name__=='__main__':
    import matplotlib
    matplotlib.use('Agg')
    run(Path(r'C:/Users/Nishil/Documents/GitHub/goat-island-analysis'))
