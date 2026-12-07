"""Dated public trail references and an explicitly OSM-based existing-network map."""
from pathlib import Path
import json
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import shapes
from shapely.geometry import Point, shape
from shapely import union_all

TF='https://www.trailforks.com/region/goat-island-preserve-33774/'
COUNTY='https://www.dallascounty.org/departments/plandev/openspaces/locations/10-goat-island.php'
CHECKED='2026-12-06'

def prepare(root):
    out=Path(root)/'goat_island_outputs/trail_screening'
    out.mkdir(parents=True,exist_ok=True)
    context={
        'checked_local_date':CHECKED,
        'source_access':'Public web text reviewed; page crawl dates vary. No authenticated GPX export acquired.',
        'county_source':COUNTY,'dorba_source':'https://www.dorba.org/content.aspx?club_id=600794&module_id=372086&page_id=22',
        'trailforks_source':TF,'association':'DORBA','manager':'Dallas County',
        'county_preserve_acres':637,'county_soft_surface_trail_miles':9,
        'trailforks_overview_trail_count':13,'trailforks_overview_distance_miles_rounded':9,
        'reported_region_status':'Closed','reported_status_date':'2026-10-04',
        'status_interpretation':'Dated trail-system report; operational status today and whole-preserve closure are not independently confirmed.',
        'trailhead_lon_lat':[-96.662350,32.632540],
        'trailhead_source':'https://www.trailforks.com/trails/goat-island-trailhead-access/',
        'parking_lon_lat':[-96.662279,32.632745],
        'parking_source':'https://www.trailforks.com/poi/72424/',
        'geometry_source':'OpenStreetMap contributors (ODbL), cached extract; not DORBA/Trailforks linework.',
        'geometry_limit':'Mapped paths/tracks can be incomplete, unnamed or have uncertain access. Geometry and operational status are separate evidence.',
        'catalog_limit':'Trail counts differ between overview and filtered/cached lists; named-reference inventory is not a complete current network census.'}
    (out/'dorba_reference.json').write_text(json.dumps(context,indent=2),encoding='utf-8')
    # Names from the public trail catalog/overview, not inferred matches to OSM lines.
    catalog=[('Bobcats Trail','bobcats-trail'),('Coyote Run Trail','coyote-run-trail'),
        ('Eagles Trail','eagles-trail'),('Hogs Wild Trail','hogs-wild-trail'),
        ('Horned Frogs','horned-frogs'),("Joe's Riverside Trail",'joes-riverside-trail'),
        ('Mustangs Trail','mustangs-trail'),('Road Runner (Levee)','road-runner-levee'),
        ('Silverado Trail','silverado-trail'),('The Rapids Trail','the-rapids-trail'),
        ('The Waterfall Trail','the-waterfall-trail'),('Wilderness Trail','wilderness-trail-491203'),
        ('Goat Island Trailhead Access','goat-island-trailhead-access'),
        ('The Island Trails Connector',None),('Main Trails Connector',None),('Belt Line Bridge Exit',None)]
    # Use catalog/overview source URLs for the names, avoiding unverified guessed per-trail URLs.
    inventory=pd.DataFrame([{'trail_name':name,'reference_source':TF+'trails/' if i<12 else TF,
        'checked_local_date':CHECKED,'line_geometry_acquired':False,
        'status_assignment':'Do not infer individual status from existence in the catalog'}
        for i,(name,_) in enumerate(catalog)])
    inventory.to_csv(out/'dorba_trail_reference_inventory.csv',index=False)
    reports=[]
    for name in ['Hogs Wild Trail','Bobcats Trail','Belt Line Bridge Exit','Road Runner (Levee)']:
        reports.append({'trail_name':name,'report_date':'2026-10-04','condition':'Prevalent Mud','source':TF,'checked_date':CHECKED})
    for name in ['Goat Island Trailhead Access','The Waterfall Trail','The Rapids Trail','Wilderness Trail',
                 'Coyote Run Trail','Eagles Trail','The Island Trails Connector','Main Trails Connector','Horned Frogs']:
        reports.append({'trail_name':name,'report_date':'2026-10-04','condition':'Variable','source':TF,'checked_date':CHECKED})
    pd.DataFrame(reports).to_csv(out/'dorba_dated_condition_references.csv',index=False)
    points=gpd.GeoDataFrame({'reference':['Trailhead access','Trailhead parking'],
        'source':[context['trailhead_source'],context['parking_source']]},
        geometry=[Point(*context['trailhead_lon_lat']),Point(*context['parking_lon_lat'])],crs=4326)
    points.to_file(out/'dorba_reference_points.geojson',driver='GeoJSON')
    return context

def summarize_and_plot(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.colors import ListedColormap
    root=Path(root);data=root/'goat_island_outputs';out=data/'trail_screening'
    context=json.loads((out/'dorba_reference.json').read_text(encoding='utf-8'))
    boundary=gpd.read_file(data/'preserve_boundary.geojson').to_crs(26914)
    roi=union_all(boundary.geometry)
    ways=gpd.read_file(out/'osm_access_lines.geojson').to_crs(26914)
    paths=ways.loc[ways.highway.isin(['path','footway','track'])].copy()
    foot_allowed=paths.foot.isin(['yes','designated','permissive'])
    paths['restricted_or_uncertain']=paths.foot.isin(['no','private']) | (paths.access.isin(['no','private','customers']) & ~foot_allowed)
    paths['geometry_source']='OpenStreetMap; not DORBA linework'
    paths.geometry=paths.geometry.intersection(roi)
    paths=paths.loc[~paths.geometry.is_empty].copy()
    paths['mapped_length_m']=paths.length
    paths.to_crs(4326).to_file(out/'existing_mapped_paths.geojson',driver='GeoJSON')
    with rasterio.open(out/'trail_placement_screen_10m.tif') as src:
        values=src.read(1);transform=src.transform
    regions={int(v):[] for v in [1,2,3,4,5]}
    for g,v in shapes(values,mask=values!=255,transform=transform):regions[int(v)].append(shape(g))
    regions={v:union_all(polygons) for v,polygons in regions.items()}
    summary=[]
    for label,group in [('all_mapped_paths_tracks',paths),('without_restrictive_tags_or_with_foot_permission',paths.loc[~paths.restricted_or_uncertain])]:
        line=union_all(group.geometry);length=line.length
        row={'subset':label,'mapped_length_m':length,'mapped_length_miles':length/1609.344,
            'source':'OSM geometry, not the DORBA total network'}
        for v,name in [(1,'priority'),(2,'conditional'),(3,'mapped_water'),(4,'steep'),(5,'drainage_buffer')]:
            row[name+'_length_m']=line.intersection(regions[v]).length
            row[name+'_pct']=100*row[name+'_length_m']/length if length else 0
        summary.append(row)
    pd.DataFrame(summary).to_csv(out/'existing_mapped_path_screening_summary.csv',index=False)
    points=gpd.read_file(out/'dorba_reference_points.geojson').to_crs(26914)
    routes=gpd.read_file(out/'candidate_alignments.geojson').to_crs(26914)
    fig,ax=plt.subplots(figsize=(13,8))
    import numpy as np
    extent=[transform.c,transform.c+values.shape[1]*10,transform.f-values.shape[0]*10,transform.f]
    ax.imshow(np.ma.masked_where(values==255,values-1),extent=extent,
        cmap=ListedColormap(['#9ad4a6','#ffe0a1','#79b3df','#555555','#a0d7df']),vmin=-.5,vmax=4.5,interpolation='nearest')
    boundary.boundary.plot(ax=ax,color='#353535',linewidth=.8)
    for restricted,color,style in [(False,'#24465f','-'),(True,'#888888','--')]:
        group=paths.loc[paths.restricted_or_uncertain.eq(restricted)]
        if len(group):group.plot(ax=ax,color='white',linewidth=3,zorder=3)
        if len(group):group.plot(ax=ax,color=color,linewidth=1.4,linestyle=style,zorder=4)
    short=routes.loc[routes.scenario.eq('entrance_side_priority_segment')]
    short.plot(ax=ax,color='#9b176c',linewidth=2.5,zorder=5)
    p=points.loc[points.reference.eq('Trailhead access')].geometry.iloc[0]
    ax.scatter(p.x,p.y,color='#c0392b',marker='*',s=170,zorder=6)
    ax.annotate('Reported trailhead',xy=(p.x,p.y),xytext=(55,-48),textcoords='offset points',
        arrowprops={'arrowstyle':'-','color':'#555555'},fontsize=10,zorder=7)
    named=paths.loc[paths.name.notna()]
    if len(named):
        longest=named.loc[named.length.idxmax()];center=longest.geometry.interpolate(.5,normalized=True)
        ax.annotate(longest['name'],(center.x,center.y),xytext=(8,10),textcoords='offset points',fontsize=9,
            bbox={'facecolor':'white','alpha':.85,'edgecolor':'none'},zorder=8)
    b=boundary.total_bounds
    ax.set_xlim(b[0]-160,b[2]+160);ax.set_ylim(b[1]-180,b[3]+180)
    ax.set(title='Existing trail context and opportunities for improvement',xlabel='UTM easting (m)',ylabel='UTM northing (m)')
    ax.ticklabel_format(style='plain',useOffset=False)
    handles=[Patch(facecolor='#9ad4a6',label='Priority investigation areas'),Patch(facecolor='#ffe0a1',label='Conditional areas'),
        Patch(facecolor='#a0d7df',label='Parsons Slough: 20 m screening buffer'),
        Line2D([0],[0],color='#24465f',lw=1.7,label='Existing mapped paths / tracks (OSM)'),
        Line2D([0],[0],color='#888888',ls='--',label='OSM restrictive access tags'),
        Line2D([0],[0],color='#9b176c',lw=2.5,label='Illustrative priority-area connection'),
        Line2D([0],[0],color='#c0392b',marker='*',ls='',markersize=10,label='Trailforks trailhead reference')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.12),ncol=2,fontsize=9)
    fig.text(.055,.065,'DORBA-associated Trailforks listing: Closed, report dated Oct 4, 2026; checked Dec 6, 2026. No newer operational status confirmed.\n'
        f'Dallas County describes nine miles of soft-surface trails in a 637-acre preserve. Project footprint: {int(boundary.parcel_count.iloc[0])} parcels, {roi.area/4046.8564224:.1f} acres.',fontsize=9)
    fig.text(.055,.022,'Line geometry: OpenStreetMap contributors (ODbL), not a downloaded DORBA/Trailforks network. Paths may be incomplete; access is unverified.\n'
        'Green is a preliminary environmental screen, not flood-free land or construction approval. Map supports maintenance, rerouting and connection review.',fontsize=8.5,color='#444444')
    fig.tight_layout(rect=(0,.29,1,.97))
    fig.savefig(out/'existing_trails_and_opportunities.png',dpi=180,facecolor='white');plt.close(fig)
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
    return out
