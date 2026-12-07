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
    colors=['#77619c','#d7a35d','#78aeb4','#9bc888','#e2b0ba','#619ccc','#aaca71','#b4997a','#aaa5a0']
    color_by_key={key:colors[i%len(colors)] for i,key in enumerate(units.mukey)}
    for key in units.loc[units.muname.eq('Water'),'mukey']:color_by_key[key]='#4c9bd3'
    unit_handles=[]
    for row in units.itertuples():
        acreage=f'{row.area_acres:.1f}' if row.area_acres>=.05 else f'{row.area_acres:.3f}'
        percent=f'{row.parcel_pct:.1f}' if row.parcel_pct>=.05 else f'{row.parcel_pct:.3f}'
        name=f'{row.MUSYM}: {row.muname} ({acreage} ac; {percent}%)'
        unit_handles.append(Patch(facecolor=color_by_key[row.mukey],label=textwrap.fill(name,66)))

    def draw_units(ax):
        units.plot(ax=ax,color=units.mukey.map(color_by_key),edgecolor='white',linewidth=.4)
        map_frame(ax,boundary,drainage);ax.set_title('Soil map units',fontsize=13)
        for row in units.loc[units.area_acres>=10].itertuples():
            # Label the largest part, avoiding labels floating between disconnected parcels.
            geom=row.geometry
            if geom.geom_type=='MultiPolygon':geom=max(geom.geoms,key=lambda p:p.area)
            p=geom.representative_point()
            ax.text(p.x,p.y,str(row.MUSYM),fontsize=9,ha='center',va='center',weight='bold',
                bbox={'facecolor':'white','edgecolor':'none','alpha':.8,'pad':1.5},zorder=5)

    def draw_hydric(ax,fig):
        land=units.loc[~units.water_or_misc]
        land.plot(ax=ax,column='hydric_pct',cmap='YlGnBu',vmin=0,vmax=100,
            edgecolor='white',linewidth=.4,missing_kwds={'color':'#bdbdbd','hatch':'///'})
        misc=units.loc[units.water_or_misc]
        for name,color in [('Water','#4c9bd3'),('Pits and Dumps','#888888')]:
            part=misc.loc[misc.muname.eq(name)]
            if len(part):part.plot(ax=ax,color=color,edgecolor='white',linewidth=.3)
        map_frame(ax,boundary,drainage);ax.set_title('Hydric component share by map unit',fontsize=13)
        cb=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,100),cmap='YlGnBu'),ax=ax,
            orientation='horizontal',fraction=.045,pad=.12,shrink=.8)
        cb.set_label('Reported map-unit hydric component share (%)',fontsize=9)
        cb.set_ticks([0,25,50,75,100])
        ax.legend(handles=[Patch(facecolor='#4c9bd3',label='Water map unit'),Patch(facecolor='#888888',label='Miscellaneous land')],
            loc='center left',bbox_to_anchor=(.22,.26),fontsize=8,framealpha=.95)

    fig,axes=plt.subplots(1,2,figsize=(16,10))
    draw_units(axes[0]);draw_hydric(axes[1],fig)
    axes[0].legend(handles=unit_handles,loc='upper left',bbox_to_anchor=(-.02,-.19),fontsize=8,frameon=False)
    fig.suptitle('Goat Island Preserve selected parcels | SSURGO soils',fontsize=17,y=.97)
    fig.text(.54,.225,'Reading the map',fontsize=11,weight='bold')
    fig.text(.54,.20,'The large frequently flooded Trinity clay unit has a reported\n96% hydric component share. Other units differ in soil and\nflooding characteristics, providing useful screening context.',fontsize=10,va='top',linespacing=1.5)
    fig.text(.54,.11,'Hydric share describes map-unit composition; it does not\nlocate wet patches within the polygon or measure today’s\nground wetness. A low value does not establish trail suitability.',fontsize=9,va='top',linespacing=1.4,color='#444444')
    fig.text(.05,.025,'Source: USDA NRCS SSURGO, local survey polygons. Selected footprint: '
        f'{roi.area/ACRE:.1f} acres, {parcel_count} parcels.\nDashed blue line: USGS mapped Parsons Slough centerline, not surveyed channel banks. Soil maps retain survey-unit support.',fontsize=9,color='#444444')
    fig.subplots_adjust(left=.07,right=.97,top=.90,bottom=.36,wspace=.20)
    fig.savefig(out/'soils_overview.png',dpi=180,facecolor='white');plt.close(fig)

    fig,ax=plt.subplots(figsize=(12,10));draw_units(ax)
    ax.set_title('Goat Island selected parcels | soil map units',fontsize=16)
    fig.legend(handles=unit_handles,loc='lower center',bbox_to_anchor=(.5,.055),ncol=2,fontsize=8.5,frameon=False)
    fig.text(.06,.022,f'USDA NRCS SSURGO polygons, clipped to {parcel_count} selected parcels. Dashed blue line: USGS Parsons Slough centerline.\nThe full recorded parcel includes water/slough portions; no land is trimmed from the parcel based on trail suitability.',fontsize=9)
    fig.subplots_adjust(left=.10,right=.96,top=.92,bottom=.35)
    fig.savefig(out/'soil_map_units.png',dpi=180,facecolor='white');plt.close(fig)

    fig,ax=plt.subplots(figsize=(12,8));draw_hydric(ax,fig)
    ax.set_title('Goat Island selected parcels | hydric soil component share',fontsize=15)
    fig.text(.07,.025,'USDA NRCS SSURGO. Percentage describes map-unit components, not precisely located wet-soil patches or current wetness.',fontsize=9)
    fig.subplots_adjust(left=.10,right=.95,top=.91,bottom=.14)
    fig.savefig(out/'soil_hydric_components.png',dpi=180,facecolor='white');plt.close(fig)

    categories={
        'drainage_class':('Dominant drainage class',{'Well drained':'#d9b567','Moderately well drained':'#79a9c5','Not rated / missing':'#bcbcbc'}),
        'soil_flood_frequency':('Soil flooding frequency',{'None':'#ead8ae','Rare':'#c1d9e5','Occasional':'#80afca','Frequent':'#41699c','Not rated / missing':'#bcbcbc'})}
    fig,axes=plt.subplots(1,2,figsize=(16,8))
    for ax,(field,(title,palette)) in zip(axes,categories.items()):
        values=units[field].fillna('Not rated / missing')
        units.plot(ax=ax,color=values.map(palette).fillna('#bcbcbc'),edgecolor='white',linewidth=.4)
        map_frame(ax,boundary,drainage);ax.set_title(title,fontsize=13)
        present=[x for x in palette if x in set(values)]
        ax.legend(handles=[Patch(facecolor=palette[x],label=x) for x in present],loc='upper left',bbox_to_anchor=(0,-.15),fontsize=9,frameon=False)
    fig.suptitle('Goat Island soils | drainage and flooding context',fontsize=17,y=.96)
    fig.text(.06,.025,'USDA NRCS SSURGO dominant map-unit ratings. Soil flooding frequency is distinct from FEMA flood zones.\nThese are broad survey interpretations, not flood depth, current trail conditions, or a drainage engineering assessment.',fontsize=9)
    fig.subplots_adjust(left=.07,right=.97,top=.88,bottom=.29,wspace=.22)
    fig.savefig(out/'soil_drainage_flooding.png',dpi=180,facecolor='white');plt.close(fig)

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
