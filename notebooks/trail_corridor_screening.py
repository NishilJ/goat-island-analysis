"""Preliminary trail-routing opportunities from existing site data, not design approval."""
from pathlib import Path
from datetime import datetime,timezone
import json
import heapq
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import from_bounds,Window
from rasterio.features import geometry_mask,rasterize
from rasterio.warp import reproject
from rasterio.enums import Resampling
from scipy.ndimage import uniform_filter,distance_transform_edt,label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components,dijkstra
from shapely import union_all
from shapely.geometry import Point,LineString

CRS='EPSG:26914'
ACRE=4046.8564224
PROFILES={
    'wet_ground_avoidance':{'soil':.30,'floodway':.20,'slope':.20,'low_position':.20,'water_edge':.10},
    'terrain_emphasis':{'soil':.15,'floodway':.10,'slope':.35,'low_position':.30,'water_edge':.10},
}

def run(root):
    root=Path(root).resolve()
    data=root/'goat_island_outputs'
    out=data/'trail_screening'
    out.mkdir(exist_ok=True)
    boundary=gpd.read_file(data/'preserve_boundary.geojson').to_crs(CRS)
    roi=union_all(boundary.geometry)
    terrain=data/'terrain/terrain_one_mile_10m.tif'
    with rasterio.open(terrain) as src:
        b=roi.buffer(450).bounds
        w=from_bounds(*b,transform=src.transform)
        window=Window(np.floor(w.col_off),np.floor(w.row_off),np.ceil(w.width)+2,np.ceil(w.height)+2)
        array=src.read(window=window,boundless=True,fill_value=-9999)
        transform=src.window_transform(window)
        profile=src.profile.copy()
    elevation,slope_degrees=array
    shape=elevation.shape
    inside=geometry_mask([roi.__geo_interface__],out_shape=shape,transform=transform,invert=True)
    terrain_valid=np.isfinite(elevation)&(elevation!=-9999)&np.isfinite(slope_degrees)&(slope_degrees!=-9999)
    slope_pct=np.tan(np.deg2rad(slope_degrees))*100
    smoothed=uniform_filter(np.where(terrain_valid,elevation,0).astype(float),size=41)/np.maximum(uniform_filter(terrain_valid.astype(float),size=41),1e-8)
    relative=elevation-smoothed
    soil=gpd.read_file(data/'ml_land_cover_v2/soils/goat_soils.gpkg',layer='soil_units').to_crs(CRS)
    hydric=rasterize([(g,float(v)) for g,v in zip(soil.geometry,soil.hydric_pct) if np.isfinite(v)],out_shape=shape,transform=transform,fill=np.nan,dtype='float32')
    floodways=gpd.read_file(data/'flooding/mapped_floodways.geojson').to_crs(CRS)
    floodway=rasterize([(g,1) for g in floodways.geometry],out_shape=shape,transform=transform,fill=0,dtype='uint8').astype(bool)
    land=np.full(shape,255,dtype='uint8')
    with rasterio.open(data/'land_cover/land_cover_2024.tif') as src:
        reproject(src.read(1),land,src_transform=src.transform,src_crs=src.crs,src_nodata=src.nodata,
            dst_transform=transform,dst_crs=CRS,dst_nodata=255,resampling=Resampling.nearest)
    water=land==11
    hydro_dir=data/'hydrography'
    drainage=np.zeros(shape,dtype=bool)
    if (hydro_dir/'mapped_open_water.geojson').exists():
        hydro_water=gpd.read_file(hydro_dir/'mapped_open_water.geojson').to_crs(CRS)
        water|=rasterize([(g,1) for g in hydro_water.geometry],out_shape=shape,transform=transform,fill=0,dtype='uint8',all_touched=True).astype(bool)
    if (hydro_dir/'parsons_slough_screening_buffer_20m.geojson').exists():
        channels=gpd.read_file(hydro_dir/'parsons_slough_screening_buffer_20m.geojson').to_crs(CRS)
        drainage=rasterize([(g,1) for g in channels.geometry],out_shape=shape,transform=transform,fill=0,dtype='uint8',all_touched=True).astype(bool)
    water_distance=distance_transform_edt(~water,sampling=10)
    blocked_water=inside&water
    blocked_drainage=inside&drainage&~water
    blocked_steep=inside&(slope_pct>30)
    eligible=inside&terrain_valid&~water&~drainage&~blocked_steep
    missing_soil=inside&~np.isfinite(hydric)
    components={
        'soil':np.where(np.isfinite(hydric),hydric/100,.5),
        'floodway':floodway.astype(float),
        'slope':np.clip(slope_pct/15,0,1),
        'low_position':np.clip((2-relative)/4,0,1),
        'water_edge':np.clip((30-water_distance)/30,0,1),
    }
    ways_path=out/'osm_access_lines.geojson'
    ways=gpd.read_file(ways_path).to_crs(CRS) if ways_path.exists() else gpd.GeoDataFrame(geometry=[],crs=CRS)
    if len(ways):
        walking=ways.highway.isin(['track','path','footway'])
        restricted=ways.access.isin(['private','no']) | ways.foot.isin(['private','no'])
        permissive=ways.foot.isin(['yes','designated','permissive'])
        reusable=ways.loc[walking&(~restricted|permissive)]
    else:reusable=ways
    near_existing=rasterize([(g.buffer(15),1) for g in reusable.geometry],out_shape=shape,transform=transform,fill=0,dtype='uint8').astype(bool) if len(reusable) else np.zeros(shape,dtype=bool)
    scores={name:sum(weight*components[field] for field,weight in weights.items()) for name,weights in PROFILES.items()}
    costs={name:(1+9*score)*np.where(near_existing,.8,1) for name,score in scores.items()}
    base_profile={**profile,'height':shape[0],'width':shape[1],'transform':transform,'count':1,'dtype':'float32','nodata':-9999,'compress':'deflate'}
    for name,values in scores.items():
        with rasterio.open(out/f'{name}_relative_cost_10m.tif','w',**base_profile) as dst:dst.write(np.where(inside,values,-9999).astype('float32'),1)
    with rasterio.open(out/'trail_screening_components_10m.tif','w',**{**base_profile,'count':8}) as dst:
        for i,(name,values) in enumerate([('elevation_m',elevation),('slope_percent',slope_pct),('relative_elevation_410m_m',relative),('hydric_mapunit_pct',hydric),('floodway',floodway),('mapped_water',water),('eligible',eligible),('parsons_slough_screening_buffer_20m',drainage)],1):
            dst.write(np.where(inside,values,-9999).astype('float32'),i)
            dst.set_band_description(i,name)
    pd.DataFrame([{'scenario':name,'component':field,'weight':weight} for name,weights in PROFILES.items() for field,weight in weights.items()]).to_csv(out/'screening_weights.csv',index=False)
    # Graphs connect cell centers. Directional trail-grade penalties are distinct from hillslope slope.
    index=np.full(shape,-1,dtype='int32')
    index[eligible]=np.arange(eligible.sum())
    rr,cc=np.nonzero(eligible)
    edge_rows,edge_cols,edge_length,edge_grade,edge_nodes_a,edge_nodes_b=[],[],[],[],[],[]
    for dr,dc in [(0,1),(1,0),(1,1),(1,-1)]:
        r1,r2=max(0,-dr),min(shape[0],shape[0]-dr)
        c1,c2=max(0,-dc),min(shape[1],shape[1]-dc)
        ra,ca=np.indices((r2-r1,c2-c1));ra+=r1;ca+=c1
        rb,cb=ra+dr,ca+dc
        allowed=eligible[ra,ca]&eligible[rb,cb]
        if dr and dc:allowed&=eligible[ra,cb]&eligible[rb,ca]  # No corner-cutting across excluded cells.
        distance=10*np.hypot(dr,dc)
        grade=np.abs(elevation[rb,cb]-elevation[ra,ca])/distance
        allowed&=grade<=.20
        a=index[ra[allowed],ca[allowed]];b=index[rb[allowed],cb[allowed]]
        edge_nodes_a.append(a);edge_nodes_b.append(b)
        edge_rows.append(ra[allowed]);edge_cols.append(ca[allowed])
        edge_length.append(np.full(len(a),distance));edge_grade.append(grade[allowed])
    a=np.concatenate(edge_nodes_a);b=np.concatenate(edge_nodes_b)
    length=np.concatenate(edge_length);grade=np.concatenate(edge_grade)
    adjacency=coo_matrix((np.ones(2*len(a)),(np.r_[a,b],np.r_[b,a])),shape=(len(rr),len(rr))).tocsr()
    n_components,component=connected_components(adjacency,directed=False)
    sizes=np.bincount(component)
    largest=int(sizes.argmax())
    x,y=rasterio.transform.xy(transform,rr,cc)
    x,y=np.asarray(x),np.asarray(y)
    geocode=json.loads((out/'entrance_geocode.json').read_text())
    candidate=geocode['response']['candidates'][0]
    if candidate['score']<90:raise ValueError('Entrance-address geocode is uncertain')
    location=candidate['location']
    address=gpd.GeoSeries([Point(location['x'],location['y'])],crs=4326).to_crs(CRS).iloc[0]
    # Prefer the reported trailhead over a street-address geocode when available.
    context_path=out/'dorba_reference.json'
    context=json.loads(context_path.read_text(encoding='utf-8')) if context_path.exists() else None
    entrance=(gpd.GeoSeries([Point(*context['trailhead_lon_lat'])],crs=4326).to_crs(CRS).iloc[0]
              if context else address)
    core=np.flatnonzero(component==largest)
    start=int(core[np.argmin((x[core]-entrance.x)**2+(y[core]-entrance.y)**2)])
    interior_distance=distance_transform_edt(eligible,sampling=10)[rr,cc]
    candidates=core[interior_distance[core]>=20]
    if not len(candidates):candidates=core
    end=int(candidates[np.argmax((x[candidates]-x[start])**2+(y[candidates]-y[start])**2)])
    route_records=[]
    for name,cost in costs.items():
        values=cost[rr,cc]
        weights=(values[a]+values[b])/2*length*(1+2*(np.maximum(grade-.08,0)/.12)**2)
        graph=coo_matrix((np.r_[weights,weights],(np.r_[a,b],np.r_[b,a])),shape=adjacency.shape).tocsr()
        distances,predecessors=dijkstra(graph,directed=False,indices=start,return_predecessors=True)
        if not np.isfinite(distances[end]):raise RuntimeError('Endpoint is not connected')
        path=[end]
        while path[-1]!=start:
            previous=int(predecessors[path[-1]])
            if previous<0:raise RuntimeError('Broken path reconstruction')
            path.append(previous)
        path=np.asarray(path[::-1])
        line=LineString(np.c_[x[path],y[path]])
        route_rows,route_cols=rr[path],cc[path]
        segment_lengths=np.hypot(np.diff(x[path]),np.diff(y[path]))
        segment_grades=np.abs(np.diff(elevation[route_rows,route_cols]))/segment_lengths*100
        # Continuous line intersection provides exposure lengths, not counts of adjacent pixels.
        fw=union_all(floodways.geometry)
        hydric_high=union_all(soil.loc[soil.hydric_pct>=50].geometry)
        record={'scenario':name,'length_m':line.length,'length_miles':line.length/1609.344,
            'mapped_floodway_pct':100*line.intersection(fw).length/line.length,
            'high_hydric_mapunit_pct':100*line.intersection(hydric_high).length/line.length,
            'mean_hillslope_pct':float(slope_pct[route_rows,route_cols].mean()),
            'max_dem_edge_grade_pct':float(segment_grades.max()),
            'edge_length_over_8pct_grade_m':float(segment_lengths[segment_grades>8].sum()),
            'near_unrestricted_mapped_path_pct':100*float(near_existing[route_rows,route_cols].mean()),'geometry':line}
        route_records.append(record)
    priority=eligible&~floodway&(hydric<50)&(slope_pct<=8)&(water_distance>=20)
    priority_controls=[]
    if priority.any():
        node_priority=priority[rr,cc]
        keep=node_priority[a]&node_priority[b]
        priority_graph=coo_matrix((np.r_[length[keep],length[keep]],(np.r_[a[keep],b[keep]],np.r_[b[keep],a[keep]])),shape=adjacency.shape).tocsr()
        _,groups=connected_components(priority_graph,directed=False)
        group_counts=np.bincount(groups[node_priority],minlength=groups.max()+1)
        large_groups=np.flatnonzero(group_counts>=40)
        if len(large_groups):
            selected_group=min(large_groups,key=lambda group:np.min((x[(groups==group)&node_priority]-entrance.x)**2+(y[(groups==group)&node_priority]-entrance.y)**2))
            nodes=np.flatnonzero((groups==selected_group)&node_priority)
            p=int(nodes[np.argmin((x[nodes]-entrance.x)**2+(y[nodes]-entrance.y)**2)])
            q=int(nodes[np.argmax((x[nodes]-x[p])**2+(y[nodes]-y[p])**2)])
            _,previous=dijkstra(priority_graph,directed=False,indices=p,return_predecessors=True)
            path=[q]
            while path[-1]!=p:
                if previous[path[-1]]<0:raise RuntimeError('Priority patch is disconnected')
                path.append(int(previous[path[-1]]))
            path=np.asarray(path[::-1])
            line=LineString(np.c_[x[path],y[path]])
            pr,pc=rr[path],cc[path]
            segment_lengths=np.hypot(np.diff(x[path]),np.diff(y[path]))
            grades=np.abs(np.diff(elevation[pr,pc]))/segment_lengths*100
            route_records.append({'scenario':'entrance_side_priority_segment','length_m':line.length,'length_miles':line.length/1609.344,
                'mapped_floodway_pct':100*line.intersection(union_all(floodways.geometry)).length/line.length,
                'high_hydric_mapunit_pct':100*line.intersection(union_all(soil.loc[soil.hydric_pct>=50].geometry)).length/line.length,
                'mean_hillslope_pct':float(slope_pct[pr,pc].mean()),'max_dem_edge_grade_pct':float(grades.max()),
                'edge_length_over_8pct_grade_m':float(segment_lengths[grades>8].sum()),
                'near_unrestricted_mapped_path_pct':100*float(near_existing[pr,pc].mean()),'geometry':line})
            priority_controls=[Point(x[p],y[p]),Point(x[q],y[q])]
    routes=gpd.GeoDataFrame(route_records,crs=CRS)
    routes.to_crs(4326).to_file(out/'candidate_alignments.geojson',driver='GeoJSON')
    routes.drop(columns='geometry').to_csv(out/'candidate_route_summary.csv',index=False)
    bands=routes[['scenario','geometry']].copy()
    bands.geometry=bands.geometry.buffer(25).intersection(roi)
    bands.to_crs(4326).to_file(out/'investigation_corridors_50m.geojson',driver='GeoJSON')
    controls=gpd.GeoDataFrame({'point':['reported_trailhead' if context else 'county_address_geocode','A_study_connection','B_far_end_study_connection'],
        'meaning':['Trailforks trailhead reference; not surveyed' if context else 'Address location; verify actual gate','Closest eligible point in largest connected analysis component','Analytical far-end connection, not a confirmed amenity']},
        geometry=[entrance,Point(x[start],y[start]),Point(x[end],y[end])],crs=CRS)
    if priority_controls:
        extra=gpd.GeoDataFrame({'point':['P_priority_segment_start','Q_priority_segment_end'],
            'meaning':['Analytical starter connection; access unverified','Farther point within the same priority-screen patch']},geometry=priority_controls,crs=CRS)
        controls=pd.concat([controls,extra],ignore_index=True)
    controls.to_crs(4326).to_file(out/'control_points.geojson',driver='GeoJSON')
    summary={'selected_parcel_acres':roi.area/ACRE,'parcel_count':int(boundary.parcel_count.iloc[0]) if 'parcel_count' in boundary else 7,'grid_m':10,'eligible_acres':eligible.sum()*100/ACRE,
        'mapped_water_excluded_acres':blocked_water.sum()*100/ACRE,'steep_ground_excluded_acres':blocked_steep.sum()*100/ACRE,
        'additional_drainage_buffer_excluded_acres':blocked_drainage.sum()*100/ACRE,
        'drainage_policy':'Full parcels retained; NLCD/NHD mapped open water excluded from routing. Parsons Slough has a provisional 20 m centerline screening buffer, not a legal setback or surveyed channel width.',
        'missing_terrain_acres':int((inside&~terrain_valid).sum())*100/ACRE,'missing_soil_acres':int(missing_soil.sum())*100/ACRE,
        'floodway_fraction_of_parcels_pct':100*roi.intersection(union_all(floodways.geometry)).area/roi.area,
        'connected_eligible_components':int(n_components),'largest_connected_eligible_acres':sizes[largest]*100/ACRE,
        'priority_screen_acres':int(priority.sum())*100/ACRE,
        'priority_screen':'Outside mapped floodway, hydric component percentage <50, hillslope <=8%, at least 20 m from mapped water; still not flood-free or construction approved.',
        'entrance_geocode_inside_selected_parcels':bool(roi.covers(address)),
        'entrance_geocode_distance_to_selected_boundary_m':roi.distance(address),
        'entrance_reference':'Trailforks reported trailhead' if context else 'County address geocode',
        'entrance_reference_distance_to_selected_boundary_m':roi.distance(entrance),
        'entrance_reference_to_control_A_straight_line_m':entrance.distance(Point(x[start],y[start])),
        'endpoints':'Analytical study connections A/B. Reference entrance is snapped to eligible study land; the off-parcel gap is not routed.',
        'dorba_context':context,
        'hard_screen':'Inside selected parcels, valid terrain, outside NLCD/NHD open water and provisional 20 m Parsons Slough centerline buffer, ground slope <=30%; graph edges <=20% DEM-derived grade. Diagonal corner-cutting prohibited.',
        'relative_cost':'Fixed 0-1 component scores; provisional weights. Lower cost is relative preference, not approval or safety probability.',
        'existing_path_preference':'20% cost reduction within 15 m of mapped path/footway/track without restrictive access, or with explicit foot permission; all access still unverified.',
        'corridor_width':'50 m investigation bands, not trail tread widths.',
        'sources':{'terrain':str(terrain),'land_cover_year':2024,'floodways':str(data/'flooding/mapped_floodways.geojson'),'soils':str(data/'ml_land_cover_v2/soils/goat_soils.gpkg'),
            'county':'https://www.dallascounty.org/departments/plandev/openspaces/locations/10-goat-island.php',
            'hydrography':str(hydro_dir/'manifest.json')},
        'not_used':'ML forest-versus-woody-wetland labels do not control routing.',
        'limitations':['Preliminary routing demonstration, not final trail alignment, drainage design, accessibility compliance, land access authorization or flood-depth assessment.',
            'Most of the site is flood-prone; a route through lower relative cost remains subject to flood exposure.',
            '10 m ground slopes and DEM-derived edge grades do not establish final tread grades.',
            'Soils and NLCD retain coarse/map-unit support; mapped water and ground conditions require field checks.',
            'No rare-species, archaeological, utilities or surveyed gate data were available.']}
    (out/'manifest.json').write_text(json.dumps(summary,indent=2,default=str),encoding='utf-8')
    make_maps(out,boundary,ways,reusable,floodways,controls,routes,elevation,scores,eligible,blocked_water|blocked_drainage,blocked_steep,transform)
    make_priority_map(out,boundary,reusable,controls,routes,eligible,priority,blocked_water,blocked_steep,transform,blocked_drainage)
    print(routes.drop(columns='geometry').to_string(index=False),flush=True)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['sources','limitations']},indent=2),flush=True)
    return out

def make_maps(out,boundary,ways,reusable,floodways,controls,routes,elevation,scores,eligible,water,steep,transform):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap,BoundaryNorm
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from rasterio.plot import plotting_extent
    shape=elevation.shape
    extent=[transform.c,transform.c+shape[1]*10,transform.f-shape[0]*10,transform.f]
    colors={'wet_ground_avoidance':'#d95f02','terrain_emphasis':'#7b3294'}
    fig,axes=plt.subplots(1,2,figsize=(17,8))
    for ax,(name,score) in zip(axes,scores.items()):
        array=np.where(eligible,score,np.nan)
        image=ax.imshow(array,extent=extent,cmap='RdYlGn_r',vmin=0,vmax=1,interpolation='nearest')
        if len(ways):ways.plot(ax=ax,color='#b6b6b6',linewidth=.5,alpha=.65,zorder=2)
        boundary.boundary.plot(ax=ax,color='#444444',linewidth=.8,zorder=3)
        floodways.clip(boundary).boundary.plot(ax=ax,color='#5a7c96',linewidth=.8,linestyle=':',zorder=4)
        ax.imshow(np.ma.masked_where(~water,water),extent=extent,cmap=ListedColormap(['#4f91cb']),vmin=0,vmax=1,zorder=4)
        ax.imshow(np.ma.masked_where(~steep,steep),extent=extent,cmap=ListedColormap(['#303030']),vmin=0,vmax=1,zorder=4)
        selected=routes.loc[routes.scenario.eq(name)]
        selected.plot(ax=ax,color='white',linewidth=4,zorder=5)
        selected.plot(ax=ax,color=colors[name],linewidth=2,zorder=6)
        for row in controls.loc[controls.point.isin(['reported_trailhead','county_address_geocode','A_study_connection','B_far_end_study_connection'])].itertuples():
            letter={'reported_trailhead':'T','county_address_geocode':'E','A_study_connection':'A','B_far_end_study_connection':'B'}[row.point]
            ax.scatter(row.geometry.x,row.geometry.y,color='black',s=25,zorder=7)
            ax.annotate(letter,(row.geometry.x,row.geometry.y),xytext=(5,5),textcoords='offset points',fontsize=11,weight='bold',zorder=8)
        gate=controls.iloc[0].geometry;entry=controls.iloc[1].geometry
        ax.plot([gate.x,entry.x],[gate.y,entry.y],color='#666666',linestyle='--',linewidth=1,zorder=5)
        b=boundary.total_bounds
        ax.set_xlim(b[0]-180,b[2]+180);ax.set_ylim(min(b[1],gate.y)-180,max(b[3],gate.y)+180)
        ax.set(title={'wet_ground_avoidance':'Concept 1: emphasize wet-ground avoidance','terrain_emphasis':'Concept 2: emphasize gentler, higher ground'}[name],xlabel='UTM easting (m)',ylabel='UTM northing (m)')
        ax.ticklabel_format(useOffset=False,style='plain')
        ax.tick_params(axis='x',labelrotation=25)
    color_axis=fig.add_axes([.915,.30,.018,.52])
    fig.colorbar(image,cax=color_axis,label='Relative routing cost (lower is preferred; not a safety rating)')
    fig.suptitle('Goat Island selected parcels · preliminary trail investigation corridors',fontsize=17,y=.97)
    handles=[Line2D([0],[0],color=colors['wet_ground_avoidance'],lw=2,label='Wet-ground concept'),Line2D([0],[0],color=colors['terrain_emphasis'],lw=2,label='Terrain concept'),
        Line2D([0],[0],color='#b6b6b6',lw=1,label='Mapped roads/tracks: access unverified'),Patch(facecolor='#4f91cb',label='Mapped water / drainage buffer: excluded'),Patch(facecolor='#303030',label='Steep ground: excluded')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.075),ncol=3,fontsize=9)
    fig.text(.04,.025,'A–B are analytical study connections. T is the reported trailhead (E if only an address geocode is available); dashed link is not routed.\n'
        'Both concepts remain flood-exposed. These are field-investigation corridors, not construction-ready trails.',fontsize=10,color='#444444')
    fig.subplots_adjust(left=.06,right=.88,top=.87,bottom=.23,wspace=.24)
    fig.savefig(out/'trail_corridor_concepts.png',dpi=180,facecolor='white')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,7))
    score=scores['wet_ground_avoidance']
    classes=np.full(shape,np.nan)
    cuts=np.quantile(score[eligible],[1/3,2/3])
    classes[eligible]=np.digitize(score[eligible],cuts)
    cmap=ListedColormap(['#66bd63','#fee08b','#d73027'])
    ax.imshow(np.ma.masked_invalid(classes),extent=extent,cmap=cmap,vmin=-.5,vmax=2.5,interpolation='nearest')
    boundary.boundary.plot(ax=ax,color='#333333',linewidth=.8)
    if len(reusable):reusable.plot(ax=ax,color='#333333',linewidth=.8)
    routes.plot(ax=ax,color='#613c86',linewidth=1.8)
    b=boundary.total_bounds;ax.set_xlim(b[0]-150,b[2]+150);ax.set_ylim(b[1]-150,b[3]+150)
    ax.set(title='Where to investigate first: relative trail-routing preference',xlabel='UTM easting (m)',ylabel='UTM northing (m)')
    ax.ticklabel_format(useOffset=False,style='plain')
    fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(cmap.colors,['Lower relative cost','Middle relative cost','Higher relative cost'])],loc='lower center',ncol=3)
    fig.text(.035,.045,'Classes are relative thirds of eligible land; green does not mean flood-free or approved. Purple lines show two conceptual connections.\n'
        'Mapped water and very steep ground are omitted. Existing mapped paths are context, with access unverified.',fontsize=9)
    fig.tight_layout(rect=(0,.12,1,.94))
    fig.savefig(out/'trail_opportunity_zones.png',dpi=180,facecolor='white')
    plt.close(fig)

def make_priority_map(out,boundary,reusable,controls,routes,eligible,priority,water,steep,transform,drainage):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    from rasterio.features import shapes
    from shapely.geometry import shape as geometry_shape
    values=np.full(eligible.shape,255,dtype='uint8')
    values[eligible]=2
    values[priority]=1
    values[water]=3
    values[drainage]=5
    values[steep]=4
    with rasterio.open(out/'trail_placement_screen_10m.tif','w',driver='GTiff',count=1,dtype='uint8',
        height=values.shape[0],width=values.shape[1],transform=transform,crs=CRS,nodata=255,compress='deflate') as dst:dst.write(values,1)
    polygons=[geometry_shape(g) for g,v in shapes(priority.astype('uint8'),mask=priority,transform=transform) if v==1]
    polygons=[g for g in polygons if g.area>=ACRE]
    if polygons:
        patches=gpd.GeoDataFrame({'patch_id':range(1,len(polygons)+1),'area_acres':[g.area/ACRE for g in polygons]},geometry=polygons,crs=CRS)
        entrance=controls.iloc[0].geometry
        patches['straight_distance_to_entrance_reference_m']=patches.distance(entrance)
        patches.to_crs(4326).to_file(out/'priority_investigation_areas.geojson',driver='GeoJSON')
        patches.drop(columns='geometry').to_csv(out/'priority_patch_summary.csv',index=False)
    extent=[transform.c,transform.c+values.shape[1]*10,transform.f-values.shape[0]*10,transform.f]
    palette=ListedColormap(['#62b879','#f5cf78','#5b9bd5','#444444','#a0d7df'])
    fig,ax=plt.subplots(figsize=(12,8))
    display=np.ma.masked_where(values==255,values-1)
    ax.imshow(display,extent=extent,cmap=palette,vmin=-.5,vmax=4.5,interpolation='nearest')
    boundary.boundary.plot(ax=ax,color='#333333',linewidth=.9)
    if len(reusable):reusable.clip(boundary).plot(ax=ax,color='#777777',linewidth=.65,zorder=3)
    short=routes.loc[routes.scenario.eq('entrance_side_priority_segment')]
    if len(short):
        short.plot(ax=ax,color='white',linewidth=5,zorder=5)
        short.plot(ax=ax,color='#8e1e7c',linewidth=2.5,zorder=6)
    for r in controls.loc[controls.point.isin(['reported_trailhead','county_address_geocode','P_priority_segment_start','Q_priority_segment_end'])].itertuples():
        letter={'reported_trailhead':'T','county_address_geocode':'E','P_priority_segment_start':'P','Q_priority_segment_end':'Q'}[r.point]
        ax.scatter(r.geometry.x,r.geometry.y,color='black',s=20,zorder=7)
        ax.annotate(letter,(r.geometry.x,r.geometry.y),xytext=(6,5),textcoords='offset points',fontsize=11,weight='bold')
    b=boundary.total_bounds
    ax.set_xlim(b[0]-170,b[2]+170);ax.set_ylim(b[1]-200,b[3]+180)
    ax.set(title='Trail placement: prioritize green areas; treat amber as conditional',xlabel='UTM easting (m)',ylabel='UTM northing (m)')
    ax.ticklabel_format(useOffset=False,style='plain')
    handles=[Patch(facecolor='#62b879',label='Priority investigation: lower wetness / slope constraints'),
        Patch(facecolor='#f5cf78',label='Conditional: floodway, wet-soil or grade flags'),
        Patch(facecolor='#5b9bd5',label='Mapped water: exclude'),Patch(facecolor='#444444',label='Steep ground: exclude'),
        Patch(facecolor='#a0d7df',label='Parsons Slough: provisional 20 m screening buffer'),
        Line2D([0],[0],color='#8e1e7c',lw=2,label='P–Q: entrance-side starter concept')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.09),ncol=2,fontsize=9)
    fig.text(.035,.025,'Green meets the preliminary screen; it is not necessarily flood-free or approved. T = reported trailhead (E = fallback address geocode).\n'
        'Terrain is 10 m; soil/water inputs remain coarser. Verify access and ground conditions before selecting an alignment.\n'
        'Mapped path context © OpenStreetMap contributors (ODbL). Water: NLCD / USGS NHD; slough buffer is not a surveyed bank or legal setback.',fontsize=9,color='#444444')
    fig.tight_layout(rect=(0,.23,1,.95))
    fig.savefig(out/'trail_placement_screening.png',dpi=180,facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    import matplotlib
    matplotlib.use('Agg')
    run(Path(r'C:/Users/Nishil/Documents/GitHub/goat-island-analysis'))
