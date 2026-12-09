"""Export the seven-class report view from the selected V2 prediction."""
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.plot import plotting_extent

from ml_land_cover_refinement import CLASSES, COLORS


def export(root):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    out = Path(root) / 'goat_island_outputs/ml_land_cover_v2'
    with rasterio.open(out / 'land_cover_2022_2m.tif') as source:
        pixels = source.read(1)
        profile = source.profile
        extent = plotting_extent(source)
        cell_area = abs(source.transform.a * source.transform.e)
    classes = {code: name for code, name in CLASSES.items() if code != 95}
    classes[90] = 'Wetlands'
    grouped = np.where(pixels == 95, 90, pixels).astype('uint8')
    assert set(np.unique(grouped)) <= {*classes, 255}
    assert np.array_equal(pixels == 255, grouped == 255)
    profile.update(compress='deflate')
    with rasterio.open(out / 'land_cover_2022_7class_2m.tif', 'w', **profile) as target:
        target.write(grouped, 1)
        target.set_band_description(1, 'Reporting class code')
        target.update_tags(wetland_merge='95 mapped to 90', source='land_cover_2022_2m.tif')

    total = np.count_nonzero(grouped != 255)
    rows = []
    display = np.ma.masked_all(pixels.shape, dtype='float32')
    handles = []
    for index, (code, name) in enumerate(classes.items()):
        match = grouped == code
        count = int(match.sum())
        rows.append({'class': code, 'class_name': name, 'pixels': count,
                     'raster_acres': count * cell_area / 4046.8564224,
                     'percent_mapped': 100 * count / total})
        display[match] = index
        handles.append(Patch(facecolor=COLORS[code], label=f'{name} ({100 * count / total:.1f}%)'))
    table = pd.DataFrame(rows)
    assert table.pixels.sum() == total
    table.to_csv(out / 'class_areas_7class.csv', index=False)
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.imshow(display, cmap=ListedColormap([COLORS[c] for c in classes]),
              vmin=-.5, vmax=len(classes)-.5, extent=extent, interpolation='nearest')
    ax.set_axis_off()
    west, east, south, north = extent
    x = west + .04 * (east-west)
    y = south + .025 * (north-south)
    ax.plot([x, x+500], [y, y], color='#263746', lw=2)
    ax.text(x+250, y+.02*(north-south), '500 m', ha='center', fontsize=9)
    ax.annotate('Grid north', xy=(.96,.95), xytext=(.96,.82), xycoords='axes fraction',
                ha='center', fontsize=9, arrowprops={'arrowstyle':'-|>', 'color':'#263746'})
    fig.suptitle('Goat Island Preserve · 2022 land cover', fontsize=18, y=.96)
    fig.text(.5,.90,f'V2 predictions · Seven reporting classes · {table.raster_acres.sum():.1f} mapped acres',
             ha='center', fontsize=10)
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5,.055), ncol=3, frameon=False, fontsize=9)
    fig.text(.5,.025,'Wetlands combines woody and emergent herbaceous wetlands. Grid spacing is 2 m.',
             ha='center', fontsize=8)
    fig.subplots_adjust(left=.025,right=.975,top=.86,bottom=.18)
    fig.savefig(out / 'land_cover_2022_7class.png', dpi=185, facecolor='white')
    plt.close(fig)
    return table
