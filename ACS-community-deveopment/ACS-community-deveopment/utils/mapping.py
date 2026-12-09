"""
mapping.py — Reusable choropleth & interactive map helpers.

Works with matplotlib (static) and folium (interactive HTML maps).
"""

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

try:
    import folium
    from branca.colormap import LinearColormap

    HAS_FOLIUM = True
except ImportError:
    HAS_FOLIUM = False


# ---------------------------------------------------------------------------
# Static choropleth (matplotlib + geopandas)
# ---------------------------------------------------------------------------
def choropleth(
    gdf,
    column: str,
    title: str = "",
    cmap: str = "YlOrRd",
    legend_label: str = "",
    figsize: tuple = (12, 10),
    edgecolor: str = "0.5",
    linewidth: float = 0.3,
    missing_kwds: dict | None = None,
    save_path: str | None = None,
):
    """
    Create a publication-quality choropleth from a GeoDataFrame.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
    column : str – Column to map.
    title : str – Map title.
    cmap : str – Matplotlib colormap name.
    legend_label : str – Label for the color bar.
    figsize : tuple – Figure size in inches.
    save_path : str | None – If given, save PNG to this path (300 dpi).

    Returns
    -------
    matplotlib Figure, Axes
    """
    if missing_kwds is None:
        missing_kwds = {
            "color": "lightgrey",
            "edgecolor": "white",
            "hatch": "///",
            "label": "No data",
        }

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    gdf.plot(
        column=column,
        cmap=cmap,
        linewidth=linewidth,
        edgecolor=edgecolor,
        ax=ax,
        legend=True,
        legend_kwds={"label": legend_label, "shrink": 0.6},
        missing_kwds=missing_kwds,
    )
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Map saved → {save_path}")

    return fig, ax


# ---------------------------------------------------------------------------
# Interactive map (folium)
# ---------------------------------------------------------------------------
def interactive_map(
    gdf,
    column: str,
    tooltip_columns: list | None = None,
    cmap_colors: list | None = None,
    caption: str = "",
    zoom_start: int = 10,
    save_path: str | None = None,
):
    """
    Create an interactive folium choropleth from a GeoDataFrame.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
    column : str – Numeric column to map.
    tooltip_columns : list – Columns to show in the hover tooltip.
    caption : str – Legend caption.
    save_path : str | None – Save HTML map to path.

    Returns
    -------
    folium.Map
    """
    if not HAS_FOLIUM:
        raise ImportError("Install folium: pip install folium")

    if tooltip_columns is None:
        tooltip_columns = [column]

    if cmap_colors is None:
        cmap_colors = ["#ffffb2", "#fecc5c", "#fd8d3c", "#f03b20", "#bd0026"]

    # Center on data
    bounds = gdf.total_bounds  # [minx, miny, maxx, maxy]
    center = [(bounds[1] + bounds[3]) / 2, (bounds[0] + bounds[2]) / 2]

    m = folium.Map(location=center, zoom_start=zoom_start, tiles="CartoDB positron")

    vmin = gdf[column].quantile(0.02)
    vmax = gdf[column].quantile(0.98)
    colormap = LinearColormap(cmap_colors, vmin=vmin, vmax=vmax, caption=caption)

    gdf_json = gdf.to_crs(epsg=4326).__geo_interface__

    # Style function
    def style_fn(feature):
        val = feature["properties"].get(column)
        if val is None or np.isnan(val):
            return {"fillColor": "#cccccc", "fillOpacity": 0.4, "weight": 0.4}
        return {
            "fillColor": colormap(val),
            "fillOpacity": 0.7,
            "color": "#555",
            "weight": 0.4,
        }

    folium.GeoJson(
        gdf_json,
        style_function=style_fn,
        tooltip=folium.GeoJsonTooltip(fields=tooltip_columns, localize=True),
    ).add_to(m)

    colormap.add_to(m)

    if save_path:
        m.save(save_path)
        print(f"Interactive map saved → {save_path}")

    return m


# ---------------------------------------------------------------------------
# Multi-panel static figure
# ---------------------------------------------------------------------------
def multi_choropleth(
    gdf,
    columns: list[str],
    titles: list[str] | None = None,
    cmaps: list[str] | None = None,
    suptitle: str = "",
    figsize: tuple = (20, 8),
    save_path: str | None = None,
):
    """
    Side-by-side choropleths for comparing multiple demographic variables.
    """
    n = len(columns)
    if titles is None:
        titles = columns
    if cmaps is None:
        cmaps = ["YlOrRd"] * n

    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]

    for ax, col, title, cmap in zip(axes, columns, titles, cmaps):
        gdf.plot(
            column=col,
            cmap=cmap,
            linewidth=0.3,
            edgecolor="0.6",
            ax=ax,
            legend=True,
            legend_kwds={"shrink": 0.5},
            missing_kwds={"color": "lightgrey"},
        )
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.axis("off")

    if suptitle:
        fig.suptitle(suptitle, fontsize=18, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Multi-map saved → {save_path}")

    return fig, axes
