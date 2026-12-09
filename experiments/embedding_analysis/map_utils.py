"""Lightweight plotting helpers for embedding clustering diagnostics."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("USE_PYGEOS", "0")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORLD_SHP = REPO_ROOT / "main_figs_v2" / "fig3" / "data" / "shp" / "world_map_v2.shp"
DEFAULT_CITY_COORDS_CSV = REPO_ROOT / "main_figs_v2" / "fig5" / "data" / "ghsl_city_points.csv"


def load_cartopy_support():
    """Return Cartopy/GeoPandas objects if available, otherwise None."""
    try:
        import cartopy.crs as ccrs
        from cartopy.feature import ShapelyFeature
        import geopandas as gpd
    except ImportError:
        return None
    return ccrs, ShapelyFeature, gpd


def draw_world_axes(fig, grid_spec_cell, world_shp: Path):
    """Create a Robinson-projected map axis with packaged country outlines."""
    geo = load_cartopy_support()
    if geo is None or not world_shp.is_file():
        ax = fig.add_subplot(grid_spec_cell)
        ax.set_xlim(-180, 180)
        ax.set_ylim(-60, 78)
        ax.set_facecolor("white")
        ax.set_xticks([])
        ax.set_yticks([])
        return ax, None

    ccrs, ShapelyFeature, gpd = geo
    data_crs = ccrs.PlateCarree()
    proj = ccrs.Robinson(central_longitude=0)
    ax = fig.add_subplot(grid_spec_cell, projection=proj)
    ax.set_extent([-180, 180, -60, 78], crs=data_crs)
    ax.set_facecolor("white")
    country = gpd.read_file(world_shp)
    feature = ShapelyFeature(
        country.geometry,
        data_crs,
        facecolor="#f0f0f0",
        edgecolor="#aaaaaa",
        linewidth=0.2,
    )
    ax.add_feature(feature, zorder=1)
    return ax, data_crs


def close_figure(fig=None) -> None:
    plt.close(fig if fig is not None else "all")
