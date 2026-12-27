import matplotlib.pyplot as plt
import geopandas as gpd
import osmnx as ox
from shapely.geometry import Polygon
import rasterio
from rasterio.plot import show
from comun import CENSUS_TIF

# -----------------------------------------------------------------------------
# 1. DEFINE THE GEOMETRIES (districts)
# -----------------------------------------------------------------------------
coords_kanaleneiland = [
    (52.07893, 5.08148), (52.08112, 5.09062), (52.06719, 5.10358),
    (52.06656, 5.10748), (52.06553, 5.10796), (52.06595, 5.10379),
    (52.06308, 5.09525), (52.07663, 5.08268), (52.07893, 5.08148)
]

coords_oog_in_al = [
    (52.09245, 5.08429), (52.08747, 5.09429), (52.08267, 5.08766),
    (52.08337, 5.08549), (52.08551, 5.08354), (52.09003, 5.08270),
    (52.09245, 5.08429)
]

# Convert (Lat, Lon) to (Lon, Lat) for Shapely
poly_kanaleneiland = Polygon([(lon, lat) for lat, lon in coords_kanaleneiland])
poly_oog_in_al = Polygon([(lon, lat) for lat, lon in coords_oog_in_al])

# Create a GeoDataFrame with the district boundaries (WGS84)
distritos_gdf = gpd.GeoDataFrame(
    {'Distrito': ['Kanaleneiland', 'Oog in Al']}, 
    geometry=[poly_kanaleneiland, poly_oog_in_al], 
    crs="EPSG:4326"
)

# -----------------------------------------------------------------------------
# 2. DOWNLOAD THE BUILDINGS (OSM) AND LOAD THE GRID (.TIF)
# -----------------------------------------------------------------------------
# Download the OSM buildings inside the area of the districts
area_total = distritos_gdf.unary_union
edificios_osm = ox.features_from_polygon(area_total, tags={'building': True})
edificios_osm = edificios_osm[edificios_osm.geometry.type.isin(['Polygon', 'MultiPolygon'])]

# Load the .tif file with the cell grid
ruta_tif = str(CENSUS_TIF)
src_tif = rasterio.open(ruta_tif)

# Project the geometries to the CRS of the raster so that they match exactly
distritos_proj = distritos_gdf.to_crs(src_tif.crs)
edificios_proj = edificios_osm.to_crs(src_tif.crs)

# -----------------------------------------------------------------------------
# 3. VISUALISATION IN 3 SEPARATE PANELS
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(24, 8))

# --- IMAGE 1: GEOMETRY OF THE TWO REGIONS ---
distritos_proj.plot(ax=axes[0], facecolor='lightgray', edgecolor='black', linewidth=2, alpha=0.7)
distritos_proj.apply(lambda x: axes[0].annotate(
    text=x['Distrito'], 
    xy=x.geometry.centroid.coords[0], 
    ha='center', fontsize=11, fontweight='bold'
), axis=1)

axes[0].set_title("1. Geometry of the districts", fontsize=14)
axes[0].set_axis_off()

# --- IMAGE 2: THE GRID (RASTER + BUILDINGS) ---
# Show the mesh of the .tif raster and the buildings
show(src_tif, ax=axes[1], cmap='Blues', alpha=0.6)
edificios_proj.plot(ax=axes[1], color='darkgreen', alpha=0.7, markersize=5)

# Fit the view of the grid to the extent of the districts
minx, miny, maxx, maxy = distritos_proj.total_bounds
axes[1].set_xlim(minx - 100, maxx + 100)
axes[1].set_ylim(miny - 100, maxy + 100)

axes[1].set_title("2. Cell grid and buildings", fontsize=14)
axes[1].set_axis_off()

# --- IMAGE 3: COMPLETE OVERLAP ---
# Draw the raster, the districts and the buildings together
show(src_tif, ax=axes[2], cmap='Blues', alpha=0.4)
distritos_proj.boundary.plot(ax=axes[2], color='red', linewidth=2, label='District boundary')
edificios_proj.plot(ax=axes[2], color='darkgreen', alpha=0.6, label='Buildings')

axes[2].set_xlim(minx - 100, maxx + 100)
axes[2].set_ylim(miny - 100, maxy + 100)

axes[2].set_title("3. Overlap (districts + grid + buildings)", fontsize=14)
axes[2].set_axis_off()

plt.tight_layout()
plt.show()