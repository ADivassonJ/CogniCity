import matplotlib.pyplot as plt
import geopandas as gpd
import osmnx as ox
from shapely.geometry import Polygon
import rasterio
from rasterio.plot import show

# -----------------------------------------------------------------------------
# 1. DEFINICIÓN DE GEOMETRÍAS (Distritos)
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

# Convertir (Lat, Lon) a (Lon, Lat) para Shapely
poly_kanaleneiland = Polygon([(lon, lat) for lat, lon in coords_kanaleneiland])
poly_oog_in_al = Polygon([(lon, lat) for lat, lon in coords_oog_in_al])

# Crear GeoDataFrame con los límites de los distritos (WGS84)
distritos_gdf = gpd.GeoDataFrame(
    {'Distrito': ['Kanaleneiland', 'Oog in Al']}, 
    geometry=[poly_kanaleneiland, poly_oog_in_al], 
    crs="EPSG:4326"
)

# -----------------------------------------------------------------------------
# 2. DESCARGA DE EDIFICIOS (OSM) Y CARGA DE LA RED (.TIF)
# -----------------------------------------------------------------------------
# Descargar edificios de OSM dentro del área de los distritos
area_total = distritos_gdf.unary_union
edificios_osm = ox.features_from_polygon(area_total, tags={'building': True})
edificios_osm = edificios_osm[edificios_osm.geometry.type.isin(['Polygon', 'MultiPolygon'])]

# Cargar el archivo .tif de la red de celdas
ruta_tif = r"C:\Users\asier.divasson\Documents\GitHub\SUMODO\planet_data\JRC-ESTAT_Census_Population_2021_100m.tif"
src_tif = rasterio.open(ruta_tif)

# Proyectar las geometrías al CRS del raster para que coincidan perfectamente
distritos_proj = distritos_gdf.to_crs(src_tif.crs)
edificios_proj = edificios_osm.to_crs(src_tif.crs)

# -----------------------------------------------------------------------------
# 3. VISUALIZACIÓN EN 3 PANELES SEPARADOS
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(24, 8))

# --- IMAGEN 1: GEOMETRÍA DE LAS DOS REGIONES ---
distritos_proj.plot(ax=axes[0], facecolor='lightgray', edgecolor='black', linewidth=2, alpha=0.7)
distritos_proj.apply(lambda x: axes[0].annotate(
    text=x['Distrito'], 
    xy=x.geometry.centroid.coords[0], 
    ha='center', fontsize=11, fontweight='bold'
), axis=1)

axes[0].set_title("1. Geometría de los Distritos", fontsize=14)
axes[0].set_axis_off()

# --- IMAGEN 2: LA RED (GRID RASTER + EDIFICIOS) ---
# Mostrar la malla del raster .tif y los edificios
show(src_tif, ax=axes[1], cmap='Blues', alpha=0.6)
edificios_proj.plot(ax=axes[1], color='darkgreen', alpha=0.7, markersize=5)

# Ajustar vista de la red a la extensión de los distritos
minx, miny, maxx, maxy = distritos_proj.total_bounds
axes[1].set_xlim(minx - 100, maxx + 100)
axes[1].set_ylim(miny - 100, maxy + 100)

axes[1].set_title("2. Red de Celdas (Grid) y Edificios", fontsize=14)
axes[1].set_axis_off()

# --- IMAGEN 3: SOLAPE TOTAL ---
# Dibujar Raster, Distritos y Edificios juntos
show(src_tif, ax=axes[2], cmap='Blues', alpha=0.4)
distritos_proj.boundary.plot(ax=axes[2], color='red', linewidth=2, label='Límite Distritos')
edificios_proj.plot(ax=axes[2], color='darkgreen', alpha=0.6, label='Edificios')

axes[2].set_xlim(minx - 100, maxx + 100)
axes[2].set_ylim(miny - 100, maxy + 100)

axes[2].set_title("3. Solape (Distritos + Red + Edificios)", fontsize=14)
axes[2].set_axis_off()

plt.tight_layout()
plt.show()