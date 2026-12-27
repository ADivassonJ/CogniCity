import geopandas as gpd
import osmnx as ox
from shapely.geometry import box
from shapely.ops import unary_union
import folium

def split_polygon_to_grid(polygon, size_m=1000, crs_in="EPSG:4326"):
    """
    Split a polygon into square cells of `size_m` x `size_m` (in metres).
    Return a GeoDataFrame with the intersections (only the parts inside the polygon).
    """
    # Make sure it is a GeoSeries with a CRS
    gdf = gpd.GeoDataFrame(geometry=[polygon], crs=crs_in).to_crs(epsg=3857)
    poly_m = gdf.geometry.iloc[0]

    minx, miny, maxx, maxy = poly_m.bounds
    cells = []
    x = minx
    while x < maxx:
        y = miny
        while y < maxy:
            cell = box(x, y, x+size_m, y+size_m)
            inter = cell.intersection(poly_m)
            if not inter.is_empty:
                # It may return multipolygons; normalise to simple polygons
                if inter.geom_type == "MultiPolygon":
                    cells.extend(list(inter.geoms))
                else:
                    cells.append(inter)
            y += size_m
        x += size_m

    if not cells:
        cells = [poly_m]

    grid = gpd.GeoDataFrame(geometry=cells, crs="EPSG:3857").to_crs(epsg=4326)
    # Area in km² per cell (approx., from the metric projection)
    grid["area_km2"] = gpd.GeoDataFrame(geometry=cells, crs="EPSG:3857").area.values / 1e6
    return grid

# 1) Download the polygon
gdf_place = ox.geocode_to_gdf("Tartu")
polygon_ll = gdf_place.iloc[0].geometry  # WGS84

# 2) Split into cells of 1 km²
grid_gdf = split_polygon_to_grid(polygon_ll, size_m=1000)

print(f"Cells created: {len(grid_gdf)} | Approx. total area: {grid_gdf['area_km2'].sum():.2f} km²")

# 3) Interactive map with Folium
# Map centred on the centroid of the original polygon
centroid = gpd.GeoSeries([polygon_ll], crs="EPSG:4326").centroid.iloc[0]
m = folium.Map(location=[centroid.y, centroid.x], zoom_start=13, tiles="CartoDB positron")

# Original polygon (thick border)
folium.GeoJson(
    polygon_ll,
    name="Original area",
    style_function=lambda x: {"fill": False, "color": "#1f77b4", "weight": 3}
).add_to(m)

# Cells (semi-transparent fill)
folium.GeoJson(
    grid_gdf,
    name="1 km² cells",
    style_function=lambda x: {
        "fillColor": "#ff7f0e",
        "color": "#ff7f0e",
        "weight": 1,
        "fillOpacity": 0.25
    },
    tooltip=folium.features.GeoJsonTooltip(fields=["area_km2"], aliases=["Area (km²)"], localize=True)
).add_to(m)

folium.LayerControl().add_to(m)

# 4) Show in a notebook (if applicable) or save to HTML
m  # Shows the map in Jupyter
m.save("kanaleneiland_grid_1km.html")
print("Map saved to 'kanaleneiland_grid_1km.html'")
