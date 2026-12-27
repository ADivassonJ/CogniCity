import pandas as pd
import numpy as np
import folium
import requests
from comun import PARTS, population_dir

# === Visual parameters ===
RADIUS_PX    = 6          # size of the point in pixels
MIN_OPACITY  = 0.0        # opacity of the last point (0.0 = 0%)
COLOR_HEX    = "#000000"  # base black

# === Switches ===
USE_OPACITY      = False   # True: opacity by order (black); False: colour black->white by order
SHOW_OSM_LABELS  = False   # True: add always-visible labels with the osm_id

# === LOCAL AREAS ===
AREAS = {
    "Kanaleneiland": [
        (52.07904398, 5.081736117),
        (52.07624318, 5.08308264 ),
        (52.06046958, 5.09756737 ),
        (52.06021839, 5.097758556),
        (52.06008988, 5.11164107 ),
        (52.06328398, 5.113065093),
        (52.06860149, 5.111588679),
        (52.07642504, 5.109425399),
        (52.07861645, 5.108711591),
        (52.08034774, 5.107271173),
        (52.08592257, 5.097037869),
        (52.08498639, 5.096460351),
        (52.08309467, 5.094751129),
        (52.0803543 , 5.087985518),
        (52.07904398, 5.081736117),
    ]
}

# --- PATHS ---
path_buildings = population_dir("Kanaleneiland") / "pop_building.parquet"
path_citizens  = population_dir("Kanaleneiland", PARTS[0]) / "pop_citizen.parquet"

# --- READ THE PARQUET FILE ---
buildings = pd.read_parquet(path_buildings)
citizens  = pd.read_parquet(path_citizens)

# --- FILTERS ON CITIZENS ---
mask_ind  = citizens["archetype"].isin(['c_arch_0', 'c_arch_1'])
mask_home = citizens["WoS_subgroup"].astype(str).str.strip() != "Home"
mask_unknown = citizens["WoS_subgroup"].astype(str).str.strip() != "unknown"
before = len(citizens)
citizens_f = citizens.loc[mask_ind & mask_home & mask_unknown].dropna(subset=["WoS"]).copy()
after = len(citizens_f)
if citizens_f.empty:
    raise ValueError("No citizens left after filtering (independent_type==1 and excluding Home).")

# --- ORDER / WEIGHT ---
citizens_f = citizens_f.reset_index(drop=True)
citizens_f["weight"] = citizens_f.index + 1  # 1..N

# --- ADD LAT/LON ---
buildings_min = (
    buildings[["osm_id", "lat", "lon"]]
    .dropna(subset=["lat", "lon"])
    .drop_duplicates(subset=["osm_id"], keep="first")
)
lat_map = dict(zip(buildings_min["osm_id"], buildings_min["lat"]))
lon_map = dict(zip(buildings_min["osm_id"], buildings_min["lon"]))
citizens_f["lat"] = citizens_f["WoS"].map(lat_map)
citizens_f["lon"] = citizens_f["WoS"].map(lon_map)

# =========================
#   OPACITY / COLOUR
# =========================
N = len(citizens_f)
if N == 1:
    frac = np.array([0.0])  # a single point counts as "first"
else:
    frac = (citizens_f["weight"].values - 1) / (N - 1)

def gray_hex01(x: float) -> str:
    v = int(round(255 * np.clip(x, 0, 1)))
    return f"#{v:02X}{v:02X}{v:02X}"

if USE_OPACITY:
    if N == 1:
        opacities = np.array([1.0], dtype=float)
    else:
        opacities = MIN_OPACITY + (1.0 - frac) * (1.0 - MIN_OPACITY)
    citizens_f["fill_opacity"] = opacities
    citizens_f["fill_color"]   = COLOR_HEX
else:
    colors = [gray_hex01(x) for x in frac]  # black -> white
    citizens_f["fill_opacity"] = 1.0
    citizens_f["fill_color"]   = colors

# --- GET THE ADMINISTRATIVE BOUNDARY OF UTRECHT (R1433619) ---
headers = {"User-Agent": "UtrechtBoundaryMapper/1.0 (contact: you@example.com)"}
resp = requests.get(
    "https://nominatim.openstreetmap.org/lookup",
    params={"osm_ids": "R1433619", "format": "json", "polygon_geojson": 1},
    headers=headers,
    timeout=30
)
resp.raise_for_status()
items = resp.json()
if not items or "geojson" not in items[0]:
    raise RuntimeError("The GeoJSON of R1433619 could not be obtained.")
area_geojson = items[0]["geojson"]
bbox = items[0].get("boundingbox")

# --- MAP ---
center = [citizens_f["lat"].mean(), citizens_f["lon"].mean()]
m = folium.Map(location=center, zoom_start=13, tiles=None, prefer_canvas=True)
folium.TileLayer(
    tiles="https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",
    attr="© OpenStreetMap, © CARTO",
    name="CartoDB Positron (light)",
    overlay=False,
    control=False
).add_to(m)

modo = "Opacity by order (black)" if USE_OPACITY else "Colour black→white by order"

# --- POINT LAYER ---
layer_pts = folium.FeatureGroup(
    name=f"Points ({modo}; citizens {before}→{after}; points {N})",
    show=True
)

# (optional) layer of visible labels
layer_labels = folium.FeatureGroup(
    name="osm_id labels",
    show=SHOW_OSM_LABELS
)

for _, r in citizens_f.iterrows():
    tooltip = folium.Tooltip(
        f"osm_id: {r['WoS']} • weight: {int(r['weight'])}",
        sticky=True,
        direction="top"
    )

    folium.CircleMarker(
        location=[r["lat"], r["lon"]],
        radius=RADIUS_PX,
        stroke=True,
        weight=0,
        opacity=0,
        color=r["fill_color"],
        fill=True,
        fill_color=r["fill_color"],
        fill_opacity=float(r["fill_opacity"]),
        tooltip=tooltip,
        popup=folium.Popup(
            f"<b>osm_id:</b> {r['WoS']}<br>"
            f"<b>weight:</b> {int(r['weight'])}<br>"
            f"<b>Mode:</b> {modo}<br>"
            f"<b>Opacity:</b> {float(r['fill_opacity']):.2f}<br>"
            f"<b>Color:</b> {r['fill_color']}",
            max_width=280
        )
    ).add_to(layer_pts)

    if SHOW_OSM_LABELS:
        folium.Marker(
            location=[r["lat"], r["lon"]],
            icon=folium.DivIcon(
                html=(
                    '<div style="'
                    'font-size:10px; line-height:10px; '
                    'background: rgba(255,255,255,0.7); '
                    'border: 1px solid #aaa; border-radius: 3px; '
                    'padding: 2px 3px; white-space: nowrap;">'
                    f'osm_id: {r["WoS"]}'
                    '</div>'
                )
            )
        ).add_to(layer_labels)

layer_pts.add_to(m)
if SHOW_OSM_LABELS:
    layer_labels.add_to(m)

# --- AREA LAYER: Kanaleneiland ---
layer_areas = folium.FeatureGroup(name="Local areas", show=True)
for area_name, coords in AREAS.items():
    # Close the ring if it is not closed
    if coords[0] != coords[-1]:
        coords = coords + [coords[0]]
    folium.Polygon(
        locations=coords,             # (lat, lon)
        color="#000000",              # border
        weight=2,
        dash_array="2,2",             # dashed border
        fill=False,
        tooltip=area_name
    ).add_to(layer_areas)
    
    folium.Polygon(
        locations=coords,             # (lat, lon)
        color="#FFFFFF",              # border
        weight=4,
        dash_array="2,2",             # dashed border
        fill=False,
        tooltip=area_name
    ).add_to(layer_areas)
    
layer_areas.add_to(m)

# --- ADMINISTRATIVE BOUNDARY ---
folium.GeoJson(
    data=area_geojson,
    name="Utrecht administrative (R1433619)",
    style_function=lambda feature: {"fillOpacity": 0, "color": "#000000", "weight": 2},
    tooltip="Utrecht administrative"
).add_to(m)

# --- LEGEND ---
legend_html = (
    '<div style="position: fixed; bottom: 30px; left: 30px; z-index: 9999; '
    'background: rgba(255,255,255,0.9); padding: 10px 12px; border: 1px solid #ccc; '
    'border-radius: 6px; font-size: 12px;">'
    f'<b>{modo}</b><br>'
    'Tooltip: shows <i>osm_id</i> and <i>weight</i> on hover.<br>'
    f'Visible labels: {"yes" if SHOW_OSM_LABELS else "no"}<br>'
    'Areas: Kanaleneiland (dashed border)<br>'
    f'Citizens after filtering: {before} → {after}<br>'
    f'Points drawn: {N}'
    '</div>'
)
m.get_root().html.add_child(folium.Element(legend_html))

# --- FIT THE VIEW (points + areas + bbox of Utrecht if available) ---
fit_lats = list(citizens_f["lat"].dropna().values)
fit_lons = list(citizens_f["lon"].dropna().values)
for coords in AREAS.values():
    for lat, lon in coords:
        fit_lats.append(lat)
        fit_lons.append(lon)

if fit_lats and fit_lons:
    lat_min, lat_max = min(fit_lats), max(fit_lats)
    lon_min, lon_max = min(fit_lons), max(fit_lons)
    m.fit_bounds([[lat_min, lon_min], [lat_max, lon_max]])
elif bbox and len(bbox) == 4:
    south, north, west, east = map(float, bbox)
    m.fit_bounds([[south, west], [north, east]])
else:
    m.fit_bounds([[citizens_f["lat"].min(), citizens_f["lon"].min()],
                  [citizens_f["lat"].max(), citizens_f["lon"].max()]])

folium.LayerControl(collapsed=False).add_to(m)

# --- SAVE ---
output_path = (
    "mapa_puntos_opacidad_negro_con_osm_y_areas.html" if USE_OPACITY
    else "mapa_puntos_color_bw_con_osm_y_areas.html"
)
m.save(output_path)
print(
    f"Map saved as '{output_path}' — points: {N}, radius_px={RADIUS_PX}, "
    f"mode='{modo}', osm_labels={'ON' if SHOW_OSM_LABELS else 'OFF'}, "
    f"areas={list(AREAS.keys())}, citizens after filtering: {before}->{after}"
)
