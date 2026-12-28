import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (necesario para projection="3d")

import geopandas as gpd
from shapely.geometry import Polygon, box, Point

from collections import deque, defaultdict
import math

from matplotlib.ticker import MaxNLocator
from scipy.ndimage import gaussian_filter

import rasterio
from comun import CENSUS_TIF, PARTS, REPO, SIM_RESULTS


# ========================================================
# CONFIGURACIÓN GENERAL
# ========================================================

project_root = REPO

# Ruta al archivo TIF de población
tif_path = CENSUS_TIF

# Distritos que queremos analizar
study_cases = [
    "Kanaleneiland",
    "Oog in Al",
]

# Escenarios que se suman
scenarios = PARTS  # partes de la población del barrio

# Arquetipo
archetype_folder = "PC_electric"

# Escenario utilizado para leer la geometría/topología.
# Se asume que la red y los edificios son iguales en
# todos los escenarios.
population_scenario = "s01"

# Raíz de la red
root = "Node_20"

# Figura 03 (perfil de la red). Apagada: la red no se usa en el análisis y los archivos de
# red de Oog in Al son una copia de los de Kanaleneiland.
DIBUJAR_PERFIL_RED = False


# ========================================================
# ESTÉTICA "ACADÉMICA" (estilo paper / MIT)
# ========================================================

mpl.rcParams.update({

    # --- Tipografía ---
    "font.family": "serif",
    "font.serif": [
        "Times New Roman",
        "Nimbus Roman",
        "STIXGeneral",
        "DejaVu Serif",
    ],
    "mathtext.fontset": "stix",

    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "figure.titlesize": 15,
    "figure.titleweight": "bold",

    # --- Colores / líneas ---
    "text.color": "#1a1a1a",
    "axes.edgecolor": "#4d4d4d",
    "axes.labelcolor": "#1a1a1a",
    "axes.linewidth": 0.8,
    "xtick.color": "#4d4d4d",
    "ytick.color": "#4d4d4d",

    # --- Grid ---
    "axes.grid": True,
    "grid.color": "#d9d9d9",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.6,
    "axes.axisbelow": True,

    # --- Fondo / figura ---
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",

    # --- Leyenda ---
    "legend.frameon": False,
})

DISTRICT_COLORS = {
    "Kanaleneiland": "#1B3A5C",
    "Oog in Al": "#7B241C",
}

# Carpeta de salida para las figuras
output_dir = project_root / "results" / "figures_academic"
output_dir.mkdir(parents=True, exist_ok=True)

KWH_MAX_HEIGHT = None
MESH_SUBDIVISION = 3
MESH_SMOOTH_SIGMA = 1.3
Z_AXIS_ASPECT = 0.2


# ========================================================
# FUNCIONES AUXILIARES
# ========================================================

CRS_WGS84 = "EPSG:4326"


def hex_to_rgb01(hex_color):
    hex_color = hex_color.lstrip("#")
    return tuple(
        int(hex_color[i:i + 2], 16) / 255
        for i in (0, 2, 4)
    )


def lerp_rgb(c1, c2, t):
    t = float(np.clip(t, 0.0, 1.0))
    return (
        c1[0] + t * (c2[0] - c1[0]),
        c1[1] + t * (c2[1] - c1[1]),
        c1[2] + t * (c2[2] - c1[2]),
    )


def to_node_label(x):
    s = str(x)
    return s if s.startswith("Node_") else f"Node_{s}"


def normalize_id(x):
    if pd.isna(x):
        return None
    try:
        f = float(x)
        if f.is_integer():
            return str(int(f))
    except (TypeError, ValueError):
        pass
    return str(x).strip()


def utm_epsg_for(lon, lat):
    zone = int((lon + 180) / 6) + 1
    epsg = 32600 + zone if lat >= 0 else 32700 + zone
    return f"EPSG:{epsg}"


def haversine_km(lon1, lat1, lon2, lat2):
    R = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)

    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlmb / 2) ** 2
    )
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def nan_aware_smooth(Z, valid_mask, sigma):
    if sigma is None or sigma <= 0:
        return Z.copy()

    Z0 = np.where(valid_mask, Z, 0.0)
    Zs = gaussian_filter(Z0, sigma=sigma)
    W = gaussian_filter(valid_mask.astype(float), sigma=sigma)

    with np.errstate(invalid="ignore", divide="ignore"):
        Zout = Zs / W

    Zout[~valid_mask] = np.nan
    return Zout


# ========================================================
# BOUNDARIES
# ========================================================

def get_boundary(study_case):
    if study_case == "Kanaleneiland":
        boundary_latlon = [
            (52.07893, 5.08148),
            (52.08112, 5.09062),
            (52.06719, 5.10358),
            (52.06656, 5.10748),
            (52.06553, 5.10796),
            (52.06595, 5.10379),
            (52.06308, 5.09525),
            (52.07663, 5.08268),
            (52.07893, 5.08148),
        ]
    elif study_case == "Oog in Al":
        boundary_latlon = [
            (52.09245, 5.08429),
            (52.08747, 5.09429),
            (52.08267, 5.08766),
            (52.08337, 5.08549),
            (52.08551, 5.08354),
            (52.09003, 5.08270),
            (52.09245, 5.08429),
        ]
    else:
        raise ValueError(f"No hay boundary definido para {study_case}")

    boundary_lonlat = [(lon, lat) for lat, lon in boundary_latlon]
    return Polygon(boundary_lonlat)


# ========================================================
# PROCESAR UN DISTRITO
# ========================================================

def process_study_case(study_case):

    print()
    print("=" * 70)
    print(f"PROCESANDO: {study_case}")
    print("=" * 70)

    # ----------------------------------------------------
    # A) LEER LOS ESCENARIOS
    # ----------------------------------------------------

    excel_filename = f"{study_case}_schedule_vehicle_quantified_24.xlsx"
    dfs = []

    for scenario in scenarios:
        results_dir = SIM_RESULTS / scenario
        excel_path = results_dir / excel_filename

        if not excel_path.exists():
            print(f"[AVISO] No existe: {excel_path}")
            continue

        print(f"[INFO] Leyendo {study_case} — {scenario}")
        df_scenario = pd.read_excel(excel_path)
        df_scenario = df_scenario[df_scenario["archetype"] == archetype_folder].copy()
        df_scenario["scenario"] = scenario
        dfs.append(df_scenario)

    if not dfs:
        raise FileNotFoundError(f"No se encontró ningún Excel para {study_case}.")

    df = pd.concat(dfs, ignore_index=True)

    # ----------------------------------------------------
    # B) ÚLTIMO TIME_SLOT
    # ----------------------------------------------------

    ts = pd.to_datetime(df["time_slot"], format="%H:%M", errors="coerce")
    df["time_slot_minutes"] = ts.dt.hour * 60 + ts.dt.minute

    df_last_per_agent = (
        df.sort_values(
            by=["scenario", "agent", "day", "time_slot_minutes"],
            ascending=[True, True, True, False]
        )
        .groupby(["scenario", "agent", "day"], as_index=False)
        .first()
        .drop(columns=["time_slot_minutes"])
    )

    # ----------------------------------------------------
    # C) MJ -> FLOAT
    # ----------------------------------------------------

    df_last_per_agent["mjkm"] = (
        df_last_per_agent["mjkm"]
        .astype(str)
        .str.replace(",", ".", regex=False)
    )
    df_last_per_agent["mjkm"] = pd.to_numeric(
        df_last_per_agent["mjkm"], errors="coerce"
    ).fillna(0.0)

    # ----------------------------------------------------
    # D) SUMA POR NODE
    # ----------------------------------------------------

    df_mj_by_node = (
        df_last_per_agent
        .groupby("node", as_index=False)["mjkm"]
        .sum()
        .rename(columns={"mjkm": "MJ_total"})
    )

    df_mj_by_node["kWh_total"] = df_mj_by_node["MJ_total"] / 3.6
    total_kwh = df_mj_by_node["kWh_total"].sum()

    kwh_map = dict(zip(df_mj_by_node["node"], df_mj_by_node["kWh_total"]))

    # ----------------------------------------------------
    # E) LEER RED / POBLACIÓN
    # ----------------------------------------------------

    path = project_root / "data" / population_scenario / study_case / "population"
    nodes = pd.read_csv(path / f"node_data_{study_case}.csv")
    edges = pd.read_csv(path / f"{study_case}_line_data.csv")

    # ----------------------------------------------------
    # F) BOUNDARY
    # ----------------------------------------------------

    boundary_poly = get_boundary(study_case)
    centroid = boundary_poly.centroid
    CRS_METRIC = utm_epsg_for(centroid.x, centroid.y)

    boundary_gdf_wgs = gpd.GeoDataFrame(geometry=[boundary_poly], crs=CRS_WGS84)
    boundary_gdf_m = boundary_gdf_wgs.to_crs(CRS_METRIC)
    boundary_poly_m = boundary_gdf_m.geometry.iloc[0]

    # ----------------------------------------------------
    # G) NODE LABELS
    # ----------------------------------------------------

    nodes = nodes.copy()
    nodes["node_label"] = nodes["i"].apply(to_node_label)

    # ----------------------------------------------------
    # H) POP_BUILDING
    # ----------------------------------------------------

    pop_building_path = path / "pop_building.parquet"
    pop_building = pd.read_parquet(pop_building_path)

    OSM_ID_COL, NODE_COL, LAT_COL, LON_COL = "osm_id", "node", "lat", "lon"

    pop_building = (
        pop_building[[OSM_ID_COL, NODE_COL, LAT_COL, LON_COL]]
        .dropna(subset=[LAT_COL, LON_COL, NODE_COL])
        .rename(columns={OSM_ID_COL: "osm_id", NODE_COL: "node", LAT_COL: "lat", LON_COL: "lon"})
        .copy()
    )

    pop_building["node"] = pop_building["node"].apply(normalize_id)
    pop_building["osm_id"] = pop_building["osm_id"].astype(str)

    # ----------------------------------------------------
    # I) ENERGÍA POR EDIFICIO (media diaria)
    # ----------------------------------------------------
    # La energía de cada coche va al edificio donde queda aparcado al acabar el día. No se
    # usa la red eléctrica: solo hay datos de Kanaleneiland, y repartirla entre todos los
    # edificios de un nodo la sacaba de su celda. Mismo criterio que la rama paper-v2.

    n_days = df_last_per_agent["day"].nunique()
    kwh_by_building = (
        df_last_per_agent.groupby(df_last_per_agent["osm_id"].astype(str))["mjkm"].sum() / 3.6 / n_days
    ).rename("kWh_total")
    poi_df = pop_building.drop_duplicates("osm_id").merge(
        kwh_by_building, left_on="osm_id", right_index=True, how="inner")

    # ----------------------------------------------------
    # L) CONVERTIR A GEODATAFRAME
    # ----------------------------------------------------

    poi_gdf = gpd.GeoDataFrame(
        poi_df,
        geometry=gpd.points_from_xy(poi_df["lon"], poi_df["lat"]),
        crs=CRS_WGS84,
    ).to_crs(CRS_METRIC)

    buildings_gdf = gpd.GeoDataFrame(
        pop_building,
        geometry=gpd.points_from_xy(pop_building["lon"], pop_building["lat"]),
        crs=CRS_WGS84,
    ).to_crs(CRS_METRIC).drop_duplicates("osm_id")

    # Viviendas = hogares simulados en cada edificio, sumando todas las partes. Antes se
    # contaban filas de la tabla de edificios (también oficinas, aparcamientos, etc.).
    hogares = pd.concat([
        pd.read_parquet(project_root / "data" / sc / study_case / "population" / "pop_family.parquet")
        for sc in scenarios
    ])["Home"].astype(str).value_counts()
    buildings_gdf["n_viviendas"] = buildings_gdf["osm_id"].map(hogares).fillna(0)

    # ----------------------------------------------------
    # M) OBTENER MALLA DESDE EL ARCHIVO TIF
    # ----------------------------------------------------

    if not tif_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo TIF en: {tif_path}")

    with rasterio.open(tif_path) as src:
        tif_crs = src.crs
        cell_size = float(src.res[0])  # Tamaño de celda en metros según el TIF (ej. 100.0)

        # Reproyectar el boundary a la proyección del TIF
        boundary_gdf_tif = boundary_gdf_wgs.to_crs(tif_crs)
        boundary_poly_tif = boundary_gdf_tif.geometry.iloc[0]

        tb_minx, tb_miny, tb_maxx, tb_maxy = boundary_poly_tif.bounds

        # Obtener los índices de fila/columna en la matriz del TIF
        row_min, col_min = src.index(tb_minx, tb_maxy)
        row_max, col_max = src.index(tb_maxx, tb_miny)

        r_start, r_stop = min(row_min, row_max), max(row_min, row_max) + 1
        c_start, c_stop = min(col_min, col_max), max(col_min, col_max) + 1

        r_start = max(0, r_start)
        r_stop = min(src.height, r_stop)
        c_start = max(0, c_start)
        c_stop = min(src.width, c_stop)

        cells = []
        cells_ix = []
        cells_iy = []

        for r in range(r_start, r_stop):
            for c in range(c_start, c_stop):
                x_left, y_top = src.xy(r, c, offset="ul")
                x_right, y_bottom = src.xy(r, c, offset="lr")

                cell = box(
                    min(x_left, x_right),
                    min(y_bottom, y_top),
                    max(x_left, x_right),
                    max(y_bottom, y_top)
                )

                if cell.intersects(boundary_poly_tif):
                    cells.append(cell)
                    cells_ix.append(c - c_start)
                    # En rasterio la fila 0 está arriba; invertimos para que Y crezca hacia arriba
                    cells_iy.append((r_stop - 1) - r)

    grid_gdf = gpd.GeoDataFrame(
        geometry=cells,
        crs=tif_crs
    )

    # Reproyectar la malla a la CRS métrica local (UTM)
    grid_gdf = grid_gdf.to_crs(CRS_METRIC)

    grid_gdf["cell_id"] = grid_gdf.index
    grid_gdf["ix"] = cells_ix
    grid_gdf["iy"] = cells_iy

    grid_gdf["cx_grid"] = grid_gdf.geometry.centroid.x
    grid_gdf["cy_grid"] = grid_gdf.geometry.centroid.y

    # Recortar al límite exacto del distrito
    grid_gdf["geometry"] = grid_gdf.geometry.intersection(boundary_poly_m)
    grid_gdf = grid_gdf[~grid_gdf.geometry.is_empty].copy()

    nx = int(grid_gdf["ix"].max() + 1) if not grid_gdf.empty else 1
    ny = int(grid_gdf["iy"].max() + 1) if not grid_gdf.empty else 1
    minx = float(grid_gdf["cx_grid"].min() - cell_size / 2.0)
    miny = float(grid_gdf["cy_grid"].min() - cell_size / 2.0)

    # ----------------------------------------------------
    # N) AGREGAR KWH A CADA CELDA
    # ----------------------------------------------------

    join = gpd.sjoin(
        poi_gdf[[OSM_ID_COL, "kWh_total", "geometry"]],
        grid_gdf[["cell_id", "geometry"]],
        predicate="within",
        how="left",
    )

    kwh_by_cell = join.groupby("cell_id")["kWh_total"].sum()
    grid_gdf["kWh_total"] = grid_gdf["cell_id"].map(kwh_by_cell).fillna(0.0)
    print(f"[COMPROBACIÓN] {study_case}: {total_kwh / n_days:.0f} kWh/día, de los que "
          f"{kwh_by_cell.sum():.0f} caen dentro de la malla.")

    # ----------------------------------------------------
    # N-bis) AGREGAR Nº DE VIVIENDAS A CADA CELDA
    # ----------------------------------------------------

    join_viviendas = gpd.sjoin(
        buildings_gdf[["n_viviendas", "geometry"]],
        grid_gdf[["cell_id", "geometry"]],
        predicate="within",
        how="left",
    )

    viviendas_by_cell = join_viviendas.groupby("cell_id")["n_viviendas"].sum()
    grid_gdf["num_viviendas"] = grid_gdf["cell_id"].map(viviendas_by_cell).fillna(0).astype(int)

    # ----------------------------------------------------
    # O) TOPOLOGÍA DE RED
    # ----------------------------------------------------

    dentro = sum(boundary_poly.contains(Point(x, y)) for x, y in zip(nodes["lon"], nodes["lat"]))
    if dentro == 0 and DIBUJAR_PERFIL_RED:
        print(f"[AVISO] {study_case}: ningún nodo de node_data_{study_case}.csv está dentro del barrio. "
              "El archivo parece ser de otra zona: el perfil de red de este barrio no es válido.")

    adj = defaultdict(list)
    for _, row in edges.iterrows():
        a = to_node_label(row["i"])
        b = to_node_label(row["j"])
        adj[a].append(b)
        adj[b].append(a)

    parent = {root: None}
    children = defaultdict(list)
    order = []
    q = deque([root])

    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            if v not in parent:
                parent[v] = u
                children[u].append(v)
                q.append(v)

    # ----------------------------------------------------
    # P) COORDENADAS DE LOS NODOS
    # ----------------------------------------------------

    coord_map = dict(zip(nodes["node_label"], zip(nodes["lon"], nodes["lat"])))

    # ----------------------------------------------------
    # Q) LONGITUD DE LAS ARISTAS
    # ----------------------------------------------------

    edge_len = {}
    for child, p in parent.items():
        if p is None:
            continue
        if p in coord_map and child in coord_map:
            lon1, lat1 = coord_map[p]
            lon2, lat2 = coord_map[child]
            edge_len[(p, child)] = haversine_km(lon1, lat1, lon2, lat2)
        else:
            edge_len[(p, child)] = 0.0

    # ----------------------------------------------------
    # R) DISTANCIA DESDE ROOT
    # ----------------------------------------------------

    dist_from_root = {root: 0.0}
    for u in order:
        if u not in dist_from_root:
            continue
        for ch in children.get(u, []):
            dist_from_root[ch] = dist_from_root[u] + edge_len.get((u, ch), 0.0)

    reachable_nodes = list(dist_from_root.keys())

    # ----------------------------------------------------
    # S) KWH ACUMULADO POR SUBÁRBOL
    # ----------------------------------------------------

    kwh_map_complete = {lab: float(kwh_map.get(lab, 0.0)) for lab in parent.keys()}
    kwh_cum = {lab: kwh_map_complete.get(lab, 0.0) for lab in parent.keys()}

    for u in reversed(order):
        for ch in children.get(u, []):
            kwh_cum[u] += kwh_cum.get(ch, 0.0)

    # ----------------------------------------------------
    # T) RESULTADOS
    # ----------------------------------------------------

    return {
        "study_case": study_case,
        "grid": grid_gdf,
        "boundary": boundary_gdf_m,
        "poi": poi_gdf,
        "nodes": nodes,
        "edges": edges,
        "parent": parent,
        "children": children,
        "order": order,
        "dist_from_root": dist_from_root,
        "reachable_nodes": reachable_nodes,
        "kwh_map": kwh_map,
        "kwh_cum": kwh_cum,
        "total_kwh": total_kwh,
        "grid_bounds": {
            "minx": float(minx),
            "miny": float(miny),
            "nx": int(nx),
            "ny": int(ny),
            "cell_size": float(cell_size),
        },
        "crs_metric": CRS_METRIC,
    }


# ========================================================
# PROCESAR LOS DOS DISTRITOS
# ========================================================

results = {}
for study_case in study_cases:
    results[study_case] = process_study_case(study_case)


# ========================================================
# RESUMEN
# ========================================================

print()
print("=" * 70)
print("RESUMEN")
print("=" * 70)

for study_case in study_cases:
    results[study_case]["grid"][["cell_id", "ix", "iy", "kWh_total", "num_viviendas"]].to_csv(
        output_dir / f"cells_energy_{study_case.replace(' ', '_')}.csv", index=False)
    total = results[study_case]["total_kwh"]
    print(f"{study_case}: {total:,.2f} kWh")


# ========================================================
# FIGURA 1: MAPA DEL DISTRITO — CONSUMO POR CELDA
# ========================================================

def plot_district_map_2d(study_case, result, save=True):
    fig, ax = plt.subplots(figsize=(8, 8))

    grid_gdf = result["grid"]
    boundary_gdf_m = result["boundary"]
    poi_gdf = result["poi"]

    district_color = DISTRICT_COLORS[study_case]

    vals_pos = grid_gdf.loc[grid_gdf["kWh_total"] > 0, "kWh_total"].to_numpy()
    district_max = float(vals_pos.max()) if len(vals_pos) > 0 else 1.0

    COLOR_ZERO = hex_to_rgb01("#f7f7f5")
    COLOR_MAX = hex_to_rgb01(district_color)

    def color_from_value(v, dmax=district_max):
        if v is None or not np.isfinite(v) or v <= 0:
            return COLOR_ZERO
        t = v / dmax
        return lerp_rgb(COLOR_ZERO, COLOR_MAX, t)

    grid_gdf = grid_gdf.copy()
    grid_gdf["face_color"] = grid_gdf["kWh_total"].apply(color_from_value)

    grid_gdf.plot(
        ax=ax,
        color=grid_gdf["face_color"].tolist(),
        edgecolor="#bfbfbf",
        linewidth=0.4,
        zorder=2,
    )

    boundary_gdf_m.boundary.plot(
        ax=ax,
        color="#000000",
        linewidth=1.4,
        zorder=5,
    )

    boundary_geometry = boundary_gdf_m.geometry.iloc[0]
    poi_dentro = poi_gdf[poi_gdf.within(boundary_geometry)]

    ax.scatter(
        poi_dentro.geometry.x,
        poi_dentro.geometry.y,
        s=8,
        color="#2b2b2b",
        edgecolor="white",
        linewidth=0.3,
        alpha=0.35,
        zorder=6,
    )

    total_kwh = result["total_kwh"]
    ax.set_title(
        f"",
        fontsize=12.5,
    )

    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.grid(False)

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        f"gradient_{study_case}", ["#f7f7f5", district_color]
    )

    sm = mpl.cm.ScalarMappable(
        cmap=cmap, norm=mpl.colors.Normalize(vmin=0, vmax=district_max)
    )
    sm.set_array([])

    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cbar.outline.set_edgecolor("#4d4d4d")
    cbar.outline.set_linewidth(0.6)
    cbar.set_label("kWh per cell and day", fontsize=9.5)

    cbar.set_ticks([0, district_max / 2, district_max])
    cbar.set_ticklabels(["0", f"{district_max / 2:,.1f}", f"Max = {district_max:,.1f}"])

    fig.tight_layout()

    if save:
        out_path = output_dir / f"01_mapa_{study_case.replace(' ', '_')}.png"
        fig.savefig(out_path)
        print(f"[OK] Guardado: {out_path}")

    plt.show()


for study_case in study_cases:
    plot_district_map_2d(study_case, results[study_case])


# ========================================================
# FIGURA 1-3D: ALTURA -> kWh POR CELDA · COLOR -> Nº VIVIENDAS
# ========================================================

def plot_district_map_3d(
    study_case,
    result,
    save=True,
    max_height=KWH_MAX_HEIGHT,
    z_aspect=Z_AXIS_ASPECT,
    subdivision=MESH_SUBDIVISION,
    smooth_sigma=MESH_SMOOTH_SIGMA,
):

    grid_gdf = result["grid"]
    gb = result["grid_bounds"]
    district_color = DISTRICT_COLORS[study_case]

    nx, ny = gb["nx"], gb["ny"]
    minx, miny, cs = gb["minx"], gb["miny"], gb["cell_size"]

    Z_coarse = np.full((ny, nx), np.nan)
    C_coarse = np.full((ny, nx), np.nan)

    ix_arr = grid_gdf["ix"].to_numpy(dtype=int)
    iy_arr = grid_gdf["iy"].to_numpy(dtype=int)

    Z_coarse[iy_arr, ix_arr] = grid_gdf["kWh_total"].to_numpy(dtype=float)
    C_coarse[iy_arr, ix_arr] = grid_gdf["num_viviendas"].to_numpy(dtype=float)

    sub = max(1, int(subdivision))

    Z_fine = np.kron(Z_coarse, np.ones((sub, sub)))
    C_fine = np.kron(C_coarse, np.ones((sub, sub)))

    valid_fine = np.isfinite(Z_fine)

    Z_smooth = nan_aware_smooth(Z_fine, valid_fine, smooth_sigma)
    C_smooth = nan_aware_smooth(C_fine, valid_fine, smooth_sigma)

    fine_cs = cs / sub
    cx = minx + (np.arange(nx * sub) + 0.5) * fine_cs
    cy = miny + (np.arange(ny * sub) + 0.5) * fine_cs

    X, Y = np.meshgrid(cx, cy)

    vals_pos = Z_coarse[np.isfinite(Z_coarse) & (Z_coarse > 0)]
    district_kwh_max = float(vals_pos.max()) if vals_pos.size > 0 else 1.0

    if max_height is not None:
        Z_plot = np.clip(Z_smooth, 0, max_height)
        z_axis_limit = float(max_height)
    else:
        Z_plot = Z_smooth
        z_axis_limit = district_kwh_max

    Z_plot = np.where(valid_fine, Z_plot, np.nan)
    Zm = np.ma.masked_invalid(Z_plot)

    district_viv_max = float(np.nanmax(C_coarse)) if np.isfinite(np.nanmax(C_coarse)) else 1.0

    Cq = (
        C_smooth[:-1, :-1]
        + C_smooth[:-1, 1:]
        + C_smooth[1:, :-1]
        + C_smooth[1:, 1:]
    ) / 4.0

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        f"gradient3d_{study_case}", ["#f7f7f5", district_color]
    )

    norm = mpl.colors.Normalize(vmin=0, vmax=district_viv_max if district_viv_max > 0 else 1.0)

    facecolors = cmap(norm(Cq))
    facecolors[np.isnan(Cq)] = (0, 0, 0, 0)

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.plot_surface(
        X, Y, Zm,
        facecolors=facecolors,
        rstride=1,
        cstride=1,
        linewidth=0.0,
        antialiased=True,
        shade=False,
    )

    boundary_geom = result["boundary"].geometry.iloc[0]
    boundary_polys = [boundary_geom] if boundary_geom.geom_type == "Polygon" else list(boundary_geom.geoms)

    for poly in boundary_polys:
        bx, by = poly.exterior.xy
        bx, by = np.array(bx), np.array(by)
        bz = np.zeros_like(bx)

        ax.plot(
            bx, by, bz,
            color="black",
            linewidth=1.6,
            zorder=10,
        )

    # Coordenadas relativas a la esquina del barrio: en metros absolutos no se leen
    for axis, (low, high) in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
        step = 500 if high - low > 1500 else 200
        marks = np.arange(0, high - low, step)
        axis.set_ticks(low + marks, [f"{m:.0f}" for m in marks])
    ax.set_xlabel("West-east (m)", fontsize=10, labelpad=8)
    ax.set_ylabel("South-north (m)", fontsize=10, labelpad=8)

    zlabel = "Charging energy (kWh/day)"
    if max_height is not None:
        zlabel += f" (techo = {max_height:g})"

    ax.set_zlabel(zlabel, fontsize=10)
    ax.set_zlim(0, z_axis_limit if z_axis_limit > 0 else 1.0)
    ax.set_box_aspect((1, 1, z_aspect))

    ax.xaxis.pane.set_edgecolor("#d9d9d9")
    ax.yaxis.pane.set_edgecolor("#d9d9d9")
    ax.zaxis.pane.set_edgecolor("#d9d9d9")
    ax.xaxis.pane.set_alpha(0.3)
    ax.yaxis.pane.set_alpha(0.3)
    ax.zaxis.pane.set_alpha(0.3)

    ax.view_init(elev=35, azim=-60)

    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    cbar = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.16, shrink=0.6)
    cbar.outline.set_edgecolor("#4d4d4d")
    cbar.outline.set_linewidth(0.6)
    cbar.set_label("Number of dwellings per cell", fontsize=9.5)

    fig.tight_layout()

    if save:
        out_path = output_dir / f"02_mapa3d_{study_case.replace(' ', '_')}.png"
        fig.savefig(out_path)
        print(f"[OK] Guardado: {out_path}")

    plt.show()


for study_case in study_cases:
    plot_district_map_3d(
        study_case,
        results[study_case],
        max_height=KWH_MAX_HEIGHT,
        z_aspect=Z_AXIS_ASPECT,
        subdivision=MESH_SUBDIVISION,
        smooth_sigma=MESH_SMOOTH_SIGMA,
    )


# ========================================================
# FIGURA 2: PERFIL DE LA RED — CONSUMO ACUMULADO
# ========================================================

def plot_district_network_profile(study_case, result, save=True):
    fig, ax = plt.subplots(figsize=(9, 6.5))

    parent = result["parent"]
    kwh_cum = result["kwh_cum"]
    dist_from_root = result["dist_from_root"]
    reachable_nodes = result["reachable_nodes"]

    district_color = DISTRICT_COLORS[study_case]

    for child, p in parent.items():
        if p is None or p not in dist_from_root or child not in dist_from_root:
            continue

        x1 = dist_from_root[p]
        y1 = float(kwh_cum.get(p, 0.0))
        x2 = dist_from_root[child]
        y2 = float(kwh_cum.get(child, 0.0))

        ax.plot([x1, x2], [y1, y2], linewidth=1.3, color=district_color, alpha=0.8)

    xs = [dist_from_root[n] for n in reachable_nodes]
    ys = [float(kwh_cum.get(n, 0.0)) for n in reachable_nodes]

    ax.scatter(xs, ys, s=22, color=district_color, edgecolor="white", linewidth=0.5, zorder=3)

    texts = []
    for n in reachable_nodes:
        x = dist_from_root[n]
        y = float(kwh_cum.get(n, 0.0))
        n_short = n.replace("Node_", "")

        t = ax.text(
            x, y, n_short, fontsize=7.5, ha="center", va="bottom", color="#333333",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, boxstyle="round,pad=0.15"),
            zorder=4
        )
        texts.append(t)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    def bbox_tuple(text_obj):
        bb = text_obj.get_window_extent(renderer=renderer)
        return [bb.x0, bb.y0, bb.x1, bb.y1]

    def overlap(b1, b2, pad=2.0):
        return not (
            b1[2] + pad < b2[0] or b2[2] + pad < b1[0] or
            b1[3] + pad < b2[1] or b2[3] + pad < b1[1]
        )

    ref_disp = []
    for t in texts:
        x_data, y_data = t.get_position()
        x_disp, y_disp = ax.transData.transform((x_data, y_data))
        ref_disp.append([x_disp, y_disp])

    pos_disp = [p.copy() for p in ref_disp]

    for _ in range(200):
        moved = False
        for i, t in enumerate(texts):
            x_data, y_data = ax.transData.inverted().transform(pos_disp[i])
            t.set_position((x_data, y_data))

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bboxes = [bbox_tuple(t) for t in texts]

        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                b1, b2 = bboxes[i], bboxes[j]
                if not overlap(b1, b2, pad=1.35):
                    continue

                c1x, c1y = (b1[0] + b1[2]) * 0.5, (b1[1] + b1[3]) * 0.5
                c2x, c2y = (b2[0] + b2[2]) * 0.5, (b2[1] + b2[3]) * 0.5

                sign_y = 1.0 if c1y <= c2y else -1.0
                sign_x = 1.0 if c1x <= c2x else -1.0

                pos_disp[i][1] -= sign_y * 0.5
                pos_disp[j][1] += sign_y * 0.5
                pos_disp[i][0] -= sign_x * 0.5
                pos_disp[j][0] += sign_x * 0.5
                moved = True

        for i in range(len(texts)):
            pos_disp[i][0] += (ref_disp[i][0] - pos_disp[i][0]) * 0.06
            pos_disp[i][1] += (ref_disp[i][1] - pos_disp[i][1]) * 0.06

        if not moved:
            break

    for i, t in enumerate(texts):
        x_data, y_data = ax.transData.inverted().transform(pos_disp[i])
        t.set_position((x_data, y_data))

    ax.set_title(
        f"{study_case}\nPerfil de la red — consumo acumulado, escenarios s01–s10",
        fontsize=12.5,
    )
    ax.set_xlabel("Distancia acumulada desde la raíz [km]")
    ax.set_ylabel("kWh acumulado (subárbol)")
    ax.grid(True, alpha=0.5)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    ax.xaxis.set_major_locator(MaxNLocator(nbins=10))
    fig.tight_layout()

    if save:
        out_path = output_dir / f"03_perfil_red_{study_case.replace(' ', '_')}.png"
        fig.savefig(out_path)
        print(f"[OK] Guardado: {out_path}")

    plt.show()


if DIBUJAR_PERFIL_RED:
    for study_case in study_cases:
        plot_district_network_profile(study_case, results[study_case])


# ========================================================
# RESUMEN FINAL
# ========================================================

print()
print("=" * 70)
print("CONSUMO TOTAL POR DISTRITO")
print("=" * 70)

for study_case in study_cases:
    total_kwh = results[study_case]["total_kwh"]
    print(f"{study_case:20s}: {total_kwh:,.2f} kWh")

print("=" * 70)