"""Simulación de carga EV con agregación espacial por celdas del Grid JRC (100 m x 100 m).

VERSIÓN CON DIAGNÓSTICOS: además de la gráfica y el informe original, vuelca TODO lo necesario
para redactar la sección de resultados de red en un único archivo:

    results/figures_academic/charging_optimization/grid_results_summary.json

Para cada distrito se ejecutan dos modos (ver MODES):
  - "legacy":    reproduce el comportamiento del script original (para poder comparar).
  - "corrected": corrige tres problemas detectados en el original (ver comentarios [FIX-x]).

Información que se vuelca (clave JSON -> para qué sirve):
  districts.<d>.fleet                 nº de EV, penetración, batería, SoC inicial, consumo diario
  districts.<d>.diagnostics           etiquetas leídas, calidad de los datos, celdas de la rejilla
  districts.<d>.arrivals/departures   matriz día x hora de llegadas/salidas (explica picos)
  modes.<m>.optimizer                 definición y resultado de la optimización del retraso
  modes.<m>.baseline / optimized      métricas de potencia, normalizadas, balance de energía,
                                      sesiones retrasadas/omitidas, SoC a la salida, estadísticos por celda
  modes.<m>.comparison                reducción de pico, factor de carga, diferencia de energía
  modes.<m>.stochastic_check          variabilidad del resultado optimizado con N semillas distintas
  modes.<m>.sweep                     barrido (mu, sigma) del pico y de la energía no servida
  modes.<m>.profiles                  perfiles horarios (168 h) para rehacer la figura

Uso: ejecutar y enviar grid_results_summary.json (las figuras PNG/PDF se guardan en la misma carpeta).
"""

import json
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask
from scipy.optimize import differential_evolution
from shapely.geometry import Polygon, box

MJ_TO_KWH = 1.0 / 3.6

DAY_MAP = {"Mo": 0, "Tu": 1, "To": 1, "We": 2, "Th": 3, "Fr": 4, "Sa": 5, "Su": 6}
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# ========================================================
# CONFIGURACIÓN GENERAL Y RUTAS
# ========================================================

project_root = Path(r"C:/Users/asier.divasson/Documents/GitHub/CogniCity")
tif_path = Path(
    r"C:\Users\asier.divasson\Documents\GitHub\SUMODO\planet_data\JRC-ESTAT_Census_Population_2021_100m.tif"
)

study_cases = ["Kanaleneiland", "Oog in Al"]
scenarios = [f"s{i:02d}" for i in range(1, 11)]  # s01..s10
archetype_folder = "PC_electric"
population_scenario = "s01"

# Hogares por distrito (AlleCijfers 2025, los de la Sec. 2 del artículo). Sirven para normalizar.
# OJO: el polígono de get_boundary() puede no coincidir con el barrio completo.
HOUSEHOLDS = {"Kanaleneiland": 8870, "Oog in Al": 1535}

N_DAYS = 7
TOTAL_HOURS = N_DAYS * 24  # 168
WARMUP_HOURS = 48
WINDOW_DAYS = (TOTAL_HOURS - WARMUP_HOURS) // 24  # 5 (Wed..Sun)
CRS_WGS84 = "EPSG:4326"

# Parámetros de carga (los mismos del script original)
P_CHARGE_KW = 3.7
SOC_TARGET = 0.80
SOC_PRIORITY = 0.50  # por debajo de este SoC el agente carga sin retraso
SOC_MIN_DEPARTURE = 0.50  # umbral para contar salidas "con poca batería"
BATT_MEAN, BATT_STD, BATT_MIN, BATT_MAX = 60.0, 10.0, 30.0, 100.0
SOC0_LOW, SOC0_HIGH = 0.50, 0.80
BATT_SEED = 123

# Optimización del retraso (mismos valores del original)
DE_BOUNDS = [(0, 23), (0, 12)]
DE_MAXITER = 15
DE_POPSIZE = 5
DE_SEED = 412
SIM_SEED = 1234  # semilla usada en la optimización y en la curva "oficial"

# Restricción de factibilidad (solo modo corrected): fracción máxima de salidas con SoC < SOC_MIN_DEPARTURE
MAX_UNMET_SHARE = 0.01
PENALTY_KW = 1e6

# Verificación estocástica y barrido de (mu, sigma)
N_EVAL_SEEDS = 20
RUN_SWEEP = True
SWEEP_MU = list(range(0, 24, 2))
SWEEP_SIGMA = [0, 3, 6, 9, 12]

# Modos de ejecución
#  home_in="first"         : hora de llegada = primera franja Home_in del día (igual que el original)
#  real_departure          : [FIX-1] la ventana de carga termina en la siguiente salida real (Home_out),
#                            no 24 h después de la llegada (el original permitía 24 h de ventana)
#  credit_partial_soc      : [FIX-2] una sesión parcial suma la energía realmente entregada al SoC
#                            (el original solo actualizaba el SoC si la sesión se completaba -> energía "perdida")
#  fix_last_hour           : [FIX-3] corrige el recorte de la última hora también cuando termina en el horizonte
#  scenario_agg            : "sum" = suma de s01..s10 (original); "mean" = media por réplica
#                            CONFIRMAR qué representan s01..s10 (réplicas -> mean; si no, revisar)
#  feasibility_constraint  : penaliza retrasos que dejen vehículos sin batería a la salida
MODES = {
    "legacy": dict(
        real_departure=False,
        credit_partial_soc=False,
        fix_last_hour=False,
        scenario_agg="sum",
        feasibility_constraint=False,
    ),
    "corrected": dict(
        real_departure=True,
        credit_partial_soc=True,
        fix_last_hour=True,
        scenario_agg="mean",
        feasibility_constraint=True,
    ),
}

output_dir = project_root / "results" / "figures_academic" / "charging_optimization"
output_dir.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 11,
        "axes.labelsize": 11,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "axes.grid": True,
        "grid.color": "#d9d9d9",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.6,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "legend.frameon": False,
    }
)


# ========================================================
# FUNCIONES ESPACIALES Y DELIMITACIÓN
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
    return Polygon([(lon, lat) for lat, lon in boundary_latlon])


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


def parse_hour(timestr: str) -> int:
    return int(str(timestr).split(":")[0])


def to_py(o):
    """Convierte a tipos serializables en JSON (NaN -> None, redondeo a 4 decimales)."""
    if isinstance(o, dict):
        return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_py(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return round(v, 4) if np.isfinite(v) else None
    return o


# ========================================================
# EXTRACCIÓN DE CELDAS DEL RASTER JRC (.TIF)
# ========================================================


def extract_tif_grid_cells(tif_file: Path, boundary_wgs84: Polygon):
    if not tif_file.exists():
        raise FileNotFoundError(f"No se encontró el archivo TIF en: {tif_file}")

    with rasterio.open(tif_file) as src:
        raster_crs = src.crs
        gdf_boundary = gpd.GeoDataFrame(geometry=[boundary_wgs84], crs=CRS_WGS84).to_crs(raster_crs)
        boundary_tif_crs = gdf_boundary.geometry.iloc[0]
        nodata_val = src.nodata if src.nodata is not None else -9999
        out_image, out_transform = mask(src, [boundary_tif_crs], crop=True, nodata=nodata_val)

        _, height, width = out_image.shape
        cells, cell_ids = [], []
        for row in range(height):
            for col in range(width):
                x0, y0 = out_transform * (col, row)
                x1, y1 = out_transform * (col + 1, row + 1)
                pixel_box = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
                if pixel_box.intersects(boundary_tif_crs):
                    cells.append(pixel_box)
                    cell_ids.append(f"jrc_cell_{row}_{col}")

        grid_gdf = gpd.GeoDataFrame({"cell_id": cell_ids, "geometry": cells}, crs=raster_crs)
        return grid_gdf, raster_crs


# ========================================================
# CARGA DE AGENTES, ASIGNACIÓN EDIFICIO -> CELDA Y DIAGNÓSTICOS DE DATOS
# ========================================================


def load_agents_with_spatial_grid(project_root, tif_path, study_case, scenarios, archetype="PC_electric"):
    pop_path = project_root / "data" / population_scenario / study_case / "population" / "pop_building.parquet"
    pop_building = pd.read_parquet(pop_path)[["osm_id", "lat", "lon"]].dropna()
    pop_building["osm_id"] = pop_building["osm_id"].apply(normalize_id)

    boundary_poly = get_boundary(study_case)
    grid_gdf, raster_crs = extract_tif_grid_cells(tif_path, boundary_poly)

    buildings_gdf = gpd.GeoDataFrame(
        pop_building,
        geometry=gpd.points_from_xy(pop_building["lon"], pop_building["lat"]),
        crs=CRS_WGS84,
    ).to_crs(raster_crs)
    joined = gpd.sjoin(buildings_gdf, grid_gdf[["cell_id", "geometry"]], predicate="within", how="left")
    building_to_cell = joined.groupby("osm_id")["cell_id"].first().to_dict()

    excel_filename = f"{study_case}_schedule_vehicle_quantified_24.xlsx"
    dfs, loaded = [], []
    for scenario in scenarios:
        excel_path = project_root / "results" / scenario / excel_filename
        if not excel_path.exists():
            continue
        df_sc = pd.read_excel(excel_path)
        df_sc.columns = [c.strip() for c in df_sc.columns]
        df_sc = df_sc[df_sc["archetype"] == archetype].copy()
        df_sc["scenario"] = scenario
        dfs.append(df_sc)
        loaded.append(scenario)
    if not dfs:
        raise FileNotFoundError(f"No se encontraron datos para {study_case}.")

    df = pd.concat(dfs, ignore_index=True)
    diag = {
        "scenarios_loaded": loaded,
        "n_grid_cells": int(len(grid_gdf)),
        "n_buildings_in_population_file": int(len(pop_building)),
        "n_buildings_mapped_to_cell": int(sum(pd.notna(c) for c in building_to_cell.values())),
        "rows_total": int(len(df)),
        "columns": list(df.columns),
    }

    df["hour"] = df["time_slot"].apply(parse_hour)
    df["day_idx"] = df["day"].astype(str).str.strip().map(DAY_MAP)
    diag["unique_day_labels"] = sorted(df["day"].astype(str).str.strip().unique().tolist())
    diag["rows_unknown_day_dropped"] = int(df["day_idx"].isna().sum())
    diag["todo_label_counts"] = {str(k): int(v) for k, v in df["todo"].value_counts().items()}
    df = df.dropna(subset=["day_idx"]).copy()
    df["day_idx"] = df["day_idx"].astype(int)

    building_col = "osm_id" if "osm_id" in df.columns else "building_id"
    df["building_norm"] = df[building_col].apply(normalize_id)
    keys = ["scenario", "agent", "day_idx"]
    df = df.sort_values(keys + ["hour"])

    # Diagnóstico: ¿mjkm en Home_in es el consumo acumulado del día?
    df["_mj_day_max"] = df.groupby(keys)["mjkm"].transform("max")
    home_in = df[df["todo"] == "Home_in"].copy()
    first_home_in = home_in.drop_duplicates(subset=keys, keep="first")
    diag["home_in_rows_per_agent_day_mean"] = float(home_in.groupby(keys).size().mean()) if len(home_in) else None
    diag["share_home_in_mjkm_equals_day_max"] = (
        float(np.isclose(first_home_in["mjkm"], first_home_in["_mj_day_max"]).mean()) if len(first_home_in) else None
    )

    daily = first_home_in[keys + ["hour", "mjkm", "building_norm"]].rename(
        columns={"hour": "start_hour", "mjkm": "mj_consumed_at_marker"}
    )
    daily["e_daily_kwh"] = daily["mj_consumed_at_marker"] * MJ_TO_KWH
    daily["agent"] = daily["scenario"].astype(str) + "_" + daily["agent"].astype(str)
    daily["cell_id"] = daily["building_norm"].map(building_to_cell).fillna("cell_unassigned")

    # Salidas reales: primera franja del día que no es "en casa"
    away = df[~df["todo"].isin(["Home_out", "Home_in", "Home"])]
    dep = away.groupby(keys, as_index=False)["hour"].min().rename(columns={"hour": "dep_hour"})
    dep["agent"] = dep["scenario"].astype(str) + "_" + dep["agent"].astype(str)

    m = daily.merge(dep[["agent", "day_idx", "dep_hour"]], on=["agent", "day_idx"], how="left")
    diag["share_arrival_days_with_departure"] = float(m["dep_hour"].notna().mean())
    diag["share_departure_before_arrival"] = float((m["dep_hour"] < m["start_hour"]).mean())
    diag["arrival_hour_mean"] = float(daily["start_hour"].mean())
    diag["n_nan_energy_rows"] = int(daily["e_daily_kwh"].isna().sum())

    daily = daily[["agent", "scenario", "day_idx", "start_hour", "e_daily_kwh", "cell_id"]]
    return daily, dep[["agent", "day_idx", "dep_hour"]], diag


def assign_battery_and_initial_soc(agents_df: pd.DataFrame, seed: int = BATT_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = agents_df.copy()
    unique_agents = out["agent"].unique()
    batt = np.clip(rng.normal(BATT_MEAN, BATT_STD, size=len(unique_agents)), BATT_MIN, BATT_MAX)
    soc0 = rng.uniform(SOC0_LOW, SOC0_HIGH, size=len(unique_agents))
    out["battery_kwh"] = out["agent"].map(dict(zip(unique_agents, batt)))
    out["soc0"] = out["agent"].map(dict(zip(unique_agents, soc0)))
    return out


def build_agent_tables(agents_df, dep_df, n_days=N_DAYS):
    """Convierte el DataFrame en tablas numpy por vehículo (mucho más rápido que .loc en cada día)."""
    valid = agents_df[agents_df["cell_id"] != "cell_unassigned"]
    dep_lookup = {(a, int(d)): int(h) for a, d, h in dep_df[["agent", "day_idx", "dep_hour"]].itertuples(index=False)}
    tables = []
    for agent, g in valid.groupby("agent"):  # mismo orden que el original (afecta a la secuencia aleatoria)
        arr = np.full(n_days, -1, dtype=int)
        e = np.zeros(n_days)
        dep = np.full(n_days, -1, dtype=int)
        for d, h, ek in zip(g["day_idx"], g["start_hour"], g["e_daily_kwh"]):
            d = int(d)
            if 0 <= d < n_days and arr[d] < 0:
                arr[d] = min(int(h), 23)
                e[d] = 0.0 if pd.isna(ek) else float(ek)
        for d in range(n_days):
            dep[d] = dep_lookup.get((agent, d), -1)
        first = g.iloc[0]
        tables.append(
            {
                "agent": agent,
                "scenario": str(first["scenario"]),
                "cell": first["cell_id"],
                "batt": float(first["battery_kwh"]),
                "soc0": float(first["soc0"]),
                "arr": arr,
                "e": e,
                "dep": dep,
            }
        )
    if not tables:
        raise ValueError("Ningún vehículo quedó asignado a una celda de la rejilla.")
    return tables


# ========================================================
# SIMULACIÓN
# ========================================================
# cnt: 0 sesiones | 1 retrasadas (delay>0) | 2 forzadas sin retraso por SoC<prioridad | 3 omitidas (inicio >= salida)
#      4 incompletas | 5 salidas contabilizadas | 6 salidas con SoC<SOC_MIN | 7 salidas con SoC<objetivo
# eng: 0 consumida | 1 entregada | 2 energía almacenada inicial | 3 energía almacenada final
#      4 no servida por truncamiento del horizonte | 5 no servida por salida del vehículo


def simulate_agent(tb, p_kw, n_days, soc_target, mu, sigma, rng, cfg, cnt, eng):
    horizon = n_days * 24
    power = np.zeros(horizon)
    batt = tb["batt"]
    soc = tb["soc0"]
    eng[2] += soc * batt
    delayed_mode = not (mu == 0 and sigma == 0)

    for d in range(n_days):
        h_arr = tb["arr"][d]
        if h_arr < 0:
            continue
        t_arr = d * 24 + h_arr
        if t_arr >= horizon:
            break

        if cfg["real_departure"]:
            t_depart, has_next = horizon, False
            for d2 in range(d + 1, n_days):
                if tb["dep"][d2] >= 0:
                    t_depart, has_next = d2 * 24 + tb["dep"][d2], True
                    break
        else:  # original: 24 h de ventana
            t_depart, has_next = (d + 1) * 24 + h_arr, True

        e_daily = tb["e"][d]
        eng[0] += min(e_daily, soc * batt)
        soc = max(soc - e_daily / batt, 0.0)
        e_need = max(0.0, (soc_target - soc) * batt)

        if e_need > 0:
            cnt[0] += 1
            if soc < SOC_PRIORITY or not delayed_mode:
                delay = 0
                if delayed_mode:
                    cnt[2] += 1
            else:
                delay = int(max(0, rng.normal(mu, sigma)))
                if delay > 0:
                    cnt[1] += 1

            t_start = t_arr + delay
            added = 0.0
            if t_start >= t_depart:
                cnt[3] += 1
            else:
                duration = int(np.ceil(e_need / p_kw))
                end_charge = min(t_start + duration, min(t_depart, horizon))
                if end_charge > t_start:
                    steps = end_charge - t_start
                    added = min(e_need, steps * p_kw)
                    power[t_start:end_charge] += p_kw
                    over = steps * p_kw - added
                    if over > 0 and (end_charge < horizon or cfg["fix_last_hour"]):
                        power[end_charge - 1] -= over

            if added < e_need - 1e-9:
                cnt[4] += 1
                if t_depart >= horizon:
                    eng[4] += e_need - added
                else:
                    eng[5] += e_need - added
            eng[1] += added

            if cfg["credit_partial_soc"]:
                soc = min(soc + added / batt, soc_target)
            elif e_need - added <= 0:  # original: solo se actualiza si la sesión se completa
                soc = soc_target

        if has_next:
            cnt[5] += 1
            if soc < SOC_MIN_DEPARTURE - 1e-9:
                cnt[6] += 1
            if soc < soc_target - 1e-6:
                cnt[7] += 1

    eng[3] += soc * batt
    return power


def run_fleet(tables, cfg, mu, sigma, seed, collect=False, p_kw=P_CHARGE_KW, soc_target=SOC_TARGET):
    horizon = N_DAYS * 24
    rng = np.random.default_rng(seed)
    fleet = np.zeros(horizon)
    cnt, eng = np.zeros(8), np.zeros(6)
    out = {"cnt": cnt, "eng": eng}
    if collect:
        cell_power, scen_power, n_chg = {}, {}, np.zeros(horizon)
    for tb in tables:
        p = simulate_agent(tb, p_kw, N_DAYS, soc_target, mu, sigma, rng, cfg, cnt, eng)
        fleet += p
        if collect:
            cell_power.setdefault(tb["cell"], np.zeros(horizon))
            cell_power[tb["cell"]] += p
            scen_power.setdefault(tb["scenario"], np.zeros(horizon))
            scen_power[tb["scenario"]] += p
            n_chg += p > 1e-9
    out["fleet"] = fleet
    if collect:
        out.update(cell_power=cell_power, scen_power=scen_power, n_chg=n_chg)
    return out


def optimize_delay(tables, cfg, max_unmet):
    def objective(params):
        r = run_fleet(tables, cfg, float(params[0]), float(params[1]), SIM_SEED)
        value = r["fleet"][WARMUP_HOURS:].max()
        if cfg["feasibility_constraint"]:
            unmet = r["cnt"][6] / max(r["cnt"][5], 1)
            value += PENALTY_KW * max(0.0, unmet - max_unmet)
        return value

    return differential_evolution(
        objective, bounds=DE_BOUNDS, maxiter=DE_MAXITER, popsize=DE_POPSIZE, seed=DE_SEED, disp=False
    )


# ========================================================
# MÉTRICAS
# ========================================================


def window_metrics(fleet, warmup=WARMUP_HOURS):
    post = fleet[warmup:]
    hours = np.arange(warmup, len(fleet))
    i = int(np.argmax(post))
    order = np.argsort(post)[::-1][:5]
    mean = float(post.mean())
    peak = float(post[i])
    return {
        "peak_kw": peak,
        "peak_hour_abs": int(hours[i]),
        "peak_day": DAY_NAMES[int(hours[i]) // 24],
        "peak_hour_of_day": int(hours[i]) % 24,
        "min_kw": float(post.min()),
        "mean_kw": mean,
        "p95_kw": float(np.percentile(post, 95)),
        "energy_window_kwh": float(post.sum()),
        "load_factor_pct": mean / peak * 100 if peak > 0 else 0.0,
        "top5_peaks": [
            {
                "hour_abs": int(hours[j]),
                "day": DAY_NAMES[int(hours[j]) // 24],
                "hour_of_day": int(hours[j]) % 24,
                "kw": float(post[j]),
            }
            for j in order
        ],
        "daily_energy_window_kwh": post.reshape(-1, 24).sum(axis=1).tolist(),
        "daily_peak_window_kw": post.reshape(-1, 24).max(axis=1).tolist(),
        "window_days": [DAY_NAMES[(warmup // 24) + k] for k in range(len(post) // 24)],
    }


def cell_stats(cell_power, scale):
    ids = list(cell_power)
    arr = np.array([cell_power[c][WARMUP_HOURS:] * scale for c in ids])
    peaks, energy = arr.max(axis=1), arr.sum(axis=1)
    k10 = max(1, int(np.ceil(0.1 * len(ids))))
    total_e = energy.sum()
    return {
        "n_cells_with_ev": len(ids),
        "cell_peak_max_kw": float(peaks.max()),
        "cell_peak_p50_kw": float(np.percentile(peaks, 50)),
        "cell_peak_p90_kw": float(np.percentile(peaks, 90)),
        "cell_peak_mean_kw": float(peaks.mean()),
        "peak_cell_id": ids[int(np.argmax(peaks))],
        "top10pct_cells_energy_share": float(np.sort(energy)[::-1][:k10].sum() / total_e) if total_e > 0 else None,
        "district_peak_over_sum_cell_peaks": float(arr.sum(axis=0).max() / peaks.sum()) if peaks.sum() > 0 else None,
    }


def summarize_run(r, scale, n_ev_eff, households, arr_m):
    fleet = r["fleet"] * scale
    m = window_metrics(fleet)
    cnt, eng = r["cnt"], r["eng"]
    sessions, dep_tot = max(cnt[0], 1), max(cnt[5], 1)
    pk_d, pk_h = m["peak_hour_abs"] // 24, m["peak_hour_abs"] % 24
    m.update(
        {
            "peak_kw_per_ev": m["peak_kw"] / n_ev_eff,
            "peak_kw_per_100_households": (m["peak_kw"] / households * 100) if households else None,
            "coincidence_factor": m["peak_kw"] / (n_ev_eff * P_CHARGE_KW),
            "energy_per_ev_per_day_window_kwh": m["energy_window_kwh"] / (n_ev_eff * WINDOW_DAYS),
            "n_charging_at_peak_hour": float(r["n_chg"][m["peak_hour_abs"]] * scale),
            "arrivals_in_peak_hour": float(arr_m[pk_d, pk_h] * scale),
            "energy_total_horizon_delivered_kwh": float(eng[1] * scale),
            "energy_total_horizon_consumed_kwh": float(eng[0] * scale),
            "energy_balance_residual_kwh": float((eng[1] - eng[0] - (eng[3] - eng[2])) * scale),
            "energy_unmet_truncated_by_horizon_kwh": float(eng[4] * scale),
            "energy_unmet_due_to_departure_kwh": float(eng[5] * scale),
            "sessions": float(cnt[0]),
            "share_sessions_delayed": float(cnt[1] / sessions),
            "share_sessions_forced_immediate_low_soc": float(cnt[2] / sessions),
            "share_sessions_skipped": float(cnt[3] / sessions),
            "share_sessions_incomplete": float(cnt[4] / sessions),
            "share_departures_soc_below_min": float(cnt[6] / dep_tot),
            "share_departures_soc_below_target": float(cnt[7] / dep_tot),
            "per_scenario_peak_kw_unscaled": {s: float(p[WARMUP_HOURS:].max()) for s, p in r["scen_power"].items()},
            "cells": cell_stats(r["cell_power"], scale),
        }
    )
    return m


def compare(b, o):
    return {
        "peak_reduction_kw": b["peak_kw"] - o["peak_kw"],
        "peak_reduction_pct": (b["peak_kw"] - o["peak_kw"]) / b["peak_kw"] * 100 if b["peak_kw"] > 0 else None,
        "load_factor_gain_pp": o["load_factor_pct"] - b["load_factor_pct"],
        "energy_window_diff_kwh": o["energy_window_kwh"] - b["energy_window_kwh"],
        "energy_window_diff_pct": (o["energy_window_kwh"] - b["energy_window_kwh"]) / b["energy_window_kwh"] * 100
        if b["energy_window_kwh"] > 0
        else None,
        "energy_total_horizon_diff_kwh": o["energy_total_horizon_delivered_kwh"] - b["energy_total_horizon_delivered_kwh"],
        "peak_to_mean_ratio_baseline": b["peak_kw"] / b["mean_kw"] if b["mean_kw"] > 0 else None,
        "cell_peak_p90_reduction_pct": (
            (b["cells"]["cell_peak_p90_kw"] - o["cells"]["cell_peak_p90_kw"]) / b["cells"]["cell_peak_p90_kw"] * 100
            if b["cells"]["cell_peak_p90_kw"] > 0
            else None
        ),
        "cell_peak_max_reduction_pct": (
            (b["cells"]["cell_peak_max_kw"] - o["cells"]["cell_peak_max_kw"]) / b["cells"]["cell_peak_max_kw"] * 100
            if b["cells"]["cell_peak_max_kw"] > 0
            else None
        ),
    }


def evaluate_seeds(tables, cfg, mu, sigma, scale):
    peaks, lfs, energies, unmet = [], [], [], []
    for k in range(N_EVAL_SEEDS):
        r = run_fleet(tables, cfg, mu, sigma, SIM_SEED + 1 + k)
        m = window_metrics(r["fleet"] * scale)
        peaks.append(m["peak_kw"])
        lfs.append(m["load_factor_pct"])
        energies.append(m["energy_window_kwh"])
        unmet.append(r["cnt"][6] / max(r["cnt"][5], 1))

    def stat(x):
        x = np.asarray(x)
        return {"mean": float(x.mean()), "std": float(x.std(ddof=1)), "min": float(x.min()), "max": float(x.max())}

    return {
        "n_seeds": N_EVAL_SEEDS,
        "peak_kw": stat(peaks),
        "load_factor_pct": stat(lfs),
        "energy_window_kwh": stat(energies),
        "share_departures_soc_below_min": stat(unmet),
    }


def delay_sweep(tables, cfg, scale):
    rows = []
    for mu in SWEEP_MU:
        for sg in SWEEP_SIGMA:
            r = run_fleet(tables, cfg, float(mu), float(sg), SIM_SEED)
            post = r["fleet"][WARMUP_HOURS:] * scale
            rows.append(
                {
                    "mu": mu,
                    "sigma": sg,
                    "peak_kw": float(post.max()),
                    "energy_window_kwh": float(post.sum()),
                    "share_departures_soc_below_min": float(r["cnt"][6] / max(r["cnt"][5], 1)),
                    "share_sessions_skipped": float(r["cnt"][3] / max(r["cnt"][0], 1)),
                }
            )
    return rows


def describe_fleet(agents_df, tables, households, n_scen, arr_m, dep_m):
    n_total = int(agents_df["agent"].nunique())
    n_asg = len(tables)
    per_scen = pd.Series([t["scenario"] for t in tables]).value_counts().sort_index().to_dict()
    batt = np.array([t["batt"] for t in tables])
    soc0 = np.array([t["soc0"] for t in tables])
    e_all = np.concatenate([t["e"][t["arr"] >= 0] for t in tables])
    arrivals_per_ev = float(np.mean([(t["arr"] >= 0).sum() for t in tables]))

    def stat(x):
        x = np.asarray(x, dtype=float)
        return {
            "mean": float(np.mean(x)),
            "std": float(np.std(x)),
            "min": float(np.min(x)),
            "p50": float(np.median(x)),
            "p90": float(np.percentile(x, 90)),
            "max": float(np.max(x)),
        }

    return {
        "n_scenarios_loaded": n_scen,
        "n_ev_total_all_scenarios": n_total,
        "n_ev_assigned_to_cell": n_asg,
        "n_ev_unassigned_dropped": n_total - n_asg,
        "n_ev_assigned_per_scenario": per_scen,
        "n_ev_mean_per_scenario": n_asg / n_scen,
        "households": households,
        "ev_per_100_households_per_scenario": (n_asg / n_scen / households * 100) if households else None,
        "ev_per_100_households_sum_of_scenarios": (n_asg / households * 100) if households else None,
        "charger_power_kw": P_CHARGE_KW,
        "soc_target": SOC_TARGET,
        "soc_priority": SOC_PRIORITY,
        "soc_min_departure": SOC_MIN_DEPARTURE,
        "battery_kwh": stat(batt),
        "soc0": stat(soc0),
        "daily_driving_energy_kwh_per_arrival_day": stat(e_all) if len(e_all) else None,
        "arrival_days_per_ev_per_week": arrivals_per_ev,
        "total_arrival_days": int(arr_m.sum()),
    }


# ========================================================
# FIGURA
# ========================================================


def plot_comparison(study_case, mode, fleet_base, fleet_opt, mu, sigma):
    fig, ax = plt.subplots(figsize=(11, 3.6))
    hours = np.arange(TOTAL_HOURS)
    ax.axvspan(0, WARMUP_HOURS, color="#888888", alpha=0.15, label=f"Warm-up ({WARMUP_HOURS} h, excluded)")
    ax.plot(hours, fleet_base, color="#7B241C", linewidth=2.0, label="Uncontrolled (immediate charging)")
    ax.plot(
        hours,
        fleet_opt,
        color="#1F618D",
        linewidth=2.0,
        linestyle="--",
        label=f"Distributed delay ($\\mu={mu:.1f}$ h, $\\sigma={sigma:.1f}$ h)",
    )
    ax.set_xticks(np.arange(0, TOTAL_HOURS + 1, 24))
    ax.set_xticklabels(DAY_NAMES + [""])
    ax.set_xlabel("Simulated day (ticks at 00:00)")
    ax.set_ylabel("District charging power (kW)")
    ax.set_xlim(0, TOTAL_HOURS)
    ax.legend(loc="upper left", ncol=3)
    fig.tight_layout()
    stem = output_dir / f"ev_charging_comparison_{study_case.replace(' ', '_')}_{mode}"
    fig.savefig(f"{stem}.png")
    fig.savefig(f"{stem}.pdf")
    plt.close(fig)
    print(f"[OK] Figura guardada en: {stem}.png/.pdf")


# ========================================================
# EJECUCIÓN PRINCIPAL
# ========================================================

if __name__ == "__main__":
    results = {
        "config": {
            "P_CHARGE_KW": P_CHARGE_KW,
            "SOC_TARGET": SOC_TARGET,
            "SOC_PRIORITY": SOC_PRIORITY,
            "SOC_MIN_DEPARTURE": SOC_MIN_DEPARTURE,
            "BATTERY_NORMAL_MEAN_STD_MIN_MAX": [BATT_MEAN, BATT_STD, BATT_MIN, BATT_MAX],
            "SOC0_UNIFORM": [SOC0_LOW, SOC0_HIGH],
            "N_DAYS": N_DAYS,
            "WARMUP_HOURS": WARMUP_HOURS,
            "DE": {"bounds": DE_BOUNDS, "maxiter": DE_MAXITER, "popsize": DE_POPSIZE, "seed": DE_SEED},
            "SIM_SEED": SIM_SEED,
            "MAX_UNMET_SHARE": MAX_UNMET_SHARE,
            "MODES": MODES,
            "delay_rule": (
                "Por sesión de carga con SoC>=SOC_PRIORITY: delay = int(max(0, N(mu, sigma))) horas desde la llegada; "
                "si SoC<SOC_PRIORITY la carga es inmediata; si el inicio retrasado >= salida la sesión se omite. "
                "Potencia constante P_CHARGE_KW hasta alcanzar SOC_TARGET o la salida."
            ),
        },
        "districts": {},
    }

    for study_case in study_cases:
        print(f"\n[INFO] === {study_case} ===")
        agents_df, dep_df, diag = load_agents_with_spatial_grid(
            project_root, tif_path, study_case, scenarios, archetype_folder
        )
        agents_df = assign_battery_and_initial_soc(agents_df)
        tables = build_agent_tables(agents_df, dep_df)

        n_scen = len(diag["scenarios_loaded"])
        households = HOUSEHOLDS.get(study_case)
        arr_m = np.zeros((N_DAYS, 24), dtype=int)
        dep_m = np.zeros((N_DAYS, 24), dtype=int)
        for tb in tables:
            for d in range(N_DAYS):
                if tb["arr"][d] >= 0:
                    arr_m[d, tb["arr"][d]] += 1
                if tb["dep"][d] >= 0:
                    dep_m[d, min(tb["dep"][d], 23)] += 1

        district = {
            "diagnostics": diag,
            "fleet": describe_fleet(agents_df, tables, households, n_scen, arr_m, dep_m),
            "arrivals_day_by_hour_sum_over_scenarios": arr_m.tolist(),
            "departures_day_by_hour_sum_over_scenarios": dep_m.tolist(),
            "modes": {},
        }

        for mode_name, cfg in MODES.items():
            print(f"[INFO] Modo {mode_name}: baseline...")
            scale = 1.0 / n_scen if cfg["scenario_agg"] == "mean" else 1.0
            n_ev_eff = len(tables) * scale

            r_base = run_fleet(tables, cfg, 0.0, 0.0, SIM_SEED, collect=True)
            base_unmet = r_base["cnt"][6] / max(r_base["cnt"][5], 1)
            max_unmet = max(MAX_UNMET_SHARE, float(base_unmet))

            print(f"[INFO] Modo {mode_name}: optimización evolutiva...")
            res = optimize_delay(tables, cfg, max_unmet)
            mu, sigma = float(res.x[0]), float(res.x[1])

            print(f"[INFO] Modo {mode_name}: curva optimizada (mu={mu:.2f}, sigma={sigma:.2f})...")
            r_opt = run_fleet(tables, cfg, mu, sigma, SIM_SEED, collect=True)

            s_base = summarize_run(r_base, scale, n_ev_eff, households, arr_m)
            s_opt = summarize_run(r_opt, scale, n_ev_eff, households, arr_m)

            print(f"[INFO] Modo {mode_name}: {N_EVAL_SEEDS} semillas...")
            stoch = evaluate_seeds(tables, cfg, mu, sigma, scale)
            sweep = delay_sweep(tables, cfg, scale) if RUN_SWEEP else None

            plot_comparison(study_case, mode_name, r_base["fleet"] * scale, r_opt["fleet"] * scale, mu, sigma)

            district["modes"][mode_name] = {
                "config": cfg,
                "scale_applied_to_sum_of_scenarios": scale,
                "n_ev_effective": n_ev_eff,
                "optimizer": {
                    "mu_h": mu,
                    "sigma_h": sigma,
                    "objective_value": float(res.fun),
                    "nfev": int(res.nfev),
                    "success": bool(res.success),
                    "message": str(res.message),
                    "baseline_share_departures_soc_below_min": float(base_unmet),
                    "max_unmet_share_allowed": max_unmet if cfg["feasibility_constraint"] else None,
                },
                "baseline": s_base,
                "optimized": s_opt,
                "comparison": compare(s_base, s_opt),
                "stochastic_check": stoch,
                "sweep": sweep,
                "profiles": {
                    "baseline_kw": np.round(r_base["fleet"] * scale, 2),
                    "optimized_kw": np.round(r_opt["fleet"] * scale, 2),
                },
            }

            b, o, c = s_base, s_opt, district["modes"][mode_name]["comparison"]
            print(
                f"\n--- {study_case} | {mode_name} ---\n"
                f"  EV efectivos: {n_ev_eff:.0f}  (penetración {district['fleet']['ev_per_100_households_per_scenario']:.1f} EV/100 hogares)\n"
                f"  Pico base: {b['peak_kw']:.1f} kW ({b['peak_day']} {b['peak_hour_of_day']}:00, "
                f"{b['arrivals_in_peak_hour']:.0f} llegadas esa hora, {b['n_charging_at_peak_hour']:.0f} EV cargando)\n"
                f"  Pico opt:  {o['peak_kw']:.1f} kW  -> reducción {c['peak_reduction_pct']:.1f} %  "
                f"(semillas: {stoch['peak_kw']['mean']:.1f} ± {stoch['peak_kw']['std']:.1f} kW)\n"
                f"  mu={mu:.2f} h, sigma={sigma:.2f} h | LF {b['load_factor_pct']:.1f} -> {o['load_factor_pct']:.1f} %\n"
                f"  Energía ventana: {b['energy_window_kwh']:.0f} -> {o['energy_window_kwh']:.0f} kWh "
                f"({c['energy_window_diff_pct']:+.1f} %)\n"
                f"  Residuo de balance de energía (base/opt): {b['energy_balance_residual_kwh']:.1f} / "
                f"{o['energy_balance_residual_kwh']:.1f} kWh\n"
                f"  Salidas con SoC<{SOC_MIN_DEPARTURE:.0%} (base/opt): {b['share_departures_soc_below_min']:.2%} / "
                f"{o['share_departures_soc_below_min']:.2%}\n"
            )

        results["districts"][study_case] = district

    out_json = output_dir / "grid_results_summary.json"
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(to_py(results), fh, ensure_ascii=False, indent=1)
    print(f"\n[OK] Resumen completo guardado en: {out_json}")
    print("[INFO] Envía ese JSON para redactar la sección.")