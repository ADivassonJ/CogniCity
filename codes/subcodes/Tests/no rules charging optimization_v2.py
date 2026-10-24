"""Simulación de carga EV con agregación espacial por celdas del Grid JRC (100 m x 100 m).

VERSIÓN MINUTAL: La simulación se ejecuta con una resolución de 1 minuto.
Se extrae la energía directamente de 'TEA [kWh]' y el minuto de llegada/salida de la columna 'in'.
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

DAY_MAP = {"Mo": 0, "Tu": 1, "To": 1, "We": 2, "Th": 3, "Fr": 4, "Sa": 5, "Su": 6}
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# ========================================================
# CONFIGURACIÓN GENERAL Y RUTAS
# ========================================================

project_root = Path(r"C:/Users/asier.divasson/Documents/GitHub/CogniCity")
tif_path = Path(
    r"C:\Users\asier.divasson\Documents\GitHub\SUMODO\planet_data\JRC-ESTAT_Census_Population_2021_100m.tif"
)

study_cases = ["Oog in Al"]
scenarios = [f"s{i:02d}" for i in range(1, 11)]  # s01..s10
archetype_folder = "PC_electric"
population_scenario = "s01"

HOUSEHOLDS = {"Kanaleneiland": 8870, "Oog in Al": 1535}

# CONSTANTES DE TIEMPO (ESCALA MINUTAL)
N_DAYS = 7
STEPS_PER_HOUR = 60
TOTAL_MINUTES = N_DAYS * 24 * STEPS_PER_HOUR  # 10080 minutos
WARMUP_MINUTES = 48 * STEPS_PER_HOUR          # 2880 minutos
WINDOW_DAYS = (TOTAL_MINUTES - WARMUP_MINUTES) // (24 * STEPS_PER_HOUR)  # 5 días
CRS_WGS84 = "EPSG:4326"

# Parámetros de carga
P_CHARGE_KW = 3.7
E_CHARGE_PER_MIN = P_CHARGE_KW / STEPS_PER_HOUR  # Energía entregada por minuto
SOC_TARGET = 0.80
SOC_PRIORITY = 0.50
SOC_MIN_DEPARTURE = 0.50
BATT_MEAN, BATT_STD, BATT_MIN, BATT_MAX = 60.0, 10.0, 30.0, 100.0
SOC0_LOW, SOC0_HIGH = 0.50, 0.80
BATT_SEED = 123

# Optimización del retraso (LÍMITES Y BARRIDO EN MINUTOS)
DE_BOUNDS = [(0, 23 * 60), (0, 12 * 60)]  # mu y sigma en minutos
DE_MAXITER = 15
DE_POPSIZE = 5
DE_SEED = 412
SIM_SEED = 1234

MAX_UNMET_SHARE = 0.01
PENALTY_KW = 1e6

# Verificación estocástica y barrido (en minutos)
N_EVAL_SEEDS = 20
RUN_SWEEP = True
SWEEP_MU = list(range(0, 24 * 60, 2 * 60))
SWEEP_SIGMA = [0, 3 * 60, 6 * 60, 9 * 60, 12 * 60]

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

mpl.rcParams.update({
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
})

# ========================================================
# FUNCIONES ESPACIALES Y UTILIDADES
# ========================================================

def get_boundary(study_case):
    if study_case == "Kanaleneiland":
        boundary_latlon = [
            (52.07893, 5.08148), (52.08112, 5.09062), (52.06719, 5.10358),
            (52.06656, 5.10748), (52.06553, 5.10796), (52.06595, 5.10379),
            (52.06308, 5.09525), (52.07663, 5.08268), (52.07893, 5.08148)
        ]
    elif study_case == "Oog in Al":
        boundary_latlon = [
            (52.09245, 5.08429), (52.08747, 5.09429), (52.08267, 5.08766),
            (52.08337, 5.08549), (52.08551, 5.08354), (52.09003, 5.08270),
            (52.09245, 5.08429)
        ]
    else:
        raise ValueError(f"No hay boundary definido para {study_case}")
    return Polygon([(lon, lat) for lat, lon in boundary_latlon])

def normalize_id(x):
    if pd.isna(x): return None
    try:
        f = float(x)
        if f.is_integer(): return str(int(f))
    except (TypeError, ValueError):
        pass
    return str(x).strip()

def to_py(o):
    if isinstance(o, dict): return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [to_py(v) for v in o]
    if isinstance(o, np.ndarray): return to_py(o.tolist())
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return round(v, 4) if np.isfinite(v) else None
    return o

def extract_tif_grid_cells(tif_file: Path, boundary_wgs84: Polygon):
    if not tif_file.exists():
        raise FileNotFoundError(f"No se encontró el TIF: {tif_file}")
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
        return gpd.GeoDataFrame({"cell_id": cell_ids, "geometry": cells}, crs=raster_crs), raster_crs

# ========================================================
# CARGA DE AGENTES Y MINUTOS
# ========================================================

def load_agents_with_spatial_grid(project_root, tif_path, study_case, scenarios, archetype="PC_electric"):
    pop_path = project_root / "data" / population_scenario / study_case / "population" / "pop_building.parquet"
    pop_building = pd.read_parquet(pop_path)[["osm_id", "lat", "lon"]].dropna()
    pop_building["osm_id"] = pop_building["osm_id"].apply(normalize_id)

    boundary_poly = get_boundary(study_case)
    grid_gdf, raster_crs = extract_tif_grid_cells(tif_path, boundary_poly)

    buildings_gdf = gpd.GeoDataFrame(
        pop_building, geometry=gpd.points_from_xy(pop_building["lon"], pop_building["lat"]), crs=CRS_WGS84
    ).to_crs(raster_crs)
    joined = gpd.sjoin(buildings_gdf, grid_gdf[["cell_id", "geometry"]], predicate="within", how="left")
    building_to_cell = joined.groupby("osm_id")["cell_id"].first().to_dict()

    # Archivo sin la terminación "_quantified_24"
    excel_filename = f"{study_case}_schedule_vehicle.xlsx"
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
    }

    df["minute_in"] = df["in"].astype(int)
    df["day_idx"] = df["day"].astype(str).str.strip().map(DAY_MAP)
    df = df.dropna(subset=["day_idx"]).copy()
    df["day_idx"] = df["day_idx"].astype(int)

    building_col = "osm_id" if "osm_id" in df.columns else "building_id"
    df["building_norm"] = df[building_col].apply(normalize_id)
    keys = ["scenario", "agent", "day_idx"]
    df = df.sort_values(keys + ["minute_in"])

    # 1. Llegadas (minuto in de "Home_in" y energía de "TEA [kWh]")
    home_in = df[df["todo"] == "Home_in"].copy()
    first_home_in = home_in.drop_duplicates(subset=keys, keep="first")
    daily = first_home_in[keys + ["minute_in", "TEA [kWh]", "building_norm"]].rename(
        columns={"minute_in": "start_minute", "TEA [kWh]": "e_daily_kwh"}
    )
    daily["agent"] = daily["scenario"].astype(str) + "_" + daily["agent"].astype(str)
    daily["cell_id"] = daily["building_norm"].map(building_to_cell).fillna("cell_unassigned")

    # 2. Salidas (minuto in de la próxima actividad fuera de casa)
    away = df[~df["todo"].isin(["Home_out", "Home_in", "Home"])]
    dep = away.groupby(keys, as_index=False)["minute_in"].min().rename(columns={"minute_in": "dep_minute"})
    dep["agent"] = dep["scenario"].astype(str) + "_" + dep["agent"].astype(str)

    diag["n_nan_energy_rows"] = int(daily["e_daily_kwh"].isna().sum())

    daily = daily[["agent", "scenario", "day_idx", "start_minute", "e_daily_kwh", "cell_id"]]
    return daily, dep[["agent", "day_idx", "dep_minute"]], diag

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
    valid = agents_df[agents_df["cell_id"] != "cell_unassigned"]
    dep_lookup = {(a, int(d)): int(m) for a, d, m in dep_df[["agent", "day_idx", "dep_minute"]].itertuples(index=False)}
    tables = []
    for agent, g in valid.groupby("agent"):
        arr = np.full(n_days, -1, dtype=int)
        e = np.zeros(n_days)
        dep = np.full(n_days, -1, dtype=int)
        for d, m_in, ek in zip(g["day_idx"], g["start_minute"], g["e_daily_kwh"]):
            d = int(d)
            if 0 <= d < n_days and arr[d] < 0:
                arr[d] = min(int(m_in), 1439)  # max 23:59 (1439 mins)
                e[d] = 0.0 if pd.isna(ek) else float(ek)
        for d in range(n_days):
            dep[d] = dep_lookup.get((agent, d), -1)
        first = g.iloc[0]
        tables.append({
            "agent": agent, "scenario": str(first["scenario"]), "cell": first["cell_id"],
            "batt": float(first["battery_kwh"]), "soc0": float(first["soc0"]),
            "arr": arr, "e": e, "dep": dep
        })
    if not tables:
        raise ValueError("Ningún vehículo quedó asignado a una celda de la rejilla.")
    return tables

# ========================================================
# SIMULACIÓN (ESCALA MINUTAL)
# ========================================================

def simulate_agent(tb, p_kw, n_days, soc_target, mu, sigma, rng, cfg, cnt, eng):
    horizon_mins = n_days * 24 * STEPS_PER_HOUR
    power = np.zeros(horizon_mins)
    batt = tb["batt"]
    soc = tb["soc0"]
    eng[2] += soc * batt
    delayed_mode = not (mu == 0 and sigma == 0)

    for d in range(n_days):
        m_arr = tb["arr"][d]
        if m_arr < 0: continue
        t_arr = d * 24 * STEPS_PER_HOUR + m_arr
        if t_arr >= horizon_mins: break

        if cfg["real_departure"]:
            t_depart, has_next = horizon_mins, False
            for d2 in range(d + 1, n_days):
                if tb["dep"][d2] >= 0:
                    t_depart, has_next = d2 * 24 * STEPS_PER_HOUR + tb["dep"][d2], True
                    break
        else:
            t_depart, has_next = (d + 1) * 24 * STEPS_PER_HOUR + m_arr, True

        e_daily = tb["e"][d]
        eng[0] += min(e_daily, soc * batt)
        soc = max(soc - e_daily / batt, 0.0)
        e_need = max(0.0, (soc_target - soc) * batt)

        if e_need > 0:
            cnt[0] += 1
            if soc < SOC_PRIORITY or not delayed_mode:
                delay_mins = 0
                if delayed_mode: cnt[2] += 1
            else:
                delay_mins = int(max(0, rng.normal(mu, sigma)))
                if delay_mins > 0: cnt[1] += 1

            t_start = t_arr + delay_mins
            added = 0.0
            if t_start >= t_depart:
                cnt[3] += 1
            else:
                duration_mins = int(np.ceil(e_need / E_CHARGE_PER_MIN))
                end_charge = min(t_start + duration_mins, min(t_depart, horizon_mins))
                
                if end_charge > t_start:
                    steps = end_charge - t_start
                    added = min(e_need, steps * E_CHARGE_PER_MIN)
                    power[t_start:end_charge] += p_kw
                    over_energy = steps * E_CHARGE_PER_MIN - added
                    if over_energy > 0 and (end_charge < horizon_mins or cfg["fix_last_hour"]):
                        power[end_charge - 1] = p_kw * (1.0 - (over_energy / E_CHARGE_PER_MIN))

            if added < e_need - 1e-9:
                cnt[4] += 1
                if t_depart >= horizon_mins: eng[4] += e_need - added
                else: eng[5] += e_need - added
            eng[1] += added

            if cfg["credit_partial_soc"]:
                soc = min(soc + added / batt, soc_target)
            elif e_need - added <= 0:
                soc = soc_target

        if has_next:
            cnt[5] += 1
            if soc < SOC_MIN_DEPARTURE - 1e-9: cnt[6] += 1
            if soc < soc_target - 1e-6: cnt[7] += 1

    eng[3] += soc * batt
    return power

def run_fleet(tables, cfg, mu, sigma, seed, collect=False, p_kw=P_CHARGE_KW, soc_target=SOC_TARGET):
    rng = np.random.default_rng(seed)
    fleet = np.zeros(TOTAL_MINUTES)
    cnt, eng = np.zeros(8), np.zeros(6)
    out = {"cnt": cnt, "eng": eng}
    if collect:
        cell_power, scen_power, n_chg = {}, {}, np.zeros(TOTAL_MINUTES)
    for tb in tables:
        p = simulate_agent(tb, p_kw, N_DAYS, soc_target, mu, sigma, rng, cfg, cnt, eng)
        fleet += p
        if collect:
            cell_power.setdefault(tb["cell"], np.zeros(TOTAL_MINUTES))
            cell_power[tb["cell"]] += p
            scen_power.setdefault(tb["scenario"], np.zeros(TOTAL_MINUTES))
            scen_power[tb["scenario"]] += p
            n_chg += p > 1e-9
    out["fleet"] = fleet
    if collect:
        out.update(cell_power=cell_power, scen_power=scen_power, n_chg=n_chg)
    return out

def optimize_delay(tables, cfg, max_unmet):
    def objective(params):
        r = run_fleet(tables, cfg, float(params[0]), float(params[1]), SIM_SEED)
        value = r["fleet"][WARMUP_MINUTES:].max()
        if cfg["feasibility_constraint"]:
            unmet = r["cnt"][6] / max(r["cnt"][5], 1)
            value += PENALTY_KW * max(0.0, unmet - max_unmet)
        return value
    return differential_evolution(objective, bounds=DE_BOUNDS, maxiter=DE_MAXITER, popsize=DE_POPSIZE, seed=DE_SEED, disp=False)

# ========================================================
# MÉTRICAS (AJUSTADAS A MINUTOS)
# ========================================================

def window_metrics(fleet, warmup=WARMUP_MINUTES):
    post = fleet[warmup:]
    mins = np.arange(warmup, len(fleet))
    i = int(np.argmax(post))
    order = np.argsort(post)[::-1][:5]
    mean = float(post.mean())
    peak = float(post[i])
    
    return {
        "peak_kw": peak,
        "peak_minute_abs": int(mins[i]),
        "peak_day": DAY_NAMES[int(mins[i]) // 1440],
        "peak_time_of_day": f"{(int(mins[i]) % 1440) // 60:02d}:{int(mins[i]) % 60:02d}",
        "min_kw": float(post.min()),
        "mean_kw": mean,
        "p95_kw": float(np.percentile(post, 95)),
        "energy_window_kwh": float(post.sum() / STEPS_PER_HOUR),  # Integral de potencia = sum / 60
        "load_factor_pct": mean / peak * 100 if peak > 0 else 0.0,
        "top5_peaks": [
            {
                "minute_abs": int(mins[j]),
                "day": DAY_NAMES[int(mins[j]) // 1440],
                "time_of_day": f"{(int(mins[j]) % 1440) // 60:02d}:{int(mins[j]) % 60:02d}",
                "kw": float(post[j]),
            } for j in order
        ],
        "daily_energy_window_kwh": (post.reshape(-1, 1440).sum(axis=1) / STEPS_PER_HOUR).tolist(),
        "daily_peak_window_kw": post.reshape(-1, 1440).max(axis=1).tolist(),
        "window_days": [DAY_NAMES[(warmup // 1440) + k] for k in range(len(post) // 1440)],
    }

def cell_stats(cell_power, scale):
    ids = list(cell_power)
    arr = np.array([cell_power[c][WARMUP_MINUTES:] * scale for c in ids])
    peaks = arr.max(axis=1)
    energy = arr.sum(axis=1) / STEPS_PER_HOUR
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
    
    pk_d = m["peak_minute_abs"] // 1440
    pk_m = m["peak_minute_abs"] % 1440
    
    m.update({
        "peak_kw_per_ev": m["peak_kw"] / n_ev_eff,
        "peak_kw_per_100_households": (m["peak_kw"] / households * 100) if households else None,
        "coincidence_factor": m["peak_kw"] / (n_ev_eff * P_CHARGE_KW),
        "energy_per_ev_per_day_window_kwh": m["energy_window_kwh"] / (n_ev_eff * WINDOW_DAYS),
        "n_charging_at_peak_minute": float(r["n_chg"][m["peak_minute_abs"]] * scale),
        "arrivals_in_peak_minute": float(arr_m[pk_d, pk_m] * scale),
        "energy_total_horizon_delivered_kwh": float(eng[1] * scale),
        "energy_total_horizon_consumed_kwh": float(eng[0] * scale),
        "energy_balance_residual_kwh": float((eng[1] - eng[0] - (eng[3] - eng[2])) * scale),
        "sessions": float(cnt[0]),
        "share_sessions_delayed": float(cnt[1] / sessions),
        "share_departures_soc_below_min": float(cnt[6] / dep_tot),
        "cells": cell_stats(r["cell_power"], scale),
    })
    return m

def compare(b, o):
    return {
        "peak_reduction_kw": b["peak_kw"] - o["peak_kw"],
        "peak_reduction_pct": (b["peak_kw"] - o["peak_kw"]) / b["peak_kw"] * 100 if b["peak_kw"] > 0 else None,
        "load_factor_gain_pp": o["load_factor_pct"] - b["load_factor_pct"],
        "energy_window_diff_kwh": o["energy_window_kwh"] - b["energy_window_kwh"],
        "energy_window_diff_pct": (o["energy_window_kwh"] - b["energy_window_kwh"]) / b["energy_window_kwh"] * 100 if b["energy_window_kwh"] > 0 else None,
    }

def evaluate_seeds(tables, cfg, mu, sigma, scale):
    peaks, lfs = [], []
    for k in range(N_EVAL_SEEDS):
        r = run_fleet(tables, cfg, mu, sigma, SIM_SEED + 1 + k)
        m = window_metrics(r["fleet"] * scale)
        peaks.append(m["peak_kw"])
        lfs.append(m["load_factor_pct"])
    return {
        "n_seeds": N_EVAL_SEEDS,
        "peak_kw": {"mean": float(np.mean(peaks)), "std": float(np.std(peaks, ddof=1))},
    }

def delay_sweep(tables, cfg, scale):
    rows = []
    for mu in SWEEP_MU:
        for sg in SWEEP_SIGMA:
            r = run_fleet(tables, cfg, float(mu), float(sg), SIM_SEED)
            post = r["fleet"][WARMUP_MINUTES:] * scale
            rows.append({
                "mu_mins": mu, "sigma_mins": sg,
                "peak_kw": float(post.max()),
                "energy_window_kwh": float(post.sum() / STEPS_PER_HOUR),
            })
    return rows

def describe_fleet(agents_df, tables, households, n_scen, arr_m, dep_m):
    n_asg = len(tables)
    return {
        "n_ev_assigned_to_cell": n_asg,
        "ev_per_100_households_sum_of_scenarios": (n_asg / households * 100) if households else None,
        "total_arrival_days": int(arr_m.sum()),
    }

# ========================================================
# FIGURA
# ========================================================

def plot_comparison(study_case, mode, fleet_base, fleet_opt, mu, sigma):
    fig, ax = plt.subplots(figsize=(11, 3.6))
    time_hours = np.arange(TOTAL_MINUTES) / STEPS_PER_HOUR
    ax.axvspan(0, WARMUP_MINUTES / STEPS_PER_HOUR, color="#888888", alpha=0.15, label=f"Warm-up ({int(WARMUP_MINUTES/60)} h)")
    ax.plot(time_hours, fleet_base, color="#7B241C", linewidth=1.5, label="Uncontrolled")
    ax.plot(time_hours, fleet_opt, color="#1F618D", linewidth=1.5, linestyle="--", label=f"Delay ($\\mu={mu/60:.1f}$h, $\\sigma={sigma/60:.1f}$h)")
    ax.set_xticks(np.arange(0, TOTAL_MINUTES / 60 + 1, 24))
    ax.set_xticklabels(DAY_NAMES + [""])
    ax.set_xlabel("Simulated day")
    ax.set_ylabel("Power (kW)")
    ax.set_xlim(0, TOTAL_MINUTES / 60)
    ax.legend(loc="upper left", ncol=3)
    fig.tight_layout()
    stem = output_dir / f"ev_charging_comparison_{study_case.replace(' ', '_')}_{mode}"
    fig.savefig(f"{stem}.png")
    fig.savefig(f"{stem}.pdf")
    plt.close(fig)

# ========================================================
# EJECUCIÓN PRINCIPAL
# ========================================================

if __name__ == "__main__":
    results = {"districts": {}}
    for study_case in study_cases:
        print(f"\n[INFO] === {study_case} ===")
        agents_df, dep_df, diag = load_agents_with_spatial_grid(project_root, tif_path, study_case, scenarios, archetype_folder)
        agents_df = assign_battery_and_initial_soc(agents_df)
        tables = build_agent_tables(agents_df, dep_df)

        n_scen = len(diag["scenarios_loaded"])
        households = HOUSEHOLDS.get(study_case)
        arr_m = np.zeros((N_DAYS, 1440), dtype=int)
        dep_m = np.zeros((N_DAYS, 1440), dtype=int)
        for tb in tables:
            for d in range(N_DAYS):
                if tb["arr"][d] >= 0: arr_m[d, tb["arr"][d]] += 1
                if tb["dep"][d] >= 0: dep_m[d, min(tb["dep"][d], 1439)] += 1

        district = {
            "diagnostics": diag,
            "fleet": describe_fleet(agents_df, tables, households, n_scen, arr_m, dep_m),
            "modes": {},
        }

        for mode_name, cfg in MODES.items():
            print(f"[INFO] Modo {mode_name}: baseline...")
            scale = 1.0 / n_scen if cfg["scenario_agg"] == "mean" else 1.0
            n_ev_eff = len(tables) * scale

            r_base = run_fleet(tables, cfg, 0.0, 0.0, SIM_SEED, collect=True)
            max_unmet = max(MAX_UNMET_SHARE, float(r_base["cnt"][6] / max(r_base["cnt"][5], 1)))

            print(f"[INFO] Modo {mode_name}: optimización...")
            res = optimize_delay(tables, cfg, max_unmet)
            mu, sigma = float(res.x[0]), float(res.x[1])

            print(f"[INFO] Modo {mode_name}: optimizado (mu={mu:.0f}m, sigma={sigma:.0f}m)...")
            r_opt = run_fleet(tables, cfg, mu, sigma, SIM_SEED, collect=True)

            s_base = summarize_run(r_base, scale, n_ev_eff, households, arr_m)
            s_opt = summarize_run(r_opt, scale, n_ev_eff, households, arr_m)

            plot_comparison(study_case, mode_name, r_base["fleet"] * scale, r_opt["fleet"] * scale, mu, sigma)

            district["modes"][mode_name] = {
                "optimizer": {"mu_mins": mu, "sigma_mins": sigma, "objective_value": float(res.fun)},
                "baseline": s_base,
                "optimized": s_opt,
                "comparison": compare(s_base, s_opt),
                "stochastic_check": evaluate_seeds(tables, cfg, mu, sigma, scale),
                "sweep": delay_sweep(tables, cfg, scale) if RUN_SWEEP else None,
            }

            b, o = s_base, s_opt
            print(f"  Pico base: {b['peak_kw']:.1f} kW ({b['peak_day']} {b['peak_time_of_day']})")
            print(f"  Pico opt:  {o['peak_kw']:.1f} kW (mu={mu/60:.1f}h, sigma={sigma/60:.1f}h)")

        results["districts"][study_case] = district

    out_json = output_dir / "grid_results_summary.json"
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(to_py(results), fh, ensure_ascii=False, indent=1)
    print(f"\n[OK] Resumen guardado en: {out_json}")