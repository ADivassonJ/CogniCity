"""Comparación de carga EV en CASA (Home_in) vs en el TRABAJO (WoS) y optimización del mix.

Estudio:
  1) home_only : todos cargan al llegar a casa (Home_in), nada en el trabajo.
  2) work_only : quien trabaja DENTRO del distrito carga en el trabajo (al llegar a WoS);
                 el resto (trabajo fuera del distrito / virtual) solo puede cargar en casa.
  3) optimized : un algoritmo evolutivo (differential evolution) decide qué % de la energía
                 se carga en el trabajo, en función de la hora de llegada al trabajo.

Reglas del distrito:
  - Las sesiones de trabajo cuyo edificio no esté en el distrito (sin osm_id, "virtual_...",
    o fuera de la malla) se IGNORAN para el análisis del distrito.
  - Solo cuentan como "carga en trabajo" las sesiones WoS cuyo edificio cae en una celda de la malla.

Resolución: 1 minuto. Sin retrasos aleatorios: la carga siempre empieza al llegar al sitio.
"""

import json
from collections import defaultdict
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

# Valor(es) de la columna "todo" que identifican la actividad de trabajo/estudio
WORK_TODOS = {"WoS"}

DAY_MAP = {"Mo": 0, "Tu": 1, "To": 1, "We": 2, "Th": 3, "Fr": 4, "Sa": 5, "Su": 6}
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# Tiempo (escala minutal)
N_DAYS = 7
STEPS_PER_HOUR = 60
TOTAL_MINUTES = N_DAYS * 24 * STEPS_PER_HOUR
HORIZON = TOTAL_MINUTES
WARMUP_MINUTES = 48 * STEPS_PER_HOUR
WINDOW_DAYS = (TOTAL_MINUTES - WARMUP_MINUTES) // (24 * STEPS_PER_HOUR)
CRS_WGS84 = "EPSG:4326"

# Parámetros de carga
P_CHARGE_KW = 3.7
E_CHARGE_PER_MIN = P_CHARGE_KW / STEPS_PER_HOUR
SOC_TARGET = 0.80
SOC_MIN_DEPARTURE = 0.50
BATT_MEAN, BATT_STD, BATT_MIN, BATT_MAX = 60.0, 10.0, 30.0, 100.0
SOC0_LOW, SOC0_HIGH = 0.50, 0.80
BATT_SEED = 123

# Fracción de la energía diaria que se consume ANTES de llegar al trabajo (trayecto casa->trabajo).
# El resto se consume después (vuelta a casa y otros desplazamientos).
COMMUTE_SHARE_BEFORE_WORK = 0.5

# Mix: bins de hora de llegada al trabajo; el optimizador decide un % de carga en trabajo por bin
MIX_EDGES_H = [0, 7, 8, 9, 10, 12, 24]
MIX_EDGES_MIN = np.array(MIX_EDGES_H[:-1]) * 60
K_BINS = len(MIX_EDGES_MIN)

# Optimización
OBJECTIVE = "district"       # "district": pico total del distrito | "cell": pico máximo por celda (100 m)
TIEBREAK_W = 1e-3            # desempate (desviación típica de la carga) para evitar mesetas planas
MAX_UNMET_SHARE = 0.01
PENALTY_KW = 1e6
DE_MAXITER = 60
DE_POPSIZE = 12
DE_SEED = 412

RUN_SWEEP = True
SWEEP_X = np.round(np.arange(0.0, 1.0001, 0.05), 2)

output_dir = project_root / "results" / "figures_academic" / "charging_mix"
output_dir.mkdir(parents=True, exist_ok=True)

# Estilo gráficos
C_HOME, C_WORK, C_OPT = "#2a78d6", "#3a9a5b", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False,
})

# ========================================================
# UTILIDADES Y GEOMETRÍA
# ========================================================

def get_boundary(study_case):
    if study_case == "Kanaleneiland":
        pts = [(52.07893, 5.08148), (52.08112, 5.09062), (52.06719, 5.10358), (52.06656, 5.10748),
               (52.06553, 5.10796), (52.06595, 5.10379), (52.06308, 5.09525), (52.07663, 5.08268), (52.07893, 5.08148)]
    elif study_case == "Oog in Al":
        pts = [(52.09245, 5.08429), (52.08747, 5.09429), (52.08267, 5.08766), (52.08337, 5.08549),
               (52.08551, 5.08354), (52.09003, 5.08270), (52.09245, 5.08429)]
    else:
        raise ValueError(f"Distrito desconocido: {study_case}")
    return Polygon([(lon, lat) for lat, lon in pts])


def normalize_id(x):
    if pd.isna(x):
        return None
    try:
        f = float(x)
        if f.is_integer():
            return str(int(f))
    except Exception:
        pass
    return str(x).strip()


def to_py(o):
    if isinstance(o, dict):
        return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [to_py(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return round(v, 4) if np.isfinite(v) else None
    return o


def extract_tif_grid_cells(tif_file, boundary_wgs84):
    with rasterio.open(tif_file) as src:
        crs = src.crs
        b_tif = gpd.GeoDataFrame(geometry=[boundary_wgs84], crs=CRS_WGS84).to_crs(crs).geometry.iloc[0]
        img, transform = mask(src, [b_tif], crop=True, nodata=src.nodata or -9999)
        cells, cell_ids = [], []
        for r in range(img.shape[1]):
            for c in range(img.shape[2]):
                x0, y0 = transform * (c, r)
                x1, y1 = transform * (c + 1, r + 1)
                p = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
                if p.intersects(b_tif):
                    cells.append(p)
                    cell_ids.append(f"cell_{r}_{c}")
        return gpd.GeoDataFrame({"cell_id": cell_ids, "geometry": cells}, crs=crs), crs

# ========================================================
# CARGA DE DATOS
# ========================================================

def load_agents(study_case):
    pop = pd.read_parquet(
        project_root / "data" / population_scenario / study_case / "population" / "pop_building.parquet"
    ).dropna(subset=["osm_id", "lat", "lon"])
    pop["osm_id"] = pop["osm_id"].apply(normalize_id)
    grid_gdf, crs = extract_tif_grid_cells(tif_path, get_boundary(study_case))
    b_gdf = gpd.GeoDataFrame(pop, geometry=gpd.points_from_xy(pop["lon"], pop["lat"]), crs=CRS_WGS84).to_crs(crs)
    b_to_c = gpd.sjoin(b_gdf, grid_gdf, how="left").groupby("osm_id")["cell_id"].first().to_dict()

    dfs, hh_counts = [], []
    for sc in scenarios:
        p = project_root / "results" / sc / f"{study_case}_schedule_vehicle.xlsx"
        if not p.exists():
            continue
        df = pd.read_excel(p)
        df.columns = [c.strip() for c in df.columns]
        hh_counts.append(df["Home"].nunique() if "Home" in df.columns else df["agent"].nunique())
        df = df[df["archetype"] == archetype_folder].copy()
        df["scenario"] = sc
        dfs.append(df)

    households = int(np.mean(hh_counts)) if hh_counts else 0

    df = pd.concat(dfs, ignore_index=True)
    df["minute_in"] = df["in"].astype(int)
    df["day_idx"] = df["day"].astype(str).str.strip().map(DAY_MAP)
    df = df.dropna(subset=["day_idx"])
    df["day_idx"] = df["day_idx"].astype(int)
    df["b_norm"] = df["osm_id" if "osm_id" in df.columns else "building_id"].apply(normalize_id)
    df["todo_u"] = df["todo"].astype(str).str.strip().str.upper()

    keys = ["scenario", "agent", "day_idx"]
    df = df.sort_values(keys + ["minute_in"])
    df["next_in"] = df.groupby(keys)["minute_in"].shift(-1)

    # --- Llegadas a casa ---
    h_in = df[df["todo"] == "Home_in"].drop_duplicates(subset=keys, keep="first").copy()
    h_in["agent"] = h_in["scenario"] + "_" + h_in["agent"].astype(str)
    h_in["cell_id"] = h_in["b_norm"].map(b_to_c).fillna("unassigned")
    daily = h_in[["agent", "scenario", "day_idx", "minute_in", "TEA [kWh]", "cell_id"]].rename(
        columns={"minute_in": "start_minute", "TEA [kWh]": "e_daily_kwh"}
    )

    # --- Primera salida del día (para la ventana de carga en casa) ---
    away = df[~df["todo"].isin(["Home_out", "Home_in", "Home"])]
    dep = away.groupby(keys, as_index=False)["minute_in"].min().rename(columns={"minute_in": "dep_minute"})
    dep["agent"] = dep["scenario"] + "_" + dep["agent"].astype(str)

    # --- Sesiones de trabajo DENTRO del distrito ---
    w = df[df["todo_u"].isin(WORK_TODOS)].copy()
    n_w_total = len(w)
    w["w_cell"] = w["b_norm"].map(b_to_c)           # virtual_*, sin id, fuera de malla -> NaN
    w = w[w["w_cell"].notna()].copy()
    n_w_in = len(w)
    if "out" in w.columns:
        out_col = pd.to_numeric(w["out"], errors="coerce")
    else:
        out_col = pd.Series(np.nan, index=w.index)
    w["minute_out"] = out_col.fillna(w["next_in"]).fillna(1440)
    w = w[w["minute_out"] > w["minute_in"]].copy()
    w["dur"] = w["minute_out"] - w["minute_in"]
    w = w.sort_values("dur", ascending=False).drop_duplicates(subset=keys, keep="first")
    w["agent"] = w["scenario"] + "_" + w["agent"].astype(str)
    work = w[["agent", "day_idx", "minute_in", "minute_out", "w_cell"]].copy()

    diag = {
        "scenarios_loaded": scenarios,
        "n_grid_cells": len(grid_gdf),
        "households_counted": households,
        "work_sessions_total": int(n_w_total),
        "work_sessions_in_district": int(n_w_in),
        "work_share_in_district_pct": float(100 * n_w_in / n_w_total) if n_w_total else 0.0,
    }
    return daily, dep, work, diag, households


def prep_tables(daily, dep, work):
    rng = np.random.default_rng(BATT_SEED)
    u_agents = daily["agent"].unique()
    batt = np.clip(rng.normal(BATT_MEAN, BATT_STD, size=len(u_agents)), BATT_MIN, BATT_MAX)
    soc0 = rng.uniform(SOC0_LOW, SOC0_HIGH, size=len(u_agents))
    daily["batt"] = daily["agent"].map(dict(zip(u_agents, batt)))
    daily["soc0"] = daily["agent"].map(dict(zip(u_agents, soc0)))

    dep_l = {(a, int(d)): int(m) for a, d, m in dep[["agent", "day_idx", "dep_minute"]].itertuples(index=False)}
    work_l = {
        (a, int(d)): (min(int(i), 1439), int(o), c)
        for a, d, i, o, c in work[["agent", "day_idx", "minute_in", "minute_out", "w_cell"]].itertuples(index=False)
    }

    valid = daily[daily["cell_id"] != "unassigned"]
    tables = []
    for agent, g in valid.groupby("agent"):
        arr, e, d_arr = np.full(N_DAYS, -1), np.zeros(N_DAYS), np.full(N_DAYS, -1)
        for d, m_in, ek in zip(g["day_idx"], g["start_minute"], g["e_daily_kwh"]):
            d = int(d)
            if 0 <= d < N_DAYS and arr[d] < 0:
                arr[d], e[d] = min(int(m_in), 1439), 0.0 if pd.isna(ek) else float(ek)
        w_in, w_out, w_cell = np.full(N_DAYS, -1), np.full(N_DAYS, -1), [None] * N_DAYS
        for d in range(N_DAYS):
            d_arr[d] = dep_l.get((agent, d), -1)
            if (agent, d) in work_l:
                w_in[d], w_out[d], w_cell[d] = work_l[(agent, d)]
        tables.append({
            "agent": agent, "scenario": str(g.iloc[0]["scenario"]), "cell": g.iloc[0]["cell_id"],
            "batt": float(g.iloc[0]["batt"]), "soc0": float(g.iloc[0]["soc0"]),
            "arr": arr, "e": e, "dep": d_arr,
            "w_in": w_in, "w_out": w_out, "w_cell": w_cell,
            "has_work": bool((w_in >= 0).any()),
        })
    return tables

# ========================================================
# SIMULACIÓN (ESCALA MINUTAL)
# ========================================================

def mix_bin(minute_of_day):
    return int(np.searchsorted(MIX_EDGES_MIN, minute_of_day, side="right") - 1)


def new_acc(with_cells):
    return {
        "fleet": np.zeros(HORIZON),
        "work": np.zeros(HORIZON),
        "cells": defaultdict(lambda: np.zeros(HORIZON)) if with_cells else None,
    }


def charge(acc, cell, is_work, t_start, t_limit, e_need):
    """Carga a potencia constante desde t_start hasta cubrir e_need o llegar a t_limit. Devuelve kWh."""
    t_start, t_limit = int(t_start), min(int(t_limit), HORIZON)
    if e_need <= 1e-9 or t_start >= t_limit:
        return 0.0
    dur = int(np.ceil(e_need / E_CHARGE_PER_MIN))
    t_end = min(t_start + dur, t_limit)
    steps = t_end - t_start
    if steps <= 0:
        return 0.0
    add = min(e_need, steps * E_CHARGE_PER_MIN)
    p = np.full(steps, P_CHARGE_KW)
    over = steps * E_CHARGE_PER_MIN - add
    if over > 1e-9:
        p[-1] = P_CHARGE_KW * (1.0 - over / E_CHARGE_PER_MIN)   # último minuto parcial
    acc["fleet"][t_start:t_end] += p
    if is_work:
        acc["work"][t_start:t_end] += p
    if acc["cells"] is not None:
        acc["cells"][cell][t_start:t_end] += p
    return add


def sim_agent(tb, x_bins, acc, cnt):
    """x_bins[b] = fracción del déficit diario que se intenta cargar en el trabajo (0..1)
    para llegadas al trabajo en el bin horario b. El resto se carga al llegar a casa."""
    batt, soc = tb["batt"], tb["soc0"]

    for d in range(N_DAYS):
        if tb["arr"][d] < 0:
            continue
        t_home = d * 1440 + tb["arr"][d]
        if t_home >= HORIZON:
            break

        # Próxima salida real (fin de la ventana de carga en casa)
        t_dep, has_next = HORIZON, False
        for d2 in range(d + 1, N_DAYS):
            if tb["dep"][d2] >= 0:
                t_dep, has_next = d2 * 1440 + tb["dep"][d2], True
                break

        e_d = min(tb["e"][d], soc * batt)       # energía realmente consumida hoy

        # ---- Carga en el trabajo (WoS) ----
        add_w = 0.0
        t_w_in = tb["w_in"][d]
        if t_w_in >= 0:
            t_w_start = d * 1440 + t_w_in
            t_w_end = min(d * 1440 + tb["w_out"][d], t_home)
            x = x_bins[mix_bin(t_w_in)]
            if x > 0 and t_w_end > t_w_start:
                soc_w = soc - COMMUTE_SHARE_BEFORE_WORK * e_d / batt
                deficit_end = max(0.0, SOC_TARGET * batt - (soc * batt - e_d))
                headroom = max(0.0, (SOC_TARGET - soc_w) * batt)
                e_req = min(x * deficit_end, headroom)
                add_w = charge(acc, tb["w_cell"][d], True, t_w_start, t_w_end, e_req)

        soc = max(soc - (e_d - add_w) / batt, 0.0)

        # ---- Carga en casa (Home_in): cubre todo lo que falte hasta SOC_TARGET ----
        need = max(0.0, (SOC_TARGET - soc) * batt)
        add_h = charge(acc, tb["cell"], False, t_home, t_dep, need)
        soc += add_h / batt

        if has_next and t_dep >= WARMUP_MINUTES:
            cnt[0] += 1
            if soc < SOC_MIN_DEPARTURE - 1e-9:
                cnt[1] += 1


def simulate(tables, x_bins, with_cells=False):
    acc, cnt = new_acc(with_cells), np.zeros(2)
    for tb in tables:
        sim_agent(tb, x_bins, acc, cnt)
    return {"fleet": acc["fleet"], "work": acc["work"], "cnt": cnt,
            "cells": dict(acc["cells"]) if with_cells else None}


def run_fleet(flex, fixed_res, x_bins, with_cells=False):
    """Simula solo los agentes con trabajo en el distrito (los demás son constantes y están cacheados)."""
    r = simulate(flex, x_bins, with_cells)
    r["fleet"] = r["fleet"] + fixed_res["fleet"]
    r["work"] = r["work"] + fixed_res["work"]
    r["cnt"] = r["cnt"] + fixed_res["cnt"]
    if with_cells:
        cells = dict(fixed_res["cells"])
        for c, a in r["cells"].items():
            cells[c] = cells[c] + a if c in cells else a
        r["cells"] = cells
    return r


def unmet(r):
    return float(r["cnt"][1] / max(r["cnt"][0], 1))

# ========================================================
# MÉTRICAS, SWEEP Y OPTIMIZACIÓN
# ========================================================

def summarize(r, scale, n_ev, households):
    fl = r["fleet"][WARMUP_MINUTES:] * scale
    wk = r["work"][WARMUP_MINUTES:] * scale
    home = fl - wk
    peak = float(fl.max())
    e_tot = float(fl.sum() / STEPS_PER_HOUR)
    out = {
        "peak_kw": peak,
        "peak_hour": float((np.argmax(fl) + WARMUP_MINUTES) % 1440 / 60.0),
        "peak_kw_per_100_households": float(peak / households * 100) if households > 0 else None,
        "mean_kw": float(fl.mean()),
        "energy_window_kwh": e_tot,
        "work_energy_share_pct": float(100 * wk.sum() / fl.sum()) if fl.sum() > 0 else 0.0,
        "load_factor_pct": float(fl.mean() / peak * 100) if peak > 0 else 0.0,
        "coincidence_factor": float(peak / (n_ev * P_CHARGE_KW)) if n_ev > 0 else 0.0,
        "unmet_share": unmet(r),
        "hourly_home_kw": (home.reshape(WINDOW_DAYS, 24, 60).mean(axis=(0, 2))).tolist(),
        "hourly_work_kw": (wk.reshape(WINDOW_DAYS, 24, 60).mean(axis=(0, 2))).tolist(),
    }
    if r.get("cells"):
        out["max_cell_peak_kw"] = float(max((a[WARMUP_MINUTES:] * scale).max() for a in r["cells"].values()))
    return out


def mix_sweep(flex, fixed_res, scale):
    rows = []
    for X in SWEEP_X:
        r = run_fleet(flex, fixed_res, np.full(K_BINS, X))
        fl = r["fleet"][WARMUP_MINUTES:] * scale
        wk = r["work"][WARMUP_MINUTES:] * scale
        rows.append({
            "x_work": float(X),
            "peak_kw": float(fl.max()),
            "work_energy_share": float(wk.sum() / fl.sum()) if fl.sum() > 0 else 0.0,
            "unmet_share": unmet(r),
        })
    return rows


def optimize_mix(flex, fixed_res, scale, max_unmet):
    def obj(p):
        r = run_fleet(flex, fixed_res, np.asarray(p), with_cells=(OBJECTIVE == "cell"))
        fl = r["fleet"][WARMUP_MINUTES:] * scale
        if OBJECTIVE == "cell":
            val = max((a[WARMUP_MINUTES:] * scale).max() for a in r["cells"].values())
        else:
            val = fl.max()
        val += TIEBREAK_W * fl.std()
        val += PENALTY_KW * max(0.0, unmet(r) - max_unmet)
        return val

    return differential_evolution(
        obj, bounds=[(0.0, 1.0)] * K_BINS, maxiter=DE_MAXITER, popsize=DE_POPSIZE,
        seed=DE_SEED, disp=False, polish=False,
    )

# ========================================================
# FIGURAS
# ========================================================

def bin_labels():
    return [f"{MIX_EDGES_H[i]:02d}-{MIX_EDGES_H[i + 1]:02d} h" for i in range(K_BINS)]


def generate_figures(results_dict, output_folder):
    out = Path(output_folder)
    out.mkdir(parents=True, exist_ok=True)
    districts = results_dict["districts"]
    names = list(districts.keys())
    n = len(names)

    # --- Fig 1: perfiles semanales ---
    fig, axes = plt.subplots(n, 1, figsize=(7.2, 2.8 * n + 0.6), sharex=True, squeeze=False)
    for ax, name in zip(axes[:, 0], names):
        M = districts[name]
        P = M["profiles"]
        h = np.arange(len(P["home_only_kw"])) / 60.0
        ax.axvspan(0, WARMUP_MINUTES / 60, color="#888888", alpha=0.12, lw=0)
        ax.plot(h, P["home_only_kw"], color=C_HOME, lw=1.4, label="Home only (charge at Home_in)")
        ax.plot(h, P["work_only_kw"], color=C_WORK, lw=1.4, label="Work first (charge at WoS in-district)")
        ax.plot(h, P["optimized_kw"], color=C_OPT, lw=1.6, ls="--", label="Optimised mix")
        ax.set_xlim(0, 168)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Charging power (kW)")
        ax.set_title(f"{name}: {M['n_ev_effective']:.1f} EVs, {M['n_ev_with_work']:.1f} with in-district work",
                     fontsize=10, loc="left")
    hh, ll = axes[0, 0].get_legend_handles_labels()
    fig.legend(hh, ll, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03), fontsize=8)
    axes[-1, 0].set_xticks(np.arange(0, 169, 24))
    axes[-1, 0].set_xticklabels(DAY_NAMES + [""])
    axes[-1, 0].set_xlabel("Simulated day (ticks at 00:00)")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out / "mix_load_profiles.pdf")
    fig.savefig(out / "mix_load_profiles.png")
    plt.close(fig)

    # --- Fig 2: barrido del mix + mix óptimo por hora de llegada ---
    fig, axes = plt.subplots(n, 2, figsize=(7.2, 3.0 * n), squeeze=False)
    for i, name in enumerate(names):
        M = districts[name]
        base = M["cases"]["home_only"]["peak_kw"]
        sw = M["sweep"]
        ax = axes[i, 0]
        if sw and base > 0:
            x = [r["work_energy_share"] * 100 for r in sw]
            y = [(1 - r["peak_kw"] / base) * 100 for r in sw]
            ax.plot(x, y, marker="o", ms=3, color=C_HOME, lw=1.4, label="Flat work-share sweep")
        o = M["cases"]["optimized"]
        if base > 0:
            ax.scatter([o["work_energy_share_pct"]], [(1 - o["peak_kw"] / base) * 100], s=46, color=C_OPT,
                       edgecolor="white", linewidth=1.2, zorder=4, label="Optimiser (per-hour mix)")
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xlabel("Energy charged at work (%)")
        ax.set_ylabel("Peak reduction vs. home only (%)")
        ax.set_title(name, fontsize=10, loc="left")
        ax.legend(loc="best", fontsize=8)

        ax = axes[i, 1]
        xb = np.array(M["optimizer"]["x_bins"]) * 100
        ax.bar(np.arange(K_BINS), xb, color=C_OPT, width=0.7)
        ax.set_xticks(np.arange(K_BINS))
        ax.set_xticklabels(bin_labels(), rotation=35, ha="right", fontsize=8)
        ax.set_ylim(0, 100)
        ax.set_xlabel("Arrival time at work")
        ax.set_ylabel("Optimal share charged at work (%)")
    fig.tight_layout()
    fig.savefig(out / "mix_tradeoff.pdf")
    fig.savefig(out / "mix_tradeoff.png")
    plt.close(fig)

    # --- Fig 3: perfil horario medio (dónde cae la carga en el día) ---
    fig, axes = plt.subplots(n, 1, figsize=(7.2, 2.8 * n + 0.4), squeeze=False)
    hrs = np.arange(24)
    for ax, name in zip(axes[:, 0], names):
        C = districts[name]["cases"]
        hb = np.array(C["optimized"]["hourly_home_kw"])
        wb = np.array(C["optimized"]["hourly_work_kw"])
        ax.bar(hrs, hb, width=1.0, align="edge", color=C_HOME, alpha=0.85, label="Optimised: charging at home")
        ax.bar(hrs, wb, width=1.0, align="edge", bottom=hb, color=C_WORK, alpha=0.85,
               label="Optimised: charging at work")
        base = np.array(C["home_only"]["hourly_home_kw"]) + np.array(C["home_only"]["hourly_work_kw"])
        ax.step(np.append(hrs, 24), np.append(base, base[-1]), where="post", color=INK, lw=1.2, ls="--",
                label="Home only")
        ax.set_xlim(0, 24)
        ax.set_xticks(np.arange(0, 25, 3))
        ax.set_ylabel("Mean charging power (kW)")
        ax.set_title(name, fontsize=10, loc="left")
        ax.legend(fontsize=8, loc="upper left")
    axes[-1, 0].set_xlabel("Hour of day")
    fig.tight_layout()
    fig.savefig(out / "mix_daily_profile.pdf")
    fig.savefig(out / "mix_daily_profile.png")
    plt.close(fig)

# ========================================================
# EJECUCIÓN PRINCIPAL
# ========================================================

if __name__ == "__main__":
    out_results = {"districts": {}}

    for case in study_cases:
        print(f"\n[INFO] === {case} ===")
        daily, dep, work, diag, households = load_agents(case)
        tables = prep_tables(daily, dep, work)

        flex = [t for t in tables if t["has_work"]]
        fixed = [t for t in tables if not t["has_work"]]
        scale = 1.0 / len(diag["scenarios_loaded"])
        n_ev = len(tables) * scale
        n_ev_work = len(flex) * scale

        print(f"  [INFO] Hogares: {households} | EVs/escenario: {n_ev:.1f} | con trabajo en distrito: {n_ev_work:.1f}")
        print(f"  [INFO] Sesiones WoS totales: {diag['work_sessions_total']} | "
              f"dentro del distrito: {diag['work_sessions_in_district']} "
              f"({diag['work_share_in_district_pct']:.1f}%)")
        if not flex:
            print("  [WARN] Ningún agente trabaja dentro del distrito: home_only == work_only.")

        zeros = np.zeros(K_BINS)
        fixed_res = simulate(fixed, zeros, with_cells=True)

        r_home = run_fleet(flex, fixed_res, zeros, with_cells=True)
        r_work = run_fleet(flex, fixed_res, np.ones(K_BINS), with_cells=True)

        max_unmet = max(MAX_UNMET_SHARE, unmet(r_home))
        print("[INFO] Optimizando mix (differential evolution)...")
        if flex:
            res = optimize_mix(flex, fixed_res, scale, max_unmet)
            x_opt, obj_val = np.clip(res.x, 0, 1), float(res.fun)
        else:
            x_opt, obj_val = zeros, float(r_home["fleet"][WARMUP_MINUTES:].max() * scale)
        r_opt = run_fleet(flex, fixed_res, x_opt, with_cells=True)

        cases = {
            "home_only": summarize(r_home, scale, n_ev, households),
            "work_only": summarize(r_work, scale, n_ev, households),
            "optimized": summarize(r_opt, scale, n_ev, households),
        }
        sweep = mix_sweep(flex, fixed_res, scale) if (RUN_SWEEP and flex) else []

        out_results["districts"][case] = {
            "diagnostics": diag,
            "households": households,
            "n_ev_effective": n_ev,
            "n_ev_with_work": n_ev_work,
            "objective": OBJECTIVE,
            "mix_bins_hours": MIX_EDGES_H,
            "optimizer": {"x_bins": x_opt.tolist(), "obj": obj_val},
            "cases": cases,
            "sweep": sweep,
            "profiles": {
                "home_only_kw": (r_home["fleet"] * scale).tolist(),
                "work_only_kw": (r_work["fleet"] * scale).tolist(),
                "optimized_kw": (r_opt["fleet"] * scale).tolist(),
            },
        }

        # Tabla resumen
        cols = ["peak_kw", "peak_hour", "max_cell_peak_kw", "mean_kw", "load_factor_pct",
                "work_energy_share_pct", "unmet_share"]
        tab = pd.DataFrame({k: {c: v.get(c) for c in cols} for k, v in cases.items()}).T
        print(tab.round(3).to_string())
        print("  Mix óptimo (% a cargar en trabajo por hora de llegada):")
        for lab, xv in zip(bin_labels(), x_opt):
            print(f"    {lab}: {100 * xv:.0f}%")
        tab.round(4).to_csv(output_dir / f"mix_summary_{case.replace(' ', '_')}.csv")

    out_json = output_dir / "mix_results_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(to_py(out_results), f, ensure_ascii=False)

    print("\n[INFO] Generando figuras...")
    generate_figures(to_py(out_results), output_dir)
    print(f"[OK] Figuras, CSV y JSON guardados en: {output_dir}")
