"""Simulación de carga EV con agregación espacial a escala minutal y generación de figuras.

VERSIÓN INTEGRADA: 
- Simulación a 1 minuto de resolución.
- Generación automática de figuras combinadas (grid_load_profiles, grid_tradeoff).
- Cálculo dinámico de households desde la columna "Home".
"""

import json
import sys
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
from comun import CENSUS_TIF, PARTS, REPO, SIM_RESULTS, home_departures

# ========================================================
# CONFIGURACIÓN GENERAL Y RUTAS
# ========================================================

project_root = REPO
tif_path = CENSUS_TIF

study_cases = ["Kanaleneiland", "Oog in Al"]
scenarios = PARTS  # partes de la población del barrio
archetype_folder = "PC_electric"
population_scenario = "s01"

DAY_MAP = {"Mo": 0, "Tu": 1, "To": 1, "We": 2, "Th": 3, "Fr": 4, "Sa": 5, "Su": 6}
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# CONSTANTES DE TIEMPO (ESCALA MINUTAL)
N_DAYS = 7
STEPS_PER_HOUR = 60
WEEK_MINUTES = N_DAYS * 24 * STEPS_PER_HOUR   # 10080 minutos
N_WEEKS = 2                                   # la misma semana dos veces: la primera es de arranque
TOTAL_MINUTES = N_WEEKS * WEEK_MINUTES
WARMUP_MINUTES = WEEK_MINUTES                 # se evalua la segunda semana completa, de lunes a domingo
WINDOW_DAYS = (TOTAL_MINUTES - WARMUP_MINUTES) // (24 * STEPS_PER_HOUR)
CRS_WGS84 = "EPSG:4326"

# Parámetros de carga
P_CHARGE_KW = 3.7
E_CHARGE_PER_MIN = P_CHARGE_KW / STEPS_PER_HOUR
SOC_TARGET = 0.80
SOC_PRIORITY = 0.50
SOC_MIN_DEPARTURE = 0.50
BATT_MEAN, BATT_STD, BATT_MIN, BATT_MAX = 60.0, 10.0, 30.0, 100.0
SOC0_LOW, SOC0_HIGH = 0.50, 0.80
BATT_SEED = 123

# Optimización
DE_BOUNDS = [(0, 23 * 60), (0, 12 * 60)]  # Límite de retrasos en minutos
DE_MAXITER = 150      # solo por seguridad: la búsqueda para sola al converger
DE_POPSIZE = 10
DE_SEED = 412
SIM_SEED = 1234
N_OPT_SEEDS = 10        # sorteos del retraso con que se evalúa cada (mu, sigma) al optimizar
MAX_UNMET_SHARE = 0.01
PENALTY_KW = 1e6

N_EVAL_SEEDS = 20
RUN_SWEEP = True
SWEEP_MU = list(range(0, 23 * 60 + 1, 30))
SWEEP_SIGMA = list(range(0, 12 * 60 + 1, 30))
# --- NUEVO: parametros anadidos ---
HOUSEHOLD_COL = "family"   # identificador del hogar en los horarios de vehículos
OPT_CASES = {"unconstrained": None, "skipped_le_3pct": 0.03, "skipped_le_1pct": 0.01}  # limite de sesiones omitidas

MODES = {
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

# Estilo para los gráficos
C_UNC, C_DEL = "#2a78d6", "#eb6834"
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
    return Polygon([(lon, lat) for lat, lon in pts])

def normalize_id(x):
    if pd.isna(x): return None
    try:
        f = float(x)
        if f.is_integer(): return str(int(f))
    except: pass
    return str(x).strip()

def to_py(o):
    if isinstance(o, dict): return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)): return [to_py(v) for v in o]
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, np.integer): return int(o)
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
                    cells.append(p); cell_ids.append(f"cell_{r}_{c}")
        return gpd.GeoDataFrame({"cell_id": cell_ids, "geometry": cells}, crs=crs), crs

# ========================================================
# SIMULACIÓN (ESCALA MINUTAL)
# ========================================================

def read_schedules(study_case):
    """Lee los Excel de cada escenario que EXISTA. Devuelve (df concatenado, escenarios cargados, n de hogares)."""
    dfs, loaded, hh_counts, missing = [], [], [], []
    for sc in scenarios:
        p = SIM_RESULTS / sc / f"{study_case}_schedule_vehicle.xlsx"
        if not p.exists():
            missing.append(sc)
            continue
        df = pd.read_excel(p)
        df.columns = [str(c).strip() for c in df.columns]
        if not loaded:  # diagnostico: solo con el primer archivo
            print(f"  [DIAG] columnas: {list(df.columns)}")
            for c in ("Home", "family", "agent", "osm_id", "node"):
                if c in df.columns:
                    print(f"  [DIAG] {c:7s} dtype={df[c].dtype}  unicos={df[c].nunique():6d}  ejemplo={df[c].iloc[0]!r}")
        if HOUSEHOLD_COL is not None and HOUSEHOLD_COL in df.columns:
            hh_counts.append(df[HOUSEHOLD_COL].nunique())  # antes de filtrar por arquetipo
        df = df[df["archetype"] == archetype_folder].copy()
        df["scenario"] = sc
        dfs.append(df)
        loaded.append(sc)
    if not dfs:
        raise FileNotFoundError(f"No hay ningun Excel para {study_case} en {project_root / 'results'}")
    if missing:
        print(f"  [AVISO] escenarios sin archivo (no se usan ni cuentan en 'scale'): {missing}")
    households = int(sum(hh_counts))       # cada hogar está en una sola parte
    return pd.concat(dfs, ignore_index=True), loaded, households


def load_agents(study_case):
    pop = pd.read_parquet(project_root / "data" / population_scenario / study_case / "population" / "pop_building.parquet").dropna(subset=["osm_id", "lat", "lon"])
    pop["osm_id"] = pop["osm_id"].apply(normalize_id)
    grid_gdf, crs = extract_tif_grid_cells(tif_path, get_boundary(study_case))
    b_gdf = gpd.GeoDataFrame(pop, geometry=gpd.points_from_xy(pop["lon"], pop["lat"]), crs=CRS_WGS84).to_crs(crs)
    b_to_c = gpd.sjoin(b_gdf, grid_gdf, how="left").groupby("osm_id")["cell_id"].first().to_dict()

    df, loaded, households = read_schedules(study_case)
    df["minute_in"] = df["in"].astype(int)
    df["day_idx"] = df["day"].astype(str).str.strip().map(DAY_MAP)
    df = df.dropna(subset=["day_idx"])
    df["day_idx"] = df["day_idx"].astype(int)
    df["b_norm"] = df["osm_id" if "osm_id" in df.columns else "building_id"].apply(normalize_id)
    
    keys = ["scenario", "agent", "day_idx"]
    df = df.sort_values(keys + ["minute_in"])
    
    h_in = df[df["todo"] == "Home_in"].drop_duplicates(subset=keys, keep="first").copy()
    h_in["agent"] = h_in["scenario"] + "_" + h_in["agent"].astype(str)
    # Si aparca fuera de la malla del barrio, cuenta la celda de su casa
    homes = {}
    for sc in loaded:
        c = pd.read_parquet(project_root / "data" / sc / study_case / "population" / "pop_citizen.parquet", columns=["family", "Home"])
        homes.update(zip(zip([sc] * len(c), c["family"]), c["Home"].apply(normalize_id)))
    home = pd.Series([homes[k] for k in zip(h_in["scenario"], h_in["family"])], index=h_in.index)
    h_in["cell_id"] = h_in["b_norm"].map(b_to_c).fillna(home.map(b_to_c)).fillna("unassigned")
    daily = h_in[["agent", "scenario", "day_idx", "minute_in", "TEA [kWh]", "cell_id"]].rename(
        columns={"minute_in": "start_minute", "TEA [kWh]": "e_daily_kwh"}
    )
    
    dep = home_departures(df, keys)
    dep["agent"] = dep["scenario"] + "_" + dep["agent"].astype(str)
    
    diag = {"scenarios_loaded": loaded, "n_grid_cells": len(grid_gdf), "households_counted": households}
    return daily, dep, diag, households

def prep_tables(daily, dep):
    rng = np.random.default_rng(BATT_SEED)
    u_agents = daily["agent"].unique()
    batt = np.clip(rng.normal(BATT_MEAN, BATT_STD, size=len(u_agents)), BATT_MIN, BATT_MAX)
    soc0 = rng.uniform(SOC0_LOW, SOC0_HIGH, size=len(u_agents))
    daily["batt"] = daily["agent"].map(dict(zip(u_agents, batt)))
    daily["soc0"] = daily["agent"].map(dict(zip(u_agents, soc0)))

    dep_l = {(a, int(d)): int(m) for a, d, m in dep[["agent", "day_idx", "dep_minute"]].itertuples(index=False)}
    valid = daily[daily["cell_id"] != "unassigned"]
    tables = []
    for agent, g in valid.groupby("agent"):
        arr, e, d_arr = np.full(N_DAYS, -1), np.zeros(N_DAYS), np.full(N_DAYS, -1)
        cells = [None] * N_DAYS              # celda donde queda aparcado cada día
        for d, m_in, ek, cell in zip(g["day_idx"], g["start_minute"], g["e_daily_kwh"], g["cell_id"]):
            d = int(d)
            if 0 <= d < N_DAYS and arr[d] < 0:
                arr[d], e[d] = min(int(m_in), 1439), 0.0 if pd.isna(ek) else float(ek)
                cells[d] = cell
        for d in range(N_DAYS): d_arr[d] = dep_l.get((agent, d), -1)
        tables.append({
            "agent": agent, "scenario": str(g.iloc[0]["scenario"]), "cells": cells,
            "batt": float(g.iloc[0]["batt"]), "soc0": float(g.iloc[0]["soc0"]),
            "arr": arr, "e": e, "dep": d_arr
        })
    return tables

def next_departure(tb, d):
    """Minuto de la siguiente salida de casa despues del dia d (d cuenta desde el inicio de la simulacion; la semana se repite)."""
    for d2 in range(d + 1, d + N_DAYS + 1):
        if tb["dep"][d2 % N_DAYS] >= 0:
            return d2 * 1440 + tb["dep"][d2 % N_DAYS]
    return None


def sim_agent(tb, cfg, mu, sigma, rng, cnt, eng, cell_power=None):
    """
    La semana se simula N_WEEKS veces seguidas, asi que despues del domingo viene el lunes.
    cnt cuenta solo las sesiones de la ultima semana; eng, toda la simulacion.
    """
    size = TOTAL_MINUTES + WEEK_MINUTES + 1440        # lo que se carga despues del final no se pierde
    power = np.zeros(size)
    batt, soc = tb["batt"], tb["soc0"]
    eng[2] += soc * batt
    del_mode = mu > 0 or sigma > 0

    for d in range(N_WEEKS * N_DAYS):
        k = d % N_DAYS
        if tb["arr"][k] < 0: continue
        t_arr = d * 1440 + tb["arr"][k]
        one = float(t_arr >= WARMUP_MINUTES)          # 1 en la semana que se evalua
        t_dep = next_departure(tb, d) if cfg["real_departure"] else (d + 1) * 1440 + tb["arr"][k]

        eng[0] += min(tb["e"][k], soc * batt)
        soc = max(soc - tb["e"][k] / batt, 0.0)
        e_need = max(0.0, (SOC_TARGET - soc) * batt)

        if e_need > 0:
            cnt[0] += one
            delay = 0
            if del_mode:
                if soc < SOC_PRIORITY: cnt[2] += one
                else:
                    delay = int(max(0, rng.normal(mu, sigma)))
                    if delay > 0: cnt[1] += one

            t_start = t_arr + delay
            add = 0.0
            if t_start >= t_dep:
                cnt[3] += one                         # el coche se va antes de empezar
            else:
                dur = int(np.ceil(e_need / E_CHARGE_PER_MIN))
                t_end = min(t_start + dur, t_dep)
                if t_end > t_start:
                    steps = t_end - t_start
                    before = power[t_start:t_end].copy()
                    add = min(e_need, steps * E_CHARGE_PER_MIN)
                    power[t_start:t_end] += P_CHARGE_KW
                    over = steps * E_CHARGE_PER_MIN - add
                    if over > 0: power[t_end - 1] = P_CHARGE_KW * (1.0 - over / E_CHARGE_PER_MIN)
                    if cell_power is not None:   # cada carga, en la celda donde aparca ESE dia
                        cell = cell_power.setdefault(tb["cells"][k], np.zeros(size))
                        cell[t_start:t_end] += power[t_start:t_end] - before
            if add < e_need - 1e-9:
                cnt[4] += one
                eng[5] += (e_need - add) * one        # no servida por salida del vehiculo
            eng[1] += add
            if cfg["credit_partial_soc"]: soc = min(soc + add / batt, SOC_TARGET)
            elif e_need - add <= 0: soc = SOC_TARGET

        cnt[5] += one
        if soc < SOC_MIN_DEPARTURE - 1e-9: cnt[6] += one
        if soc < SOC_TARGET - 1e-6: cnt[7] += one

    eng[3] += soc * batt
    return power[:TOTAL_MINUTES]

def run_fleet(tables, cfg, mu, sigma, seed, collect=False):
    rng = np.random.default_rng(seed)
    fleet = np.zeros(TOTAL_MINUTES)
    cnt, eng = np.zeros(8), np.zeros(6)
    cell_power = {}
    for tb in tables:
        fleet += sim_agent(tb, cfg, mu, sigma, rng, cnt, eng, cell_power if collect else None)
    return {"fleet": fleet, "cnt": cnt, "eng": eng, "cell_power": cell_power}

def mean_run(tables, cfg, mu, sigma):
    """Pico medio y contadores de (mu, sigma) sobre N_OPT_SEEDS sorteos, siempre los mismos."""
    runs = [run_fleet(tables, cfg, mu, sigma, SIM_SEED + k) for k in range(N_OPT_SEEDS)]
    return float(np.mean([r["fleet"][WARMUP_MINUTES:].max() for r in runs])), sum(r["cnt"] for r in runs)


def delay_sweep(tables, cfg, scale, base_peak):
    rows = []
    for mu in SWEEP_MU:
        for sg in SWEEP_SIGMA:
            peak, cnt = mean_run(tables, cfg, mu, sg)
            rows.append({
                "mu_mins": mu, "sigma_mins": sg,
                "peak_kw": peak * scale,
                # cnt[3] registra las sesiones que se saltan por falta de tiempo
                "share_sessions_skipped": float(cnt[3] / max(cnt[0], 1))
            })
    return rows


def evaluate_seeds(tables, cfg, mu, sigma, scale):
    """Reevalua (mu, sigma) con N_EVAL_SEEDS semillas distintas (estimacion fuera de muestra)."""
    peaks, lfs, skipped, below_target = [], [], [], []
    for k in range(N_EVAL_SEEDS):
        r = run_fleet(tables, cfg, mu, sigma, SIM_SEED + 1000 + k)
        w = r["fleet"][WARMUP_MINUTES:] * scale
        peaks.append(w.max()); lfs.append(w.mean() / w.max() * 100)
        skipped.append(r["cnt"][3] / max(r["cnt"][0], 1))
        below_target.append(r["cnt"][7] / max(r["cnt"][5], 1))

    def stat(x):
        x = np.asarray(x, dtype=float)
        return {"mean": float(x.mean()), "std": float(x.std(ddof=1)), "min": float(x.min()), "max": float(x.max())}

    return {"n_seeds": N_EVAL_SEEDS, "peak_kw": stat(peaks), "load_factor_pct": stat(lfs),
            "share_sessions_skipped": stat(skipped), "share_departures_soc_below_target": stat(below_target)}

def optimize(tables, cfg, max_unmet, max_skipped=None):
    def obj(p):
        val, cnt = mean_run(tables, cfg, p[0], p[1])
        if cfg["feasibility_constraint"]:
            u = cnt[6] / max(cnt[5], 1)
            val += PENALTY_KW * max(0.0, u - max_unmet)
        if max_skipped is not None:
            sk = cnt[3] / max(cnt[0], 1)
            val += PENALTY_KW * max(0.0, sk - max_skipped)
        return val
    return differential_evolution(obj, bounds=DE_BOUNDS, maxiter=DE_MAXITER, popsize=DE_POPSIZE,
                                  seed=DE_SEED, disp=False, polish=False, tol=1e-2)

def summarize(r, scale, n_ev, households):
    fl = r["fleet"] * scale
    w = fl[WARMUP_MINUTES:]
    t = WARMUP_MINUTES + int(np.argmax(w))
    cnt, eng = r["cnt"], r["eng"]
    sessions, deps = max(cnt[0], 1), max(cnt[5], 1)
    peak = float(w.max())
    out = {
        "peak_kw": peak,
        "peak_day": DAY_NAMES[t // 1440 % N_DAYS],
        "peak_time": f"{(t % 1440) // 60:02d}:{t % 60:02d}",
        "peak_kw_15min": float(w.reshape(-1, 15).mean(axis=1).max()),
        "peak_kw_60min": float(w.reshape(-1, 60).mean(axis=1).max()),
        "peak_kw_per_ev": peak / n_ev,
        "peak_kw_per_100_households": peak / households * 100 if households > 0 else None,
        "mean_kw": float(w.mean()),
        "energy_window_kwh": float(w.sum() / STEPS_PER_HOUR),
        "load_factor_pct": float(w.mean() / peak * 100) if peak > 0 else 0.0,
        "coincidence_factor": peak / (n_ev * P_CHARGE_KW),
        "share_sessions_delayed": float(cnt[1] / sessions),
        "share_sessions_skipped": float(cnt[3] / sessions),
        "share_sessions_incomplete": float(cnt[4] / sessions),
        "unmet_share": float(cnt[6] / deps),                       # salidas con SoC < 50 %
        "share_departures_soc_below_target": float(cnt[7] / deps),  # salidas con SoC < 80 %
        "energy_total_horizon_delivered_kwh": float(eng[1] * scale),
        "energy_total_horizon_consumed_kwh": float(eng[0] * scale),
        "energy_balance_residual_kwh": float((eng[1] - eng[0] - (eng[3] - eng[2])) * scale),
        "energy_stored_end_kwh": float(eng[3] * scale),            # en las baterias, tras la ultima sesion
        "energy_unmet_due_to_departure_kwh": float(eng[5] * scale),
        "daily_peak_window_kw": w.reshape(-1, 1440).max(axis=1).tolist(),
    }
    if r.get("cell_power"):
        cp = np.array([c[WARMUP_MINUTES:TOTAL_MINUTES] * scale for c in r["cell_power"].values()])
        pk = cp.max(axis=1)
        out["cells"] = {"n_cells_with_ev": int(len(pk)), "cell_peak_max_kw": float(pk.max()),
                        "cell_peak_p90_kw": float(np.percentile(pk, 90))}
    return out

# ========================================================
# GENERACIÓN DE FIGURAS
# ========================================================

def generate_academic_figures(results_dict, output_folder):
    out = Path(output_folder)
    out.mkdir(parents=True, exist_ok=True)
    districts = results_dict["districts"]
    names = list(districts.keys())

    # --- Figure 1: Load Profiles ---
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True)
    for ax, n in zip(axes, names):
        M = districts[n]["modes"]["corrected"]
        b = np.array(M["profiles"]["baseline_kw_15min"]); o = np.array(M["profiles"]["optimized_kw_15min"])
        h = (np.arange(len(b)) + 0.5) * 0.25   # horas (medias de 15 min)
        ax.plot(h, b, color=C_UNC, lw=1.6, label="Uncontrolled (immediate charging)")
        ax.plot(h, o, color=C_DEL, lw=1.6, ls="--", label="Distributed delay (optimised for each district)")
        ax.set_xlim(0, 168); ax.set_ylim(bottom=0)
        ax.set_ylabel("Charging power, 15-min mean (kW)")
        ax.set_title(f"{n}: {M['n_ev_effective']:.0f} EVs; optimum $\\mu$ = {M['optimizer']['mu_mins']/60:.1f} h, $\\sigma$ = {M['optimizer']['sigma_mins']/60:.1f} h", fontsize=10, loc="left")
    hh, ll = axes[0].get_legend_handles_labels()
    fig.legend(hh, ll, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02), fontsize=8.5)
    axes[1].set_xticks(np.arange(0, 169, 24)); axes[1].set_xticklabels(DAY_NAMES + [""])
    axes[1].set_xlabel("Simulated day (ticks at 00:00)")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out / "grid_load_profiles.pdf")
    fig.savefig(out / "grid_load_profiles.png")
    plt.close(fig)

    # --- Figure 2: Trade-off ---
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, n in zip(axes, names):
        M = districts[n]["modes"]["corrected"]
        base_peak = M["baseline"]["peak_kw"]
        sw = M["sweep"]
        
        # Recuperamos la métrica original de sesiones saltadas
        x = np.array([r["share_sessions_skipped"] * 100 for r in sw])
        y = np.array([(1 - r["peak_kw"] / base_peak) * 100 for r in sw])
        
        ax.scatter(x, y, s=5, alpha=0.35, linewidths=0, color="#9a9992", zorder=2, label="(μ, σ) grid")
        
        # Frontera (lower-envelope)
        order = np.argsort(x)
        xs, ys = x[order], y[order]
        fx, fy, best = [], [], -1e9
        for xi, yi in zip(xs, ys):
            if yi > best:
                best = yi; fx.append(xi); fy.append(yi)
        
        if len(fx) > 0:
            ax.step(fx + [max(x.max(), 20)], fy + [fy[-1]], where="post", color=C_UNC, lw=1.6, zorder=3, label="Grid frontier")
        
        # Las soluciones, con la media de los mismos sorteos que la malla
        point = lambda o: (o["mean_share_skipped"] * 100, (1 - o["obj"] / base_peak) * 100)
        ox, oy = point(M["optima"]["unconstrained"])
        ax.scatter([ox], [oy], s=46, color=C_DEL, edgecolor="white", linewidth=1.2, zorder=4, label="Optimiser solution")

        for name, mk in (("skipped_le_3pct", "s"), ("skipped_le_1pct", "^")):
            O = M["optima"][name]
            px, py = point(O)
            ax.scatter([px], [py], s=40, marker=mk,
                       color=C_DEL, edgecolor="white", linewidth=1.0, zorder=4,
                       label=f"Optimiser, ≤{int(round(O['limit'] * 100))} % skipped")
        
        ax.set_xlabel("Sessions skipped (%)"); ax.set_title(n, fontsize=10, loc="left")
        ax.set_xlim(-0.5, max(25, ox + 2)); ax.set_ylim(-5, max(70, y.max() + 10))
    
    axes[0].set_ylabel("Peak reduction vs. uncontrolled (%)")
    axes[0].legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "grid_tradeoff.pdf")
    fig.savefig(out / "grid_tradeoff.png")
    plt.close(fig)

# ========================================================
# EJECUCIÓN PRINCIPAL
# ========================================================

def block_mean(x, w):
    return x.reshape(-1, w).mean(axis=1)


def save_cell_table(case, tables, runs, scale):
    """
    Una fila por celda de 100 m: energía al día, potencia media y potencia máxima, sin control
    y con cada optimización. Es demanda de carga en kW; no hay tensiones ni límites de la red.
    """
    grid, crs = extract_tif_grid_cells(tif_path, get_boundary(case))
    center = gpd.GeoSeries(grid.geometry.centroid, crs=crs).to_crs(CRS_WGS84)
    out = pd.DataFrame({"cell_id": grid["cell_id"], "lat": center.y, "lon": center.x})
    parked = pd.DataFrame([(c, tb["agent"]) for tb in tables for c in tb["cells"] if c], columns=["cell_id", "agent"])
    out["n_ev"] = out["cell_id"].map(parked.groupby("cell_id")["agent"].nunique()).fillna(0).astype(int)
    for name, r in runs.items():
        kw = {c: p[WARMUP_MINUTES:TOTAL_MINUTES] * scale for c, p in r["cell_power"].items()}
        out[f"{name}_kwh_per_day"] = out["cell_id"].map({c: p.sum() / STEPS_PER_HOUR / WINDOW_DAYS for c, p in kw.items()})
        out[f"{name}_mean_kw"] = out["cell_id"].map({c: p.mean() for c, p in kw.items()})
        out[f"{name}_peak_kw"] = out["cell_id"].map({c: p.max() for c, p in kw.items()})
    out.fillna(0.0).round(4).to_csv(output_dir / f"cells_charging_{case.replace(' ', '_')}.csv", index=False)


def main():
    out_results = {
        "config": {
            "P_CHARGE_KW": P_CHARGE_KW, "SOC_TARGET": SOC_TARGET, "SOC_PRIORITY": SOC_PRIORITY,
            "SOC_MIN_DEPARTURE": SOC_MIN_DEPARTURE, "BATT": [BATT_MEAN, BATT_STD, BATT_MIN, BATT_MAX],
            "SOC0": [SOC0_LOW, SOC0_HIGH], "N_DAYS": N_DAYS, "N_WEEKS": N_WEEKS, "WARMUP_MINUTES": WARMUP_MINUTES,
            "DE": {"bounds": DE_BOUNDS, "maxiter": DE_MAXITER, "popsize": DE_POPSIZE, "seed": DE_SEED},
            "SIM_SEED": SIM_SEED, "N_OPT_SEEDS": N_OPT_SEEDS, "N_EVAL_SEEDS": N_EVAL_SEEDS, "MAX_UNMET_SHARE": MAX_UNMET_SHARE,
            "SWEEP_MU_STEP_MIN": SWEEP_MU[1] - SWEEP_MU[0] if len(SWEEP_MU) > 1 else None,
            "SWEEP_SIGMA_STEP_MIN": SWEEP_SIGMA[1] - SWEEP_SIGMA[0] if len(SWEEP_SIGMA) > 1 else None,
            "OPT_CASES": OPT_CASES, "MODES": MODES, "HOUSEHOLD_COL": HOUSEHOLD_COL,
        },
        "districts": {},
    }

    for case in study_cases:
        print(f"\n[INFO] === {case} ===")
        daily, dep, diag, households = load_agents(case)
        tables = prep_tables(daily, dep)

        n_scen = len(diag["scenarios_loaded"])
        scale = 1.0
        n_ev = len(tables) * scale
        print(f"  [INFO] Escenarios cargados: {n_scen} {diag['scenarios_loaded']} | EV totales: {len(tables)} | EV por escenario: {n_ev:.1f}")
        print(f"  [INFO] Hogares contados: {households}")

        arr_h = np.zeros((N_DAYS, 24), dtype=int)
        dep_h = np.zeros((N_DAYS, 24), dtype=int)
        for tb in tables:
            for d in range(N_DAYS):
                if tb["arr"][d] >= 0: arr_h[d, tb["arr"][d] // 60] += 1
                if tb["dep"][d] >= 0: dep_h[d, min(tb["dep"][d] // 60, 23)] += 1

        out_results["districts"][case] = {
            "diagnostics": diag, "households": households,
            "fleet": {"n_ev_total_all_scenarios": len(tables), "n_scenarios": n_scen,
                      "n_ev_per_scenario": pd.Series([t["scenario"] for t in tables]).value_counts().sort_index().to_dict(),
                      "scale": scale},
            "arrivals_day_by_hour_sum_over_scenarios": arr_h.tolist(),
            "departures_day_by_hour_sum_over_scenarios": dep_h.tolist(),
            "modes": {},
        }

        for mode, cfg in MODES.items():
            print(f"[INFO] Modo {mode}: baseline...")
            rb = run_fleet(tables, cfg, 0, 0, SIM_SEED, collect=True)
            max_unmet = max(MAX_UNMET_SHARE, float(rb["cnt"][6] / max(rb["cnt"][5], 1)))
            sb = summarize(rb, scale, n_ev, households)

            optima, cell_runs = {}, {"uncontrolled": rb}
            for name, lim in OPT_CASES.items():
                print(f"[INFO] Modo {mode}: optimizacion '{name}' (limite sesiones omitidas = {lim})...")
                res = optimize(tables, cfg, max_unmet, lim)
                mu, sigma = float(res.x[0]), float(res.x[1])
                ro = run_fleet(tables, cfg, mu, sigma, SIM_SEED, collect=True)
                cell_runs[name] = ro
                cnt_ = mean_run(tables, cfg, mu, sigma)[1]
                optima[name] = {
                    "mean_share_skipped": float(cnt_[3] / max(cnt_[0], 1)),
                    "limit": lim, "mu_mins": mu, "sigma_mins": sigma, "obj": float(res.fun),
                    "nfev": int(res.nfev), "success": bool(res.success),
                    "summary": summarize(ro, scale, n_ev, households),
                    "stochastic_check": evaluate_seeds(tables, cfg, mu, sigma, scale),
                    "profile_15min_kw": block_mean(ro["fleet"][WARMUP_MINUTES:] * scale, 15).tolist(),
                }
                o_ = optima[name]["summary"]; s_ = optima[name]["stochastic_check"]
                print(f"    mu={mu/60:.1f} h, sigma={sigma/60:.1f} h | pico {o_['peak_kw']:.1f} kW "
                      f"(20 semillas: {s_['peak_kw']['mean']:.1f} +- {s_['peak_kw']['std']:.1f}) | omitidas {o_['share_sessions_skipped']*100:.1f} %")

            save_cell_table(case, tables, cell_runs, scale)
            sweep = delay_sweep(tables, cfg, scale, sb["peak_kw"]) if RUN_SWEEP else []
            unc = optima["unconstrained"]
            out_results["districts"][case]["modes"][mode] = {
                "n_ev_effective": n_ev,
                "optimizer": {"mu_mins": unc["mu_mins"], "sigma_mins": unc["sigma_mins"], "obj": unc["obj"]},
                "baseline": sb,
                "optimized": unc["summary"],
                "stochastic_check": unc["stochastic_check"],
                "optima": {k: {kk: vv for kk, vv in v.items() if kk != "profile_15min_kw"} for k, v in optima.items()},
                "sweep": sweep,
                "profiles": {
                    "baseline_kw_15min": block_mean(rb["fleet"][WARMUP_MINUTES:] * scale, 15).tolist(),
                    "optimized_kw_15min": unc["profile_15min_kw"],
                },
            }
            print(f"  Pico base: {sb['peak_kw']:.1f} kW -> Pico opt: {unc['summary']['peak_kw']:.1f} kW")

    out_json = output_dir / "grid_results_summary_min.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(to_py(out_results), f, ensure_ascii=False)

    print("\n[INFO] Generando figuras de publicacion...")
    generate_academic_figures(to_py(out_results), output_dir)
    print(f"[OK] Figuras y resumen JSON guardados en: {output_dir}")


if __name__ == "__main__":
    main()