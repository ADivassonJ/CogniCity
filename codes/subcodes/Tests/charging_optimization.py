"""
Charging of the electric cars at home, minute by minute: immediate charging against a
random delay optimised to lower the peak of the district.

    python charging_optimization.py --area Kanaleneiland "Oog in Al"

Each car arrives home, waits a delay drawn from a normal(mu, sigma) and charges until
its target or until it leaves. mu and sigma are optimised three times: without limits,
and with at most 3 % or 1 % of the charging sessions skipped.

This is charging demand in kW, for the district and for each 100 m cell. There are no
voltages or limits of the electrical grid.
"""

import json

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from common import electric_cars, options, save, to_python

# ========================================================
# SETTINGS
# ========================================================

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# TIME CONSTANTS (MINUTE SCALE)
N_DAYS = 7
STEPS_PER_HOUR = 60
TOTAL_MINUTES = N_DAYS * 24 * STEPS_PER_HOUR  # 10080 minutes
WARMUP_MINUTES = 48 * STEPS_PER_HOUR          # 2880 minutes
WINDOW_DAYS = (TOTAL_MINUTES - WARMUP_MINUTES) // (24 * STEPS_PER_HOUR)

# Charging parameters
P_CHARGE_KW = 3.7
E_CHARGE_PER_MIN = P_CHARGE_KW / STEPS_PER_HOUR
SOC_TARGET = 0.80
SOC_PRIORITY = 0.50
SOC_MIN_DEPARTURE = 0.50
BATT_MEAN, BATT_STD, BATT_MIN, BATT_MAX = 60.0, 10.0, 30.0, 100.0
SOC0_LOW, SOC0_HIGH = 0.50, 0.80
BATT_SEED = 123

# Optimisation
DE_BOUNDS = [(0, 23 * 60), (0, 12 * 60)]  # Limits of the delays in minutes
DE_MAXITER = 15
DE_POPSIZE = 5
DE_SEED = 412
SIM_SEED = 1234
MAX_UNMET_SHARE = 0.01
PENALTY_KW = 1e6

N_EVAL_SEEDS = 20
RUN_SWEEP = True
SWEEP_MU = list(range(0, 24 * 60, 30))
SWEEP_SIGMA = list(range(0, 12 * 60 + 1, 30))
OPT_CASES = {"unconstrained": None, "skipped_le_3pct": 0.03, "skipped_le_1pct": 0.01}  # limit of skipped sessions

RULES = dict(real_departure=True, credit_partial_soc=True, fix_last_hour=True, feasibility_constraint=True)

# Plot style
C_UNC, C_DEL = "#2a78d6", "#eb6834"
# ========================================================
# SIMULATION (MINUTE SCALE)
# ========================================================

def set_power(kw):
    global P_CHARGE_KW, E_CHARGE_PER_MIN
    P_CHARGE_KW, E_CHARGE_PER_MIN = kw, kw / STEPS_PER_HOUR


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
        cells = [None] * N_DAYS              # cell where the car is parked each day
        for d, m_in, ek, cell in zip(g["day_idx"], g["start_minute"], g["e_daily_kwh"], g["cell_id"]):
            d = int(d)
            if 0 <= d < N_DAYS and arr[d] < 0:
                arr[d], e[d] = min(int(m_in), 1439), 0.0 if pd.isna(ek) else float(ek)
                cells[d] = cell
        for d in range(N_DAYS): d_arr[d] = dep_l.get((agent, d), -1)
        tables.append({
            "agent": agent, "part": str(g.iloc[0]["part"]), "cells": cells,
            "batt": float(g.iloc[0]["batt"]), "soc0": float(g.iloc[0]["soc0"]),
            "arr": arr, "e": e, "dep": d_arr
        })
    return tables

def sim_agent(tb, cfg, mu, sigma, rng, cnt, eng, cell_power=None):
    horizon = TOTAL_MINUTES
    power = np.zeros(horizon)
    batt, soc = tb["batt"], tb["soc0"]
    eng[2] += soc * batt
    del_mode = mu > 0 or sigma > 0

    for d in range(N_DAYS):
        if tb["arr"][d] < 0: continue
        t_arr = d * 1440 + tb["arr"][d]
        if t_arr >= horizon: break

        t_dep, nxt = horizon, False
        if cfg["real_departure"]:
            for d2 in range(d + 1, N_DAYS):
                if tb["dep"][d2] >= 0:
                    t_dep, nxt = d2 * 1440 + tb["dep"][d2], True
                    break
        else:
            t_dep, nxt = (d + 1) * 1440 + tb["arr"][d], True

        eng[0] += min(tb["e"][d], soc * batt)   # consumed: with the SoC BEFORE the trip
        soc = max(soc - tb["e"][d] / batt, 0.0)
        e_need = max(0.0, (SOC_TARGET - soc) * batt)

        if e_need > 0:
            cnt[0] += 1
            delay = 0
            if del_mode:
                if soc < SOC_PRIORITY: cnt[2] += 1
                else:
                    delay = int(max(0, rng.normal(mu, sigma)))
                    if delay > 0: cnt[1] += 1
            
            t_start = t_arr + delay
            add = 0.0
            if t_start >= t_dep:
                cnt[3] += 1
            else:
                dur = int(np.ceil(e_need / E_CHARGE_PER_MIN))
                t_end = min(t_start + dur, min(t_dep, horizon))
                if t_end > t_start:
                    steps = t_end - t_start
                    before = power[t_start:t_end].copy()
                    add = min(e_need, steps * E_CHARGE_PER_MIN)
                    power[t_start:t_end] += P_CHARGE_KW
                    over = steps * E_CHARGE_PER_MIN - add
                    if over > 0 and (t_end < horizon or cfg["fix_last_hour"]):
                        power[t_end - 1] = P_CHARGE_KW * (1.0 - over / E_CHARGE_PER_MIN)
                    if cell_power is not None:   # each charge goes to the cell where the car is parked THAT day
                        cell = cell_power.setdefault(tb["cells"][d], np.zeros(horizon))
                        cell[t_start:t_end] += power[t_start:t_end] - before
            if add < e_need - 1e-9:
                cnt[4] += 1
                if t_dep >= horizon: eng[4] += e_need - add   # not served because the horizon ends
                else: eng[5] += e_need - add                  # not served because the vehicle leaves
            eng[1] += add
            if cfg["credit_partial_soc"]: soc = min(soc + add / batt, SOC_TARGET)
            elif e_need - add <= 0: soc = SOC_TARGET

        if nxt:
            cnt[5] += 1
            if soc < SOC_MIN_DEPARTURE - 1e-9: cnt[6] += 1
            if soc < SOC_TARGET - 1e-6: cnt[7] += 1
    
    eng[3] += soc * batt
    return power

def run_fleet(tables, cfg, mu, sigma, seed, collect=False):
    rng = np.random.default_rng(seed)
    fleet = np.zeros(TOTAL_MINUTES)
    cnt, eng = np.zeros(8), np.zeros(6)
    cell_power = {}
    for tb in tables:
        fleet += sim_agent(tb, cfg, mu, sigma, rng, cnt, eng, cell_power if collect else None)
    return {"fleet": fleet, "cnt": cnt, "eng": eng, "cell_power": cell_power}

def delay_sweep(tables, cfg, scale):
    rows = []
    for mu in SWEEP_MU:
        for sg in SWEEP_SIGMA:
            r = run_fleet(tables, cfg, mu, sg, SIM_SEED)
            fleet_kw = r["fleet"][WARMUP_MINUTES:] * scale
            # cnt[3] counts the sessions skipped for lack of time
            skipped = r["cnt"][3] / max(r["cnt"][0], 1)
            rows.append({
                "mu_mins": mu, "sigma_mins": sg,
                "peak_kw": float(fleet_kw.max()),
                "share_sessions_skipped": float(skipped)
            })
    return rows


def evaluate_seeds(tables, cfg, mu, sigma, scale):
    """Evaluate (mu, sigma) again with N_EVAL_SEEDS different seeds (out-of-sample estimate)."""
    peaks, lfs, skipped, below_target = [], [], [], []
    for k in range(N_EVAL_SEEDS):
        r = run_fleet(tables, cfg, mu, sigma, SIM_SEED + 1 + k)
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
        r = run_fleet(tables, cfg, p[0], p[1], SIM_SEED)
        val = r["fleet"][WARMUP_MINUTES:].max()
        if cfg["feasibility_constraint"]:
            u = r["cnt"][6] / max(r["cnt"][5], 1)
            val += PENALTY_KW * max(0.0, u - max_unmet)
        if max_skipped is not None:
            sk = r["cnt"][3] / max(r["cnt"][0], 1)
            val += PENALTY_KW * max(0.0, sk - max_skipped)
        return val
    return differential_evolution(obj, bounds=DE_BOUNDS, maxiter=DE_MAXITER, popsize=DE_POPSIZE,
                                  seed=DE_SEED, disp=False, polish=False)

def summarize(r, scale, n_ev, households):
    fl = r["fleet"] * scale
    w = fl[WARMUP_MINUTES:]
    t = WARMUP_MINUTES + int(np.argmax(w))
    cnt, eng = r["cnt"], r["eng"]
    sessions, deps = max(cnt[0], 1), max(cnt[5], 1)
    peak = float(w.max())
    out = {
        "peak_kw": peak,
        "peak_day": DAY_NAMES[t // 1440],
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
        "unmet_share": float(cnt[6] / deps),                       # departures with SoC < 50 %
        "share_departures_soc_below_target": float(cnt[7] / deps),  # departures with SoC < 80 %
        "energy_total_horizon_delivered_kwh": float(eng[1] * scale),
        "energy_total_horizon_consumed_kwh": float(eng[0] * scale),
        "energy_balance_residual_kwh": float((eng[1] - eng[0] - (eng[3] - eng[2])) * scale),
        "energy_unmet_truncated_by_horizon_kwh": float(eng[4] * scale),
        "energy_unmet_due_to_departure_kwh": float(eng[5] * scale),
        "daily_peak_window_kw": w.reshape(-1, 1440).max(axis=1).tolist(),
    }
    if r.get("cell_power"):
        cp = np.array([c[WARMUP_MINUTES:] * scale for c in r["cell_power"].values()])
        pk = cp.max(axis=1)
        out["cells"] = {"n_cells_with_ev": int(len(pk)), "cell_peak_max_kw": float(pk.max()),
                        "cell_peak_p90_kw": float(np.percentile(pk, 90))}
    return out

# ========================================================
# CREATE THE FIGURES
# ========================================================

def load_profiles(args, districts):
    fig, axes = plt.subplots(len(districts), 1, figsize=(7.2, 2.6 * len(districts)), sharex=True, squeeze=False)
    for ax, (name, M) in zip(axes[:, 0], districts.items()):
        optimum = M["optima"]["unconstrained"]
        for profile, colour, style, label in (
                (M["profiles"]["baseline_kw_15min"], C_UNC, "-", "Uncontrolled (immediate charging)"),
                (M["profiles"]["optimized_kw_15min"], C_DEL, "--", "Distributed delay (optimised)")):
            ax.plot((np.arange(len(profile)) + 0.5) * 0.25, profile, color=colour, ls=style, lw=1.6, label=label)
        ax.axvspan(0, WARMUP_MINUTES / 60, color="#888888", alpha=0.12, lw=0)
        ax.set(xlim=(0, 168), ylim=(0, None), ylabel="Charging power (kW)", xticks=np.arange(0, 169, 24))
        ax.set_title(f"{name}: {M['n_ev']} EVs; $\\mu$ = {optimum['mu_mins'] / 60:.1f} h, "
                     f"$\\sigma$ = {optimum['sigma_mins'] / 60:.1f} h", fontsize=10, loc="left")
    axes[-1, 0].set_xticklabels(DAY_NAMES + [""])
    axes[-1, 0].set_xlabel("Simulated day (ticks at 00:00; the first two days are a warm-up)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1))
    fig.tight_layout()
    save(fig, args, "charging_profiles")


def trade_off(args, districts):
    """Reduction of the peak against sessions skipped, for a grid of delays and for the optima."""
    fig, axes = plt.subplots(1, len(districts), figsize=(4.2 * len(districts), 3.4), sharey=True, squeeze=False)
    for ax, (name, M) in zip(axes[0], districts.items()):
        base = M["baseline"]["peak_kw"]
        x = np.array([p["share_sessions_skipped"] * 100 for p in M["sweep"]])
        y = np.array([(1 - p["peak_kw"] / base) * 100 for p in M["sweep"]])
        ax.scatter(x, y, s=5, alpha=0.35, linewidths=0, color="#9a9992", label="Grid of (μ, σ)")
        order = np.argsort(x)
        ax.step(x[order], np.maximum.accumulate(y[order]), where="post", color=C_UNC, lw=1.6, label="Frontier")
        for optimum, marker in zip(M["optima"].values(), ("o", "s", "^")):
            limit, o = optimum["limit"], optimum["summary"]
            ax.scatter(o["share_sessions_skipped"] * 100, (1 - o["peak_kw"] / base) * 100, s=45, marker=marker,
                       color=C_DEL, edgecolor="white", zorder=4,
                       label="Optimum" + (f", ≤{limit * 100:.0f} % skipped" if limit else ""))
        ax.set(title=name, xlabel="Sessions skipped (%)", xlim=(-0.5, 25), ylim=(-5, max(70, y.max() + 10)))
    axes[0, 0].set_ylabel("Peak reduction (%)")
    axes[0, -1].legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=9)
    fig.tight_layout()
    save(fig, args, "charging_trade_off")


# ========================================================
# MAIN EXECUTION
# ========================================================

def block_mean(x, w):
    return x.reshape(-1, w).mean(axis=1)


def save_cell_table(args, area, grid, tables, runs):
    """One row per 100 m cell: energy per day, mean and peak power, uncontrolled and with each optimisation."""
    centre = gpd.GeoSeries(grid.geometry.centroid, crs=grid.crs).to_crs("EPSG:4326")
    out = pd.DataFrame({"cell_id": grid["cell_id"], "lat": centre.y, "lon": centre.x})
    parked = pd.DataFrame([(c, tb["agent"]) for tb in tables for c in tb["cells"] if c], columns=["cell_id", "agent"])
    out["n_ev"] = out["cell_id"].map(parked.groupby("cell_id")["agent"].nunique()).fillna(0).astype(int)
    for name, r in runs.items():
        kw = {c: p[WARMUP_MINUTES:] for c, p in r["cell_power"].items()}
        out[f"{name}_kwh_per_day"] = out["cell_id"].map({c: p.sum() / STEPS_PER_HOUR / WINDOW_DAYS for c, p in kw.items()})
        out[f"{name}_mean_kw"] = out["cell_id"].map({c: p.mean() for c, p in kw.items()})
        out[f"{name}_peak_kw"] = out["cell_id"].map({c: p.max() for c, p in kw.items()})
    file = args.out / f"charging_cells_{area.replace(' ', '_')}.csv"
    out.fillna(0.0).round(4).to_csv(file, index=False)
    print(f"[OK] {file}")


def study(args, area):
    _, daily, departures, grid, households = electric_cars(args, area)
    tables = prep_tables(daily, departures)
    n_ev = len(tables)
    print(f"\n=== {area}: {n_ev} electric cars in use, {households} households ===")

    base = run_fleet(tables, RULES, 0, 0, SIM_SEED, collect=True)
    summary = summarize(base, 1.0, n_ev, households)
    print(f"  Uncontrolled: peak of {summary['peak_kw']:.1f} kW ({summary['peak_day']} {summary['peak_time']})")

    # The optimum may not leave more cars with a low battery than immediate charging does
    max_unmet = max(MAX_UNMET_SHARE, float(base["cnt"][6] / max(base["cnt"][5], 1)))
    optima, runs = {}, {"uncontrolled": base}
    for name, limit in OPT_CASES.items():
        result = optimize(tables, RULES, max_unmet, limit)
        mu, sigma = map(float, result.x)
        runs[name] = run_fleet(tables, RULES, mu, sigma, SIM_SEED, collect=True)
        optima[name] = {"limit": limit, "mu_mins": mu, "sigma_mins": sigma, "obj": float(result.fun),
                        "summary": summarize(runs[name], 1.0, n_ev, households),
                        "stochastic_check": evaluate_seeds(tables, RULES, mu, sigma, 1.0)}
        o, other = optima[name]["summary"], optima[name]["stochastic_check"]["peak_kw"]
        print(f"  {name}: delay {mu / 60:.1f} ± {sigma / 60:.1f} h, peak of {o['peak_kw']:.1f} kW "
              f"({N_EVAL_SEEDS} other seeds: {other['mean']:.1f} ± {other['std']:.1f}), "
              f"{o['share_sessions_skipped'] * 100:.1f} % of the sessions skipped")

    save_cell_table(args, area, grid, tables, runs)
    return {"n_ev": n_ev, "households": households, "baseline": summary, "optima": optima,
            "sweep": delay_sweep(tables, RULES, 1.0),
            "profiles": {"baseline_kw_15min": block_mean(base["fleet"], 15).tolist(),
                         "optimized_kw_15min": block_mean(runs["unconstrained"]["fleet"], 15).tolist()}}


def main():
    args = options(__doc__, power=dict(type=float, default=P_CHARGE_KW, help="charging power in kW (default: 3.7)"))
    set_power(args.power)
    districts = {area: study(args, area) for area in args.area}
    file = args.out / "charging_optimization.json"
    file.write_text(json.dumps(to_python(districts), ensure_ascii=False), encoding="utf-8")
    print(f"[OK] {file}")
    load_profiles(args, districts)
    trade_off(args, districts)


if __name__ == "__main__":
    main()
