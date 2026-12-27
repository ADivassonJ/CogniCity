"""
Charging of the electric cars at home against charging at work, and the best mix of both.

    python charging_home_vs_work.py --area Kanaleneiland

Study:
  1) home_only : everyone charges on arrival at home (Home_in), nothing at work.
  2) work_only : those who work INSIDE the district charge at work (on arrival at WoS);
                 the rest (work outside the district / virtual) can only charge at home.
  3) optimized : an evolutionary algorithm (differential evolution) decides what % of the energy
                 is charged at work, depending on the time of arrival at work.

Rules of the district:
  - Work sessions whose building is not in the district (no osm_id, "virtual_...",
    or outside the grid) are IGNORED in the analysis of the district.
  - Only WoS sessions whose building is in a grid cell count as "charging at work".

Resolution: 1 minute. No random delays: charging always starts on arrival.
"""

import json
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from common import electric_cars, options, save, to_python

# ========================================================
# SETTINGS
# ========================================================

# Value(s) of the "todo" column that identify the work/study activity
WORK_TODOS = {"WoS"}

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# Time (minute scale)
N_DAYS = 7
STEPS_PER_HOUR = 60
TOTAL_MINUTES = N_DAYS * 24 * STEPS_PER_HOUR
HORIZON = TOTAL_MINUTES
WARMUP_MINUTES = 48 * STEPS_PER_HOUR
WINDOW_DAYS = (TOTAL_MINUTES - WARMUP_MINUTES) // (24 * STEPS_PER_HOUR)

# Charging parameters
P_CHARGE_KW = 3.7
E_CHARGE_PER_MIN = P_CHARGE_KW / STEPS_PER_HOUR
SOC_TARGET = 0.80
SOC_MIN_DEPARTURE = 0.50
BATT_MEAN, BATT_STD, BATT_MIN, BATT_MAX = 60.0, 10.0, 30.0, 100.0
SOC0_LOW, SOC0_HIGH = 0.50, 0.80
BATT_SEED = 123

# Fraction of the daily energy used BEFORE arriving at work (home->work trip).
# The rest is used afterwards (return home and other trips).
COMMUTE_SHARE_BEFORE_WORK = 0.5

# Mix: bins of time of arrival at work; the optimiser sets a % of charging at work per bin
MIX_EDGES_H = [0, 7, 8, 9, 10, 12, 24]
MIX_EDGES_MIN = np.array(MIX_EDGES_H[:-1]) * 60
K_BINS = len(MIX_EDGES_MIN)

# Optimisation
OBJECTIVE = "district"       # "district": total peak of the district | "cell": highest peak per cell (100 m)
TIEBREAK_W = 1e-3            # tie-break (standard deviation of the load) to avoid flat plateaus
MAX_UNMET_SHARE = 0.01
PENALTY_KW = 1e6
DE_MAXITER = 60
DE_POPSIZE = 12
DE_SEED = 412

RUN_SWEEP = True
SWEEP_X = np.round(np.arange(0.0, 1.0001, 0.05), 2)

# Plot style
C_HOME, C_WORK, C_OPT = "#2a78d6", "#3a9a5b", "#eb6834"
INK, INK2 = "#0b0b0b", "#52514e"
# ========================================================
# DATA LOADING
# ========================================================

def work_sessions(cars):
    """Longest stay at work of each car and day, when the workplace is inside the district."""
    keys = ["part", "agent", "day_idx"]
    work = cars[cars["todo"].isin(WORK_TODOS)]
    inside = work[work["cell_id"].notna()].rename(columns={"cell_id": "w_cell"}).copy()
    inside["minute_out"] = inside["out"].fillna(1440)
    inside = inside[inside["minute_out"] > inside["minute_in"]]
    inside["dur"] = inside["minute_out"] - inside["minute_in"]
    longest = inside.sort_values("dur", ascending=False).drop_duplicates(subset=keys, keep="first")
    return longest[["agent", "day_idx", "minute_in", "minute_out", "w_cell"]], len(work), len(inside)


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
        cells = [None] * N_DAYS              # cell where the car is parked each day
        for d, m_in, ek, cell in zip(g["day_idx"], g["start_minute"], g["e_daily_kwh"], g["cell_id"]):
            d = int(d)
            if 0 <= d < N_DAYS and arr[d] < 0:
                arr[d], e[d] = min(int(m_in), 1439), 0.0 if pd.isna(ek) else float(ek)
                cells[d] = cell
        w_in, w_out, w_cell = np.full(N_DAYS, -1), np.full(N_DAYS, -1), [None] * N_DAYS
        for d in range(N_DAYS):
            d_arr[d] = dep_l.get((agent, d), -1)
            if (agent, d) in work_l:
                w_in[d], w_out[d], w_cell[d] = work_l[(agent, d)]
        tables.append({
            "agent": agent, "part": str(g.iloc[0]["part"]), "cells": cells,
            "batt": float(g.iloc[0]["batt"]), "soc0": float(g.iloc[0]["soc0"]),
            "arr": arr, "e": e, "dep": d_arr,
            "w_in": w_in, "w_out": w_out, "w_cell": w_cell,
            "has_work": bool((w_in >= 0).any()),
        })
    return tables

# ========================================================
# SIMULATION (MINUTE SCALE)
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
    """Charge at constant power from t_start until e_need is covered or t_limit is reached. Return kWh."""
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
        p[-1] = P_CHARGE_KW * (1.0 - over / E_CHARGE_PER_MIN)   # partial last minute
    acc["fleet"][t_start:t_end] += p
    if is_work:
        acc["work"][t_start:t_end] += p
    if acc["cells"] is not None:
        acc["cells"][cell][t_start:t_end] += p
    return add


def sim_agent(tb, x_bins, acc, cnt):
    """x_bins[b] = fraction of the daily deficit to be charged at work, if possible (0..1),
    for arrivals at work in time bin b. The rest is charged on arrival at home."""
    batt, soc = tb["batt"], tb["soc0"]

    for d in range(N_DAYS):
        if tb["arr"][d] < 0:
            continue
        t_home = d * 1440 + tb["arr"][d]
        if t_home >= HORIZON:
            break

        # Next actual departure (end of the home charging window)
        t_dep, has_next = HORIZON, False
        for d2 in range(d + 1, N_DAYS):
            if tb["dep"][d2] >= 0:
                t_dep, has_next = d2 * 1440 + tb["dep"][d2], True
                break

        e_d = min(tb["e"][d], soc * batt)       # energy actually used today

        # ---- Charging at work (WoS) ----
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

        # ---- Charging at home (Home_in): covers whatever is missing up to SOC_TARGET ----
        need = max(0.0, (SOC_TARGET - soc) * batt)
        add_h = charge(acc, tb["cells"][d], False, t_home, t_dep, need)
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
    """Simulate only the agents who work in the district (the others are constant and cached)."""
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
# METRICS, SWEEP AND OPTIMISATION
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
# FIGURES
# ========================================================

def bin_labels():
    return [f"{MIX_EDGES_H[i]:02d}-{MIX_EDGES_H[i + 1]:02d} h" for i in range(K_BINS)]


def generate_figures(args, districts):
    names = list(districts.keys())
    n = len(names)

    # --- Fig 1: weekly profiles ---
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
    save(fig, args, "home_vs_work_load_profiles")

    # --- Fig 2: sweep of the mix + optimal mix per arrival time ---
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
    save(fig, args, "home_vs_work_tradeoff")

    # --- Fig 3: mean hourly profile (when the load takes place) ---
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
    save(fig, args, "home_vs_work_daily_profile")

# ========================================================
# MAIN EXECUTION
# ========================================================

def study(args, area):
    cars, daily, departures, _, households = electric_cars(args, area)
    work, n_work, n_inside = work_sessions(cars)
    tables = prep_tables(daily, departures, work)
    flex = [t for t in tables if t["has_work"]]
    print(f"\n=== {area}: {len(tables)} electric cars in use, {len(flex)} of them parked at a workplace of the district ===")
    print(f"  Stays at work inside the district: {n_inside} of {n_work}")
    if not flex:
        print("  [WARNING] No electric car works inside the district, so charging at work changes nothing here.")

    zeros = np.zeros(K_BINS)
    fixed = simulate([t for t in tables if not t["has_work"]], zeros, with_cells=True)
    r_home = run_fleet(flex, fixed, zeros, with_cells=True)
    r_work = run_fleet(flex, fixed, np.ones(K_BINS), with_cells=True)
    x_opt, objective = zeros, float(r_home["fleet"][WARMUP_MINUTES:].max())
    if flex:
        result = optimize_mix(flex, fixed, 1.0, max(MAX_UNMET_SHARE, unmet(r_home)))
        x_opt, objective = np.clip(result.x, 0, 1), float(result.fun)
    r_opt = run_fleet(flex, fixed, x_opt, with_cells=True)

    runs = {"home_only": r_home, "work_only": r_work, "optimized": r_opt}
    cases = {name: summarize(r, 1.0, len(tables), households) for name, r in runs.items()}
    columns = ["peak_kw", "peak_hour", "max_cell_peak_kw", "mean_kw", "load_factor_pct", "work_energy_share_pct",
               "unmet_share"]
    table = pd.DataFrame(cases).T[columns].astype(float)
    print(table.round(3).to_string())
    print("  Best share of charging at work, by arrival time: "
          + ", ".join(f"{label}: {100 * x:.0f} %" for label, x in zip(bin_labels(), x_opt)))
    table.round(4).to_csv(args.out / f"home_vs_work_{area.replace(' ', '_')}.csv")
    return {"households": households, "n_ev_effective": len(tables), "n_ev_with_work": len(flex),
            "work_sessions_total": n_work, "work_sessions_in_district": n_inside,
            "optimizer": {"x_bins": x_opt.tolist(), "obj": objective}, "cases": cases,
            "sweep": mix_sweep(flex, fixed, 1.0) if RUN_SWEEP and flex else [],
            "profiles": {f"{name}_kw": r["fleet"].tolist() for name, r in runs.items()}}


def main():
    args = options(__doc__)
    districts = to_python({area: study(args, area) for area in args.area})
    file = args.out / "home_vs_work.json"
    file.write_text(json.dumps(districts, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] {file}")
    generate_figures(args, districts)


if __name__ == "__main__":
    main()
