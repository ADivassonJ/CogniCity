"""Validation of daily travel times (simulation vs OdiN) and population/fleet statistics.

Uses the current layout of the results (the same as no rules charging optimization_v3.py):
    results/<sXX>/<study_case>_schedule_citizen.xlsx
    results/<sXX>/<study_case>_schedule_vehicle.xlsx

Changes with respect to "Validation with seeds.py"
- The sXX folders are NOT scenarios or replications: they are parts of the district population,
  simulated separately to make the computation easier. A district = union of all its parts.
  Agent IDs are prefixed with the part (e.g. 's03_citizen_12') because they are repeated between parts.
- Validation of Kanaleneiland and Oog in Al with the complete population (all the parts).
- The schedules are weekly (column 'day'): travel time is computed per agent-day,
  not per agent.
- Travel time = sum of the gaps between consecutive activities of the same day ("gap").
  A second method (1440 - sum of durations, "legacy") is also computed as a diagnostic:
  in it, a row with an invalid duration counts as 0 and inflates the travel time of
  the agent. If both methods differ a lot, look at those rows.
- Uncertainty of the mean: cluster bootstrap (agents are resampled with all their days),
  because the days of one agent are not independent.
- Exports Excel + LaTeX rows ready for tables 6 and 7 of the paper.
- Block 2: number of citizens, households and vehicles per archetype (per part and district total)
  (for the share of electric vehicles and the population size).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from comun import PARTS, REPO, SIM_RESULTS

# ========================================================
# SETTINGS
# ========================================================
project_root = REPO
results_dir = project_root / "results"
output_dir = results_dir / "validation_outputs"

STUDY_CASES = ["Kanaleneiland", "Oog in Al"]

INCLUDE_ZERO_TRAVEL_DAYS = True   # True: mean per person and day (includes days without trips).
                                  # It must match the OdiN definition used in ODIN_TIME.
N_BOOT = 2000
SEED = 42
QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]
HOME_TODOS = {"Home", "Home_in", "Home_out"}

# OdiN: mean daily travel time (min) and CI95 per archetype (from Validation with seeds.py)
ODIN_TIME = {
    "c_arch_0": (86.12, 82.49, 89.75),
    "c_arch_1": (87.84, 83.42, 92.26),
    "c_arch_2": (61.335, 55.105, 67.565),
    "c_arch_3": (66.54, 60.915, 72.16),
    "c_arch_4": (84.435, 79.29, 89.59),
}
ARCH_ORDER = list(ODIN_TIME)


# ========================================================
# READING
# ========================================================
def schedule_path(part, case, kind):
    return SIM_RESULTS / part / f"{case}_schedule_{kind}.xlsx"


def read_schedule(path, part):
    df = pd.read_excel(path)
    df.columns = [str(c).strip() for c in df.columns]
    for c in ("in", "out"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["archetype"] = df["archetype"].astype(str).str.strip()
    if "day" not in df.columns:
        df["day"] = "single"
    df["day"] = df["day"].astype(str).str.strip()
    df["part"] = part
    df["agent"] = part + "_" + df["agent"].astype(str)
    return df


def read_district(case, kind):
    """Join all the parts of the district. Return (df, parts loaded, missing parts)."""
    dfs, loaded, missing = [], [], []
    for part in PARTS:
        p = schedule_path(part, case, kind)
        if p.exists():
            dfs.append(read_schedule(p, part)); loaded.append(part)
        else:
            missing.append(part)
    if not dfs:
        raise FileNotFoundError(f"There are no {kind} files for {case} in {results_dir}")
    if missing:
        print(f"  [WARNING] {case} ({kind}): parts {missing} are missing; the district will be incomplete")
    return pd.concat(dfs, ignore_index=True), loaded, missing


# ========================================================
# TRAVEL TIME PER AGENT-DAY
# ========================================================
def travel_time_agent_day(df):
    d = df.dropna(subset=["in", "out"]).sort_values(["agent", "day", "in", "out"]).copy()
    keys = ["agent", "day"]

    # "gap" method: gaps between the end of an activity and the start of the next one
    nxt_in = d.groupby(keys)["in"].shift(-1)
    d["gap"] = (nxt_in - d["out"]).clip(lower=0)

    # "legacy" method: 1440 - sum of valid durations
    dur = d["out"] - d["in"]
    d["dur_valid"] = dur.where((dur >= 0) & (dur <= 1440))
    d["n_invalid"] = d["dur_valid"].isna().astype(int)

    g = d.groupby(keys).agg(
        archetype=("archetype", "first"),
        travel_gap=("gap", "sum"),
        dur_sum=("dur_valid", "sum"),
        n_rows=("in", "size"),
        n_invalid=("n_invalid", "sum"),
    ).reset_index()
    g["travel_legacy"] = 1440 - g["dur_sum"]
    g["value"] = g["travel_gap"]
    if not INCLUDE_ZERO_TRAVEL_DAYS:
        g = g[g["value"] > 0]
    return g


# ========================================================
# STATISTICS
# ========================================================
def cluster_bootstrap_mean(agent_ids, values, rng, n_boot=N_BOOT):
    """Mean over agent-days with CI95 and SE by bootstrap, resampling agents."""
    s = pd.DataFrame({"a": agent_ids, "v": values}).groupby("a")["v"].agg(["sum", "count"])
    sums, cnts = s["sum"].to_numpy(), s["count"].to_numpy()
    n = len(sums)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    mu = sums.sum() / cnts.sum()
    return mu, np.quantile(boots, 0.025), np.quantile(boots, 0.975), boots.std(ddof=1), n


def validate_case(case, rng):
    cit, loaded, missing = read_district(case, "citizen")
    print(f"  Parts joined: {loaded}")
    tt = travel_time_agent_day(cit)

    rows_means, rows_dist = [], []
    for arch in ARCH_ORDER:
        sub = tt[tt["archetype"] == arch]
        if sub.empty:
            print(f"  [WARNING] {case}: no agents of {arch}")
            continue
        mu_s, lo_s, hi_s, se_s, n_ag = cluster_bootstrap_mean(sub["agent"], sub["value"], rng)
        mu_o, lo_o, hi_o = ODIN_TIME[arch]
        se_o = (hi_o - lo_o) / (2 * 1.96)
        rows_means.append({
            "archetype": arch, "mu_sim": mu_s, "ci95_sim_low": lo_s, "ci95_sim_high": hi_s, "se_sim": se_s,
            "mu_obs": mu_o, "ci95_obs_low": lo_o, "ci95_obs_high": hi_o, "se_obs": se_o,
            "error_min": mu_s - mu_o, "error_rel_pct": (mu_s - mu_o) / mu_o * 100,
            "mu_sim_in_obs_ci": lo_o <= mu_s <= hi_o,
            "ci_overlap": min(hi_s, hi_o) >= max(lo_s, lo_o),
        })
        x = sub["value"].to_numpy()
        q = np.quantile(x, QUANTILES)
        rows_dist.append({
            "archetype": arch, **{f"Q{int(p*100)}": v for p, v in zip(QUANTILES, q)},
            "SD": x.std(ddof=1), "IQR": q[3] - q[1],
            "N_agents": n_ag, "N_agent_days": len(x),
            "mean_legacy": sub["travel_legacy"].mean(),
            "share_days_with_invalid_rows": (sub["n_invalid"] > 0).mean(),
        })

    means = pd.DataFrame(rows_means).set_index("archetype")
    dist = pd.DataFrame(rows_dist).set_index("archetype")
    summary = {
        "MAE_min": means["error_min"].abs().mean(),
        "MAPE_pct": means["error_rel_pct"].abs().mean(),
        "bias_min": means["error_min"].mean(),
        "coverage_pct": means["mu_sim_in_obs_ci"].mean() * 100,
        "ci_overlap_pct": means["ci_overlap"].mean() * 100,
        "n_agents_total": int(dist["N_agents"].sum()),
        "n_agent_days_total": int(dist["N_agent_days"].sum()),
    }
    return means, dist, summary, tt


def latex_rows(case, means, dist):
    f = lambda v, nd=1: f"{v:.{nd}f}"
    lines = [f"% ---- {case}: table of means ----"]
    for a, r in means.iterrows():
        lines.append(
            f"\\texttt{{{a.replace('_', chr(92) + '_')}}} & {f(r.mu_sim)} & [{f(r.ci95_sim_low)}, {f(r.ci95_sim_high)}] & {f(r.se_sim, 2)} & "
            f"{f(r.mu_obs)} & [{f(r.ci95_obs_low)}, {f(r.ci95_obs_high)}] & {f(r.se_obs, 2)} & {f(r.error_rel_pct)}\\,\\% \\\\")
    lines.append(f"% ---- {case}: table of quantiles ----")
    for a, r in dist.iterrows():
        lines.append(
            f"\\texttt{{{a.replace('_', chr(92) + '_')}}} & {f(r.Q10, 0)} & {f(r.Q50, 0)} & {f(r.Q90, 0)} & "
            f"{f(r.SD)} & {f(r.IQR)} & {int(r.N_agents)} & {int(r.N_agent_days)} \\\\")
    return "\n".join(lines)


# ========================================================
# POPULATION AND FLEET (for the paper)
# ========================================================
def fleet_stats(case):
    """Count per part and district total (sum of parts: each person/vehicle is in only one part)."""
    rows = []
    for part in PARTS:
        pc, pv = schedule_path(part, case, "citizen"), schedule_path(part, case, "vehicle")
        if not (pc.exists() and pv.exists()):
            continue
        cit, veh = read_schedule(pc, part), read_schedule(pv, part)
        row = {"part": part, "n_citizens": cit["agent"].nunique()}
        for a, n in cit.groupby("archetype")["agent"].nunique().items():
            row[f"cit_{a}"] = n
        for hh_col in ("family", "household", "household_id", "Home"):
            if hh_col in cit.columns:
                row[f"n_households[{hh_col}]"] = cit[hh_col].nunique()
                break
        for a, n in veh.groupby("archetype")["agent"].nunique().items():
            row[f"veh_{a}"] = n
        row["n_private_cars"] = sum(v for k, v in row.items() if k.startswith("veh_PC_"))
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).set_index("part").fillna(0)
    df.loc["TOTAL_district"] = df.sum(numeric_only=True)
    df["share_electric_pct"] = df.get("veh_PC_electric", 0) / df["n_private_cars"].replace(0, np.nan) * 100
    return df


# ========================================================
# EXECUTION
# ========================================================
def main():
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    tex = []
    out_xlsx = output_dir / "validation_both_districts_all_parts.xlsx"

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as xw:
        for case in STUDY_CASES:
            print(f"\n=== {case} (all parts) ===")
            means, dist, summary, tt = validate_case(case, rng)
            pd.options.display.float_format = "{:.2f}".format
            print(means[["mu_sim", "ci95_sim_low", "ci95_sim_high", "se_sim", "mu_obs", "error_rel_pct"]])
            print(dist)
            print({k: round(v, 2) for k, v in summary.items()})
            gap_vs_legacy = (tt["travel_legacy"] - tt["travel_gap"]).abs().mean()
            print(f"  Mean difference |legacy - gap| per agent-day: {gap_vs_legacy:.1f} min")

            tag = case.replace(" ", "")[:12]
            means.to_excel(xw, sheet_name=f"{tag}_means")
            dist.to_excel(xw, sheet_name=f"{tag}_dist")
            pd.Series(summary).to_excel(xw, sheet_name=f"{tag}_summary")
            tex.append(latex_rows(case, means, dist))

            fs = fleet_stats(case)
            if not fs.empty:
                print("\n  Population and fleet per part and district total:")
                print(fs.round(1).T)
                fs.to_excel(xw, sheet_name=f"{tag}_fleet")

    (output_dir / "validation_latex_rows.tex").write_text("\n\n".join(tex), encoding="utf-8")
    print(f"\n[OK] Saved to {output_dir}")


if __name__ == "__main__":
    main()