import glob
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib.pyplot as plt
from comun import RESULTS

# ============================================================
# VALIDATION (OdiN: mean + CI95) vs SIMULATION (archived)
# - Means per archetype with comparable uncertainty
# - Errors: MAE, MAPE/MARE, Bias
# - Coverage: % of archetypes whose mu_sim is inside the observed CI95
# - Overlap of intervals: CI_sim ∩ CI_obs
# - Approximate z-score and p-value, with SE_obs inferred from the observed CI95
# - (Descriptive) Quantiles/SD/IQR of the simulation ONLY (not compared)
#
# CURRENT LAYOUT:
# - Reads archived replications from: results/replicates/<study_area>/iter_*/micro/<study_area>_schedule_citizen.xlsx
# ============================================================







# -----------------------------
# SETTINGS
# -----------------------------
STUDY_AREA = "Kanaleneiland"

RESULTS_DIR = RESULTS
REPLICATES_ROOT = RESULTS_DIR / "replicates" / STUDY_AREA

# Pattern of the Excel files archived per iteration
SIM_REPLICATE_GLOB = str(REPLICATES_ROOT / "iter_*" / "micro" / f"{STUDY_AREA}_schedule_citizen.xlsx")
SIM_REPLICATE_GLOB_VEH = str(REPLICATES_ROOT / "iter_*" / "micro" / f"{STUDY_AREA}_schedule_vehicle.xlsx")

SEED = 42
R_SIM_BOOT = 50            # bootstrap over agents when there are fewer than 2 replications
ALPHA = 0.05               # 95% CI
QUANTILES = [0.10, 0.50, 0.90]

rng = np.random.default_rng(SEED)

# -----------------------------
# OdiN: ONLY (value, lower95, upper95)
# -----------------------------
ODIN_CI_TABLE = {
    "c_arch_0": {
        "amount":   {"mu": 2.79,   "low": 2.69,   "high": 2.88},
        "distance": {"mu": 48.86,  "low": 46.10,  "high": 51.63},
        "time":     {"mu": 86.12,  "low": 82.49,  "high": 89.75},
    },
    "c_arch_1": {
        "amount":   {"mu": 3.26,   "low": 3.12,   "high": 3.39},
        "distance": {"mu": 43.11,  "low": 39.92,  "high": 46.29},
        "time":     {"mu": 87.84,  "low": 83.42,  "high": 92.26},
    },
    "c_arch_2": {
        "amount":   {"mu": 2.82,   "low": 2.635,  "high": 3.00},
        "distance": {"mu": 18.805, "low": 15.505, "high": 22.11},
        "time":     {"mu": 61.335, "low": 55.105, "high": 67.565},
    },
    "c_arch_3": {
        "amount":   {"mu": 2.35,   "low": 2.205,  "high": 2.505},
        "distance": {"mu": 26.19,  "low": 22.645, "high": 29.74},
        "time":     {"mu": 66.54,  "low": 60.915, "high": 72.16},
    },
    "c_arch_4": {
        "amount":   {"mu": 2.69,   "low": 2.56,   "high": 2.815},
        "distance": {"mu": 40.78,  "low": 37.215, "high": 44.345},
        "time":     {"mu": 84.435, "low": 79.29,  "high": 89.59},
    },
}

ARCH_ORDER = list(ODIN_CI_TABLE.keys())

# ------------------------------------------------------------
# Select the variable to validate
# ------------------------------------------------------------
TARGET = "time"


# ------------------------------------------------------------
# Compute the TARGET from the activity Excel file
# ------------------------------------------------------------
def compute_target_per_agent(df_activities: pd.DataFrame, target: str) -> pd.DataFrame:
    """
    Take the activity df (one row per activity) and return a df per agent with:
      agent, archetype, value
    """
    for c in ["in", "out"]:
        if c in df_activities.columns:
            df_activities[c] = pd.to_numeric(df_activities[c], errors="coerce")

    if "in" in df_activities.columns and "out" in df_activities.columns:
        df_activities["spended"] = df_activities["out"] - df_activities["in"]
        df_activities.loc[(df_activities["spended"] < 0) | (df_activities["spended"] > 1440), "spended"] = np.nan
    else:
        raise ValueError("Columns 'in' and 'out' are needed to compute spended.")

    # One row per person and DAY. The schedules are weekly, so each day has to be
    # subtracted from 1440 separately.
    keys = ["agent", "day"] if "day" in df_activities.columns else ["agent"]
    df_agent = (
        df_activities.groupby(keys, observed=True)
        .agg(
            archetype=("archetype", "first"),
            suma_spended=("spended", "sum")
        )
        .reset_index()
    )

    if target == "time":
        df_agent["value"] = 1440 - df_agent["suma_spended"]
    else:
        raise ValueError(
            f"TARGET='{target}' is not implemented for this Excel file. "
            "Input columns for distance/amount are needed, or the computation has to be defined."
        )

    df_agent["archetype"] = df_agent["archetype"].astype(str).str.strip()
    df_agent.loc[(df_agent["value"] < 0) | (df_agent["value"] > 1440), "value"] = np.nan

    return df_agent[["agent", "archetype", "value"]].dropna()

def load_sim_from_excel(path: str, target: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    if "archetype" not in df.columns or "agent" not in df.columns:
        raise ValueError(f"The Excel file {path} must have the columns 'agent' and 'archetype'.")
    return compute_target_per_agent(df, target=target)


def get_sim_replicates_from_archives(glob_pattern: str):
    paths = sorted(glob.glob(glob_pattern))
    if not paths:
        raise FileNotFoundError(
            "No archived replications were found.\n"
            f"Pattern searched:\n  {glob_pattern}\n"
            "Run reiterated_WoS_assignation_v2.py first to create them."
        )
    reps = [load_sim_from_excel(p, target=TARGET) for p in paths]
    return reps, paths


# -----------------------------
# Auxiliary statistics
# -----------------------------
def iqr(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan
    return float(np.quantile(x, 0.75) - np.quantile(x, 0.25))


def infer_se_from_ci95(low, high):
    # SE ≈ (high - low) / (2*1.96)
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return np.nan
    return float((high - low) / (2.0 * 1.96))


def mu_ci_from_replicates(sim_reps):
    """
    Between replications: compute mu_archetype for each one (mean over agents)
    and then the empirical CI95 of those means.
    """
    out = {}
    for arch in ARCH_ORDER:
        mus = []
        for rep in sim_reps:
            x = rep.loc[rep["archetype"] == arch, "value"].to_numpy()
            x = x[np.isfinite(x)]
            mus.append(float(np.mean(x)) if len(x) else np.nan)

        mus = np.asarray(mus, dtype=float)
        mus = mus[np.isfinite(mus)]
        if len(mus) < 2:
            out[arch] = (np.nan, np.nan, np.nan, np.nan)
        else:
            mu = float(np.mean(mus))
            lo = float(np.quantile(mus, 0.025))
            hi = float(np.quantile(mus, 0.975))
            se = float(np.std(mus, ddof=1))
            out[arch] = (mu, lo, hi, se)
    return out


def mu_ci_from_bootstrap_agents(sim_df, R=50):
    """
    Fallback: bootstrap over the agents of a single replication.
    """
    out = {}
    for arch in ARCH_ORDER:
        x = sim_df.loc[sim_df["archetype"] == arch, "value"].to_numpy()
        x = x[np.isfinite(x)]
        if len(x) < 2:
            out[arch] = (np.nan, np.nan, np.nan, np.nan)
            continue
        n = len(x)
        boots = np.empty(R, dtype=float)
        for r in range(R):
            idx = rng.choice(n, size=n, replace=True)
            boots[r] = float(np.mean(x[idx]))
        mu = float(np.mean(x))
        lo = float(np.quantile(boots, 0.025))
        hi = float(np.quantile(boots, 0.975))
        se = float(np.std(boots, ddof=1))
        out[arch] = (mu, lo, hi, se)
    return out


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return ""
    return f"{x:.{nd}f}".replace(".", ",")


def fmt_pct(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return ""
    return f"{x:.{nd}f}%".replace(".", ",")


def fmt_bool(x):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return ""
    return "yes" if bool(x) else "no"


# ============================================================
# EXECUTION
# ============================================================

sim_reps, sim_paths = get_sim_replicates_from_archives(SIM_REPLICATE_GLOB)
print(f"\nFound {len(sim_paths)} archived replications.")
print("Examples:")
for p in sim_paths[:5]:
    print(" -", p)
if len(sim_paths) > 5:
    print(" - ...")

if len(sim_reps) >= 2:
    sim_mu_ci = mu_ci_from_replicates(sim_reps)
    sim_unc_method = "between-replicates"
else:
    sim_mu_ci = mu_ci_from_bootstrap_agents(sim_reps[0], R=R_SIM_BOOT)
    sim_unc_method = "bootstrap-agents (fallback)"

# -----------------------------
# TABLE 1: Means + CI + errors + coverage/overlap + approximate z-test
# -----------------------------
rows = []
for arch in ARCH_ORDER:
    mu_sim, lo_sim, hi_sim, se_sim = sim_mu_ci.get(arch, (np.nan, np.nan, np.nan, np.nan))

    mu_obs = ODIN_CI_TABLE[arch][TARGET]["mu"]
    lo_obs = ODIN_CI_TABLE[arch][TARGET]["low"]
    hi_obs = ODIN_CI_TABLE[arch][TARGET]["high"]

    se_obs = infer_se_from_ci95(lo_obs, hi_obs)

    err_min = mu_sim - mu_obs
    err_rel = (err_min / mu_obs * 100.0) if np.isfinite(mu_obs) and mu_obs != 0 else np.nan

    in_obs_ci = (mu_sim >= lo_obs) and (mu_sim <= hi_obs) if all(np.isfinite([mu_sim, lo_obs, hi_obs])) else np.nan

    overlap = (min(hi_sim, hi_obs) - max(lo_sim, lo_obs)) if all(np.isfinite([lo_sim, hi_sim, lo_obs, hi_obs])) else np.nan
    overlap_yes = (overlap >= 0) if np.isfinite(overlap) else np.nan

    z = (mu_sim - mu_obs) / se_obs if np.isfinite(se_obs) and se_obs > 0 else np.nan
    p2 = 2 * (1 - norm.cdf(abs(z))) if np.isfinite(z) else np.nan

    rows.append({
        "Archetype": arch,
        "mu_sim": mu_sim, "ci95_sim_low": lo_sim, "ci95_sim_high": hi_sim, "se_sim": se_sim,
        "mu_obs": mu_obs, "ci95_obs_low": lo_obs, "ci95_obs_high": hi_obs, "se_obs": se_obs,
        "error_min": err_min, "error_rel_%": err_rel,
        "in_obs_ci95": in_obs_ci,
        "ci_overlap": overlap, "ci_overlap_yes": overlap_yes,
        "z_using_se_obs": z, "p_2sided_using_se_obs": p2
    })

df_means = pd.DataFrame(rows).set_index("Archetype")

MAE = float(np.nanmean(np.abs(df_means["error_min"])))
MAPE = float(np.nanmean(np.abs(df_means["error_rel_%"])))
BIAS = float(np.nanmean(df_means["error_min"]))
COVERAGE = float(np.nanmean(df_means["in_obs_ci95"]))
OVERLAP_RATE = float(np.nanmean(df_means["ci_overlap_yes"]))

df_means_fmt = df_means.copy()
for c in ["mu_sim","ci95_sim_low","ci95_sim_high","se_sim","mu_obs","ci95_obs_low","ci95_obs_high","se_obs",
          "error_min","ci_overlap","z_using_se_obs","p_2sided_using_se_obs"]:
    df_means_fmt[c] = df_means_fmt[c].map(lambda v: fmt(v, 3))
df_means_fmt["error_rel_%"] = df_means_fmt["error_rel_%"].map(lambda v: fmt_pct(v, 2))
df_means_fmt["in_obs_ci95"] = df_means_fmt["in_obs_ci95"].map(fmt_bool)
df_means_fmt["ci_overlap_yes"] = df_means_fmt["ci_overlap_yes"].map(fmt_bool)

print("\n====================")
print(f"TABLE 1: Means + CI (TARGET='{TARGET}')")
print("====================")
print(df_means_fmt)

print("\nGlobal summary (means)")
print("Simulation uncertainty method:", sim_unc_method)
print("MAE (min):", fmt(MAE, 3))
print("MAPE/MARE (abs, %):", fmt_pct(MAPE, 2))
print("Bias (min):", fmt(BIAS, 3))
print("Coverage (mu_sim in IC95 obs):", fmt_pct(COVERAGE * 100, 1))
print("IC overlap rate (IC_sim overlaps IC_obs):", fmt_pct(OVERLAP_RATE * 100, 1))

# -----------------------------
# TABLE 2: Distribution, SIMULATION ONLY
# -----------------------------
concat = pd.concat(sim_reps, ignore_index=True)

rows = []
for arch in ARCH_ORDER:
    x = concat.loc[concat["archetype"] == arch, "value"].dropna().to_numpy()
    x = x[np.isfinite(x)]

    qsim = {q: float(np.quantile(x, q)) if len(x) else np.nan for q in QUANTILES}
    rows.append({
        "Archetype": arch,
        "Q10_sim": qsim[0.10],
        "Q50_sim": qsim[0.50],
        "Q90_sim": qsim[0.90],
        "SD_sim": float(np.std(x, ddof=1)) if len(x) > 1 else np.nan,
        "IQR_sim": iqr(x),
        "N_sim": int(len(x)),
    })

df_sim_dist = pd.DataFrame(rows).set_index("Archetype")

df_sim_dist_fmt = df_sim_dist.copy()
for c in ["Q10_sim","Q50_sim","Q90_sim","SD_sim","IQR_sim"]:
    df_sim_dist_fmt[c] = df_sim_dist_fmt[c].map(lambda v: fmt(v, 3))
df_sim_dist_fmt["N_sim"] = df_sim_dist_fmt["N_sim"].astype(int)

print("\n====================")
print("TABLE 2: Distribution (simulation only): quantiles and dispersion")
print("====================")
print(df_sim_dist_fmt)

# -----------------------------
# EXPORT (inside results/)
# -----------------------------
out_dir = RESULTS_DIR / "validation_outputs"
out_dir.mkdir(parents=True, exist_ok=True)

out_xlsx = out_dir / f"validation_{STUDY_AREA}_{TARGET}_odin_ci_only.xlsx"

with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
    df_means.to_excel(writer, sheet_name="means_ci_errors")
    df_sim_dist.to_excel(writer, sheet_name="sim_quantiles_disp")

print("\nGuardado:", out_xlsx.resolve())

# Daily totals per person

def compute_extra_metrics_per_agent(df_activities: pd.DataFrame) -> pd.DataFrame:
    """
    Daily total cost, emissions and mjkm of each person. In schedule_citizen each
    row is ONE trip, so the trips have to be added up.
    """
    metrics = ["cost", "emissions", "mjkm"]
    for c in metrics:
        df_activities[c] = pd.to_numeric(df_activities[c], errors="coerce")

    keys = ["agent", "day"] if "day" in df_activities.columns else ["agent"]
    df_agent_extra = df_activities.groupby(keys, as_index=False).agg(
        archetype=("archetype", "first"), **{c: (c, "sum") for c in metrics})
    df_agent_extra["archetype"] = df_agent_extra["archetype"].astype(str).str.strip()
    return df_agent_extra.dropna(subset=["agent", "archetype"])

def load_sim_all_data(path: str, target: str):
    df = pd.read_excel(path)
    # Data for tables 1 and 2
    df_target = compute_target_per_agent(df, target=target)
    # Data for table 3
    df_extra = compute_extra_metrics_per_agent(df)
    return df_target, df_extra

# Load the replications
def get_sim_replicates_extended(glob_pattern: str):
    paths = sorted(glob.glob(glob_pattern))
    if not paths:
        raise FileNotFoundError(f"No replications found in {glob_pattern}")
    
    reps_target = []
    reps_extra = []
    for p in paths:
        t, e = load_sim_all_data(p, target=TARGET)
        reps_target.append(t)
        reps_extra.append(e)
    return reps_target, reps_extra, paths

# ------------------------------------------------------------
# EXECUTION
# ------------------------------------------------------------
sim_reps, sim_reps_extra, sim_paths = get_sim_replicates_extended(SIM_REPLICATE_GLOB)

# sim_mu_ci is computed as for tables 1 and 2

# -----------------------------
# TABLE 3: SE of Cost, Emissions, MJKM
# -----------------------------
extra_metrics = ["cost", "emissions", "mjkm"]
rows_extra = []

for arch in ARCH_ORDER:
    arch_results = {"Archetype": arch}
    
    for metric in extra_metrics:
        values_per_rep = []
        for rep in sim_reps_extra:
            # Mean of the metric for this archetype in this replication
            m_val = rep.loc[rep["archetype"] == arch, metric].mean()
            values_per_rep.append(m_val)
        
        values_per_rep = np.array(values_per_rep, dtype=float)
        values_per_rep = values_per_rep[np.isfinite(values_per_rep)]
        
        if len(values_per_rep) >= 2:
            # SE = standard deviation of the replication means
            se_val = np.std(values_per_rep, ddof=1)
            mean_val = np.mean(values_per_rep)
        elif len(sim_reps_extra) == 1:
            # Bootstrap fallback when there is only 1 replication
            x_raw = sim_reps_extra[0].loc[sim_reps_extra[0]["archetype"] == arch, metric].dropna().values
            if len(x_raw) > 2:
                boots = [np.mean(rng.choice(x_raw, size=len(x_raw), replace=True)) for _ in range(R_SIM_BOOT)]
                se_val = np.std(boots, ddof=1)
                mean_val = np.mean(x_raw)
            else:
                se_val, mean_val = np.nan, np.nan
        else:
            se_val, mean_val = np.nan, np.nan
            
        arch_results[f"{metric}_mean"] = mean_val
        arch_results[f"{metric}_SE"] = se_val
        
    rows_extra.append(arch_results)

def get_vehicle_replicates(vehicle_glob, citizen_glob):

    veh_paths = sorted(glob.glob(vehicle_glob))
    cit_paths = sorted(glob.glob(citizen_glob))

    reps = []

    for v, c in zip(veh_paths, cit_paths):

        df = load_vehicle_rep(v, c)
        reps.append(df)

    return reps

df_extra_se = pd.DataFrame(rows_extra).set_index("Archetype")

# Format for printing
df_extra_fmt = df_extra_se.copy()
for c in df_extra_fmt.columns:
    df_extra_fmt[c] = df_extra_fmt[c].map(lambda v: fmt(v, 4))

print("\n====================")
print("TABLE 3: SE and means (Cost, Emissions, MJKM) - totals per person and day")
print("====================")
print(df_extra_fmt)

# -----------------------------
# EXPORT
# -----------------------------
out_dir = RESULTS_DIR / "validation_outputs"
out_dir.mkdir(parents=True, exist_ok=True)
out_xlsx = out_dir / f"validation_{STUDY_AREA}_{TARGET}_with_extra_metrics.xlsx"

with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
    df_means.to_excel(writer, sheet_name="means_ci_errors")
    df_sim_dist.to_excel(writer, sheet_name="sim_quantiles_disp")
    df_extra_se.to_excel(writer, sheet_name="extra_metrics_SE")

print("\nGuardado:", out_xlsx.resolve())

# -----------------------------
# HISTOGRAMS: distribution of simulated values per archetype
# -----------------------------
hist_dir = out_dir / "histograms"
hist_dir.mkdir(parents=True, exist_ok=True)

print("\nCreating the histograms per archetype...")

for arch in ARCH_ORDER:

    x = concat.loc[concat["archetype"] == arch, "value"].dropna().to_numpy()
    x = x[np.isfinite(x)]

    if len(x) == 0:
        continue

    plt.figure(figsize=(6,4))
    plt.hist(x, bins=30)
    
    plt.title(f"{arch} - Simulated distribution ({TARGET})")
    plt.xlabel("Value")
    plt.ylabel("Frequency")

    # Vertical line at the simulated mean
    mu_sim = np.mean(x)
    plt.axvline(mu_sim, linestyle="--", linewidth=2, label="Simulated mean")

    # Vertical line at the observed mean
    mu_obs = ODIN_CI_TABLE[arch][TARGET]["mu"]
    plt.axvline(mu_obs, linestyle=":", linewidth=2, label="Media OdIN")

    plt.legend()

    out_path = hist_dir / f"hist_{arch}_{TARGET}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(" - Saved:", out_path)

#---------------------------------------------------------

def compute_vehicle_time_per_user(df_vehicle: pd.DataFrame):

    # make sure they are numeric
    for c in ["in", "out"]:
        df_vehicle[c] = pd.to_numeric(df_vehicle[c], errors="coerce")

    # compute the time per segment
    df_vehicle["spended"] = df_vehicle["out"] - df_vehicle["in"]

    df_vehicle.loc[
        (df_vehicle["spended"] < 0) | (df_vehicle["spended"] > 1440),
        "spended"
    ] = np.nan

    # add up per user and mobility archetype
    df_user = (
        df_vehicle.groupby([k for k in ("user", "day", "archetype") if k in df_vehicle], observed=True)
        .agg(
            suma_spended=("spended", "sum")
        )
        .reset_index()
    )

    # same computation as for citizens
    df_user["value"] = 1440 - df_user["suma_spended"]

    df_user["archetype"] = df_user["archetype"].astype(str).str.strip()

    df_user.loc[
        (df_user["value"] < 0) | (df_user["value"] > 1440),
        "value"
    ] = np.nan

    return df_user[["user", "archetype", "value"]].dropna()

def load_vehicle_rep(vehicle_path: str, citizen_path: str):

    df_vehicle = pd.read_excel(vehicle_path)
    df_citizen = pd.read_excel(citizen_path)

    # compute the time per user
    df_vehicle_user = compute_vehicle_time_per_user(df_vehicle)

    # table citizen -> archetype
    citizen_arch = (
        df_citizen[["agent", "archetype"]]
        .drop_duplicates()
        .rename(columns={
            "agent": "user",
            "archetype": "citizen_archetype"
        })
    )

    # merge
    df_vehicle_user = df_vehicle_user.merge(
        citizen_arch,
        on="user",
        how="left"
    )

    df_vehicle_user["citizen_archetype"] = (
        df_vehicle_user["citizen_archetype"]
        .astype(str)
        .str.strip()
    )

    return df_vehicle_user

vehicle_reps = get_vehicle_replicates(
    SIM_REPLICATE_GLOB_VEH,
    SIM_REPLICATE_GLOB
)

vehicle_concat = pd.concat(vehicle_reps, ignore_index=True)

import matplotlib.pyplot as plt

MOBILITY_ARCHETYPES = [
    "UB_diesel",
    "PC_petrol",
    "PC_electric",
    "walk"
]

vehicle_hist_dir = out_dir / "vehicle_histograms"
vehicle_hist_dir.mkdir(parents=True, exist_ok=True)

for arch in ARCH_ORDER:

    plt.figure(figsize=(7,5))

    df_arch = vehicle_concat[
        vehicle_concat["citizen_archetype"] == arch
    ]

    for mob in MOBILITY_ARCHETYPES:

        x = df_arch[
            df_arch["archetype"] == mob
        ]["value"].dropna().to_numpy()

        x = x[np.isfinite(x)]

        if len(x) == 0:
            continue

        plt.hist(
            x,
            bins=30,
            alpha=0.5,
            label=mob
        )

    plt.title(f"{arch} - Daily time per mobility mode")
    plt.xlabel("Total daily commuting time (min)")
    plt.ylabel("Frequency")

    plt.legend()

    out_path = vehicle_hist_dir / f"vehicle_hist_time_{arch}.png"

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()



