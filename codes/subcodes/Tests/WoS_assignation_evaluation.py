import pandas as pd
import numpy as np
from pathlib import Path
from comun import PARTS, population_dir

# --- PATHS ---
path_citizens = population_dir("Kanaleneiland", PARTS[0]) / "pop_citizen.parquet"

# --- OUTPUTS ---
out_perpoint_csv = Path("dist_wos_real_por_citizen.csv")
out_summary_csv  = Path("resumen_dist_wos_real_lognormal.csv")

# =========================
#   READING AND FILTERING
# =========================
citizens = pd.read_parquet(path_citizens)

mask_ind  = citizens["archetype"].isin(["c_arch_2"])
mask_home = citizens["WoS_subgroup"].astype(str).str.strip() != "Home"

before = len(citizens)
citizens_f = citizens.loc[mask_ind & mask_home].copy()
after = len(citizens_f)

if citizens_f.empty:
    raise ValueError("No citizens left after filtering (independent_type==1 and excluding Home).")

# =========================
#   CLEANING AND LOGARITHMS
# =========================
pts = citizens_f.dropna(subset=["dist_wos_real"]).copy()
pts = pts[pts["dist_wos_real"] > 0]  # positive distances only
if pts.empty:
    raise ValueError("There are no citizens with a valid, positive 'dist_wos_real'.")

# =========================
#   NORMAL PARAMETERS (MU AND SIGMA ON THE ORIGINAL SCALE)
# =========================
mu_norm = float(np.mean(pts["dist_wos_real"]))
sigma_norm = float(np.std(pts["dist_wos_real"], ddof=1))

# Descriptive statistics
min_m  = float(np.min(pts["dist_wos_real"]))
max_m  = float(np.max(pts["dist_wos_real"]))
p25, p50, p75 = np.percentile(pts["dist_wos_real"], [25, 50, 75])

# =========================
#   CONSOLE
# =========================
print(f"Original N of citizens: {before}  -> after filtering: {after}")
print(f"N with a valid dist_wos_real: {len(pts)}")
print("—— Normal (no log) parameters ——")
print(f"μ_norm = {mu_norm:.1f} m")
print(f"σ_norm = {sigma_norm:.1f} m")

# =========================
#   EXPORT
# =========================
cols_out = ["name", "archetype", "WoS_subgroup", "dist_wos_real"]
if not all(col in pts.columns for col in cols_out):
    cols_out = [c for c in cols_out if c in pts.columns]
pts[cols_out].to_csv(out_perpoint_csv, index=False, encoding="utf-8")

summary_df = pd.DataFrame([{
    "n_total": before,
    "n_filtrados": after,
    "n_validos": len(pts),
    "mu_norm": mu_norm,
    "sigma_norm": sigma_norm,
    "min_m": min_m,
    "p25_m": p25,
    "p50_median_m": p50,
    "p75_m": p75,
    "max_m": max_m
}])
summary_df.to_csv(out_summary_csv, index=False, encoding="utf-8")

print(f"Saved: {out_perpoint_csv.resolve()}")
print(f"Saved: {out_summary_csv.resolve()}")
