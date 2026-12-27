"""Restricted validation, cycling scenarios and charging-access scenarios.

Works on the schedules already stored in results/<results>; the simulation is not repeated.
  1) Table 4 with adult men/women restricted to those working more than 30 h/week.
  2) Cycling: electric-car days are converted into cycling days with a probability that
     depends on the mean trip distance of the day (the variable used by the mode choice).
  3) Charging access: vehicles without home charging, and chargers shared within a 100 m cell.
Usage: python sensitivity_cycling_access.py [--root REPO] [--out FOLDER] [--results paper_v3] [--charging JSON]
"""
import argparse, heapq, json, math
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(Path(__file__).resolve().parents[3]))
ap.add_argument("--out", default=None)
ap.add_argument("--results", default="paper_v3_survey")
ap.add_argument("--charging", default="results/paper_v3_outputs/grid_results_summary_min.json",
                help="output of the charging optimisation, relative to the repository")
A = ap.parse_args()
ROOT = Path(A.root); OUT = Path(A.out) if A.out else ROOT / "results" / "sensitivity_cycling_access"
OUT.mkdir(parents=True, exist_ok=True)
PARTS = [f"s0{i}" for i in range(1, 11)]
CASES = ["Kanaleneiland", "Oog in Al"]
ACTIVE = ["Home_out", "WoS", "Dutties", "Home_in", "Home"]
P_KW, TARGET, PRIORITY = 3.7, 0.8, 0.5
H, WARM = 7 * 1440, 2880
N_DRAWS = 20

# ---- charging script of the paper: same loaders, battery draws and arrival tables ----
src = (ROOT / "codes/subcodes/Tests/no rules charging optimization_v3.py").read_text(encoding="utf-8")
import sys; sys.path.insert(0, str(ROOT / "codes/subcodes/Tests"))
src = src.split("# GENERACIÓN DE FIGURAS")[0].replace("output_dir.mkdir(parents=True, exist_ok=True)", "")
v3 = {}; exec(compile(src, "charging_v3", "exec"), v3); v3["project_root"] = ROOT


def census_grid(_tif, b):
    """100 m cells aligned with the EPSG:3035 census grid (the .tif is not in the repository)."""
    B = gpd.GeoSeries([b], crs=4326).to_crs(3035).iloc[0]; x0, y0, x1, y1 = B.bounds
    c = [box(x, y, x + 100, y + 100) for x in range(int(x0 // 100) * 100, int(x1) + 100, 100)
         for y in range(int(y0 // 100) * 100, int(y1) + 100, 100)]
    c = [q for q in c if q.intersects(B)]
    return gpd.GeoDataFrame({"cell_id": [f"c{i}" for i in range(len(c))]}, geometry=c, crs=3035), "EPSG:3035"


def read(case, kind):
    r = []
    for p in PARTS:
        d = pd.read_excel(ROOT / f"results/{A.results}/{p}/{case}_schedule_{kind}.xlsx"); d["scenario"] = p
        r.append(d)
    return pd.concat(r, ignore_index=True)


VEH = {}
def ev_schedules(case):
    d = VEH[case]; d = d[(d.archetype == "PC_electric") & d.todo.isin(ACTIVE)].reset_index(drop=True)
    return d, sorted(d.scenario.unique()), 0
v3["extract_tif_grid_cells"] = census_grid; v3["read_schedules"] = ev_schedules


# ---- charging model with a limited number of chargers per cell (first come, first served) ----
def simulate(tables, mu, sg, seed, per_charger=None, hold=False):
    """per_charger=None: one charger per vehicle. hold=True: the charger is occupied until departure.
    Each session takes place in the cell where the vehicle parks that day."""
    rng = np.random.default_rng(seed); load = np.zeros(H + 1); n = skip = dep = below = 0
    free = None
    if per_charger is not None:
        users = {}
        for i, t in enumerate(tables):
            for c in {c for c in t["cells"] if c}: users.setdefault(c, set()).add(i)
        free = {c: [0] * math.ceil(len(u) / per_charger) for c, u in users.items()}
    q = []; soc = [t["soc0"] for t in tables]

    def request(i, d0):
        nonlocal n, dep, below
        t = tables[i]
        for d in range(d0, 7):
            if t["arr"][d] < 0: continue
            soc[i] = max(soc[i] - t["e"][d] / t["batt"], 0.0)
            nx = next((x for x in range(d + 1, 7) if t["dep"][x] >= 0), None)
            td = H if nx is None else nx * 1440 + t["dep"][nx]
            if soc[i] >= TARGET:
                dep += nx is not None; continue
            n += 1; ta = d * 1440 + t["arr"][d]
            delay = 0 if (soc[i] < PRIORITY or (mu == 0 and sg == 0)) else int(max(0, rng.normal(mu, sg)))
            heapq.heappush(q, (ta + delay, i, d, td, nx is not None)); return

    for i in range(len(tables)): request(i, 0)
    while q:
        t0, i, d, td, nxt = heapq.heappop(q); need = (TARGET - soc[i]) * tables[i]["batt"]
        f = None if free is None else free[tables[i]["cells"][d]]
        s = t0 if f is None else max(t0, f[0])
        if s >= td: skip += 1
        else:
            e = min(s + math.ceil(need / (P_KW / 60)), td)
            load[s:e] += P_KW
            over = (e - s) * P_KW / 60 - need          # last minute only partly used
            if over > 0: load[e - 1] -= over * 60
            soc[i] = min(soc[i] + min(need, (e - s) * P_KW / 60) / tables[i]["batt"], TARGET)
            if f is not None: heapq.heapreplace(f, td if hold else e)
        if nxt: dep += 1; below += soc[i] < TARGET - 1e-6
        request(i, d + 1)
    w = load[WARM:H]
    return w.max(), 100 * skip / max(n, 1), 100 * below / max(dep, 1), w.sum() / 60


def evaluate(fleets, par, **kw):
    """fleets: list of fleets (one per random assignment); 20 delay draws in total at least."""
    k = max(1, N_DRAWS // len(fleets)); u, red, sk, bl, pk, en, sku = [], [], [], [], [], [], []
    for f, tb in enumerate(fleets):
        P0, s0, _, E0 = simulate(tb, 0, 0, 0, **kw); u.append(P0); en.append(E0); sku.append(s0)
        r = [simulate(tb, *par, 1000 + 100 * f + j, **kw) for j in range(k)]
        pk.append(np.mean([x[0] for x in r])); red.append(100 * (1 - pk[-1] / P0))
        sk.append(np.mean([x[1] for x in r])); bl.append(np.mean([x[2] for x in r]))
    return dict(n_ev=np.mean([len(t) for t in fleets]), peak=np.mean(u), energy=np.mean(en), skipped_unc=np.mean(sku),
                peak_delay=np.mean(pk), red=np.mean(red), red_sd=np.std(red), skipped=np.mean(sk), below80=np.mean(bl))


out = {}
# ================= 1. validation =================
ODIN = {"c_arch_0": (86.12, 82.49, 89.75), "c_arch_1": (87.84, 83.42, 92.26), "c_arch_2": (61.335, 55.105, 67.565),
        "c_arch_3": (66.54, 60.915, 72.16), "c_arch_4": (84.435, 79.29, 89.59)}
rows = []
for case in CASES:
    VEH[case] = read(case, "vehicle"); c = read(case, "citizen")
    c = c.dropna(subset=["in", "out"]).sort_values(["scenario", "agent", "day", "in", "out"])
    K = ["scenario", "agent", "day"]
    c["gap"] = (c.groupby(K)["in"].shift(-1) - c["out"]).clip(lower=0)
    g = c.groupby(K).agg(arch=("archetype", "first"), tt=("gap", "sum")).reset_index()
    p = pd.concat([pd.read_parquet(ROOT / f"data/{s}/{case}/population/pop_citizen.parquet").assign(scenario=s) for s in PARTS])
    g = g.merge(p[["scenario", "name", "WoS_subgroup", "WoS_time"]].rename(columns={"name": "agent"}), on=["scenario", "agent"])
    works = g.WoS_subgroup != "Home"; hours = works & (g.WoS_time * 5 > 30 * 60)
    rng = np.random.default_rng(42)
    for a, (o, lo, hi) in ODIN.items():
        for lab, m in {"all": g.arch == a, "workers": (g.arch == a) & works, "workers>30h": (g.arch == a) & hours}.items():
            if lab != "all" and a not in ("c_arch_0", "c_arch_1"): continue
            s = g[m].groupby(["scenario", "agent"]).tt.agg(["sum", "count"]).to_numpy(float); n = len(s)
            i = rng.integers(0, n, (2000, n)); b = s[i, 0].sum(1) / s[i, 1].sum(1); mu = s[:, 0].sum() / s[:, 1].sum()
            rows.append(dict(case=case, arch=a, group=lab, n=n, mean=mu, lo=np.quantile(b, .025), hi=np.quantile(b, .975),
                             se=b.std(ddof=1), obs=o, rel=100 * (mu / o - 1)))
V = pd.DataFrame(rows); V.to_csv(OUT / "validation_restricted.csv", index=False); print(V.round(2).to_string())
for case in CASES:
    x = V[(V.case == case) & ((V.group == "workers>30h") | ((V.group == "all") & ~V.arch.isin(["c_arch_0", "c_arch_1"])))]
    print(case, "MAE", (x["mean"] - x.obs).abs().mean(), "MAPE", x.rel.abs().mean(), "bias", (x["mean"] - x.obs).mean())

# ================= 2 and 3. charging =================
J = json.loads((ROOT / A.charging).read_text())
CYC = {"Reference": (0, 0, 0, 0), "National shares": (.5, .5, .15 / .85, .15 / .85),
       "High cycling": (1, 1, .30 / .85, .30 / .85), "Bound: all <=10 km": (1, 1, 1, 0)}   # <=5, 5-7.5, 7.5-10, 10-15 km
rc, ra = [], []
for case in CASES:
    o = J["districts"][case]["modes"]["corrected"]["optima"]
    PAR = {k: (o[k]["mu_mins"], o[k]["sigma_mins"]) for k in ("skipped_le_1pct", "unconstrained")}
    daily, dp, diag, _ = v3["load_agents"](case); tb = v3["prep_tables"](daily, dp)
    e, _, _ = ev_schedules(case); e = e[e.dist_real.notna()].copy()
    e["leg"] = e.groupby(["scenario", "agent", "day"]).cumcount()
    D = e[e.leg > 0].groupby(["scenario", "agent", "day"]).dist_real.agg(["mean", "min", "max"]).reset_index()
    ids = {t["agent"] for t in tb}; D["id"] = D.scenario + "_" + D.agent; D = D[D.id.isin(ids)]
    d = {(r.id, v3["DAY_MAP"][r.day]): r["mean"] for _, r in D.iterrows()}
    print(case, len(tb), "EVs; car-days", len(D), "mean trip km quantiles", D["mean"].quantile([0, .01, .1, .5, .9, 1]).round(1).tolist(),
          "share<=7.5", (D["mean"] <= 7.5).mean().round(3), "7.5-15", D["mean"].between(7.5, 15).mean().round(3), "shortest leg", D["min"].min())
    v = v3["run_fleet"](tb, v3["MODES"]["corrected"], 0, 0, 0)["fleet"][WARM:].max()
    print("  check peak: paper code", round(v, 1), "this code", round(simulate(tb, 0, 0, 0)[0], 1))
    base_days = sum((t["arr"] >= 0).sum() for t in tb)
    for nm, q in CYC.items():
        fl = []
        for s in range(1 if nm in ("Reference", "Bound: all <=10 km") else N_DRAWS):
            rng = np.random.default_rng(500 + s); F = []
            for t in tb:
                t = dict(t, arr=t["arr"].copy(), dep=t["dep"].copy(), e=t["e"].copy())
                for k in range(7):
                    x = d.get((t["agent"], k))
                    if x is None or x > 15: continue
                    pr = q[0] if x <= 5 else q[1] if x <= 7.5 else q[2] if x <= 10 else q[3]
                    if rng.random() < pr: t["arr"][k] = t["dep"][k] = -1; t["e"][k] = 0
                F.append(t)
            fl.append(F)
        days = np.mean([sum((t["arr"] >= 0).sum() for t in F) for F in fl])
        for pn, pv in PAR.items():
            rc.append(dict(case=case, scenario=nm, strategy=pn, days=days, days_ch=100 * (days / base_days - 1), **evaluate(fl, pv)))
    ACC = [("Access 100%", 1, None, False), ("Access 75%", .75, None, False), ("Access 50%", .5, None, False), ("Access 25%", .25, None, False),
           ("Shared 2 EV/charger", 1, 2, False), ("Shared 4 EV/charger", 1, 4, False), ("Shared 2, held to departure", 1, 2, True)]
    for nm, sh, r, hold in ACC:
        fl = []
        for s in range(N_DRAWS if sh < 1 else 1):
            pick = np.random.default_rng(900 + s).choice(len(tb), round(sh * len(tb)), replace=False); fl.append([tb[i] for i in sorted(pick)])
        for pn, pv in PAR.items():
            ra.append(dict(case=case, scenario=nm, strategy=pn, **evaluate(fl, pv, per_charger=r, hold=hold)))
for nm, r in (("cycling", rc), ("access", ra)):
    x = pd.DataFrame(r); x.to_csv(OUT / f"{nm}.csv", index=False); print(nm); print(x.round(1).to_string())
