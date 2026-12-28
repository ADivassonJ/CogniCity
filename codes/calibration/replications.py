"""Charging results over repeated mode choices, for the survey averages as thresholds and for 80 % and 120 % of their values.

    python replications.py --work DIR --n 100        (DIR: folder filled by 'calibrate.py options')
The daily schedules are fixed; each replication repeats the mode choice of the whole population and the charging model.
"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibrate import CASES, OBS, PARTS, ROOT, SURVEY, Model

ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--n", type=int, default=100)
ap.add_argument("--results", default="paper_v3_survey"); ap.add_argument("--out", default="results/calibration/charging_replications.csv"); A = ap.parse_args()
SETS = {"base": SURVEY, "80": SURVEY * .8, "120": SURVEY * 1.2}


def ev_rows(job):
    """Schedule rows of every electric car for each of its possible users and days (option index j)."""
    case, part = job
    from subcodes import vehicle_choice_model as VC
    from subcodes.tools_spatial import BuildingIndex
    P = ROOT / "data" / part / case
    pops = {k: pd.read_parquet(P / f"population/pop_{k}.parquet") for k in ("building", "citizen", "transport")}
    ar = pd.read_excel(P / "archetypes/pop_archetypes_transport.xlsx").query("state != 'inactive'")
    ctx = VC.ChoiceContext(pops, {"transport": ar}, BuildingIndex(pops["building"]), case, "Mo")
    td = pd.read_excel(ROOT / "results" / A.results / part / f"{case}_todolist.xlsx")
    O = pd.read_parquet(f"{A.work}/O_{case[:3]}_{part}.parquet"); ev = O.index[O.ev]; ks = O.k[ev].values; vs = O.vid[ev].values
    want = {}
    for j, k, v in zip(ev, ks, vs): want.setdefault(k, []).append((j, v))
    k, R = -1, []
    for (day, f), g in td.groupby(["day", "family"], sort=False):
        by = {}
        for r in g.to_dict("records"): by.setdefault(r["agent"], []).append(r)
        by = {c: sorted(l, key=lambda r: r["trip"]) for c, l in by.items() if len(l) > 1}
        cars = sorted((v for v in ctx.vehicles.get(f, []) if v["name"] not in VC.SHARED_MODES), key=lambda v: v["name"])
        for c, l in by.items():
            k += 1
            for j, v in want.get(k, []):
                places = [t["osm_id"] for t in l]
                e = [ctx.calculator.evaluate(q, cars[v], ctx.citizens[c]) for q in zip(places, places[1:])]
                assert cars[v]["archetype"] == "PC_electric"
                for r in VC.create_vehicle_schedule(VC.create_citizen_schedule(e, l), e, True): R.append(dict(r, day=day, j=j))
    X = pd.DataFrame(R); X["scenario"] = part; X["case"] = case; X["n_opt"] = len(O); return X


def charging():
    S = ROOT / "codes/subcodes/Tests/sensitivity_cycling_access.py"; keep, sys.argv = sys.argv, ["x", "--results", A.results, "--out", str(Path(A.work) / "tmp")]
    g = {"__name__": "x", "__file__": str(S)}; exec(S.read_text().split("out = {}\n# =====")[0], g); sys.argv = keep; g["N_DRAWS"] = 8; return g


def strategies(m):
    """Delay (mean, sd) of the three optima, and F: the grid point with fewest skipped sessions within 1 point of the unconstrained optimum."""
    o = {l: (m["optima"][k]["mu_mins"], m["optima"][k]["sigma_mins"]) for k, l in (("skipped_le_1pct", "1"), ("skipped_le_3pct", "3"), ("unconstrained", "U"))}
    p0 = m["baseline"]["peak_kw"]; best = m["optima"]["unconstrained"]["obj"]
    near = [r for r in m["sweep"] if r["peak_kw"] <= best + 0.01 * p0]; f = min(near, key=lambda r: r["share_sessions_skipped"])
    return dict(o, F=(f["mu_mins"], f["sigma_mins"]))


def one(job):
    global M, X, G, J
    if "M" not in globals():
        M, G = Model(A.work + f"/p{__import__('os').getpid()}", A.work), charging(); X = pd.read_pickle(f"{A.work}/ev_rows.pkl")
        J = json.loads((ROOT / "results/paper_v3_outputs/grid_results_summary_min.json").read_text())
    nm, s = job; ch = M.run(SETS[nm], s); out = []; ok = M.ok
    for i, case in enumerate(CASES):
        G["VEH"][case] = X[(X.case == case) & X.g.isin(ch[M.is_ev[ch]])].reset_index(drop=True)
        d, dp, _, _ = G["v3"]["load_agents"](case); tb = G["v3"]["prep_tables"](d, dp)
        tt = [M.tt[ch][ok & (M.g == 5 * i + a)].mean() for a in range(5)]
        run, cfg = G["v3"]["run_fleet"], G["v3"]["MODES"]["corrected"]
        base = run(tb, cfg, 0, 0, 0)["fleet"][2880:]; day = base.reshape(-1, 1440).max(1)      # Wednesday to Sunday
        r = dict(set=nm, run=s, case=case, n_ev=len(tb), car_days=sum((t["arr"] >= 0).sum() for t in tb), mare=100 * np.mean(abs(np.array(tt) / OBS - 1)), mae=np.mean(abs(np.array(tt) - OBS)), **{f"tt{a}": x for a, x in enumerate(tt)})
        r.update(peak=base.max(), peak_weekday=day[:3].max(), peak_saturday=day[3], peak_sunday=day[4], kwh=base.sum() / 60)
        for l, (mu, sg) in strategies(J["districts"][case]["modes"]["corrected"]).items():
            Z = [run(tb, cfg, mu, sg, 2000 + j) for j in range(8)]; pk = np.mean([z["fleet"][2880:].max() for z in Z])
            r.update({"red" + l: 100 * (1 - pk / r["peak"]), "wk" + l: 100 * (1 - pk / r["peak_weekday"]),
                      "skip" + l: 100 * np.mean([z["cnt"][3] / z["cnt"][0] for z in Z]), "below" + l: 100 * np.mean([z["cnt"][7] / z["cnt"][5] for z in Z])})
        out.append(r)
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex: L = list(ex.map(ev_rows, [(c, p) for c in CASES for p in PARTS]))
    off = 0
    for x in L: x["g"] = x.j + off; off += x.n_opt.iloc[0]
    pd.concat(L, ignore_index=True).drop(columns=["j", "n_opt"]).to_pickle(f"{A.work}/ev_rows.pkl"); print("ev rows ready", flush=True)
    R = []
    with ProcessPoolExecutor(2) as ex:
        for n, r in enumerate(ex.map(one, [(k, 60000 + s) for s in range(A.n) for k in SETS], chunksize=4)):
            R += r
            if n % 30 == 29: pd.DataFrame(R).to_csv(ROOT / A.out, index=False); print(n + 1, flush=True)
    D = pd.DataFrame(R); D.to_csv(ROOT / A.out, index=False)
    print(D.drop(columns="run").groupby(["case", "set"]).agg(["mean", "std"]).round(2).T.to_string())
