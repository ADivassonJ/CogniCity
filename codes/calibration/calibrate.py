"""Calibration of the mode-choice thresholds against the mean daily travel times of the survey.

Step 1 (options)  uses the functions of vehicle_choice_model.py to compute, for every person-day and
                  every vehicle available, the travel time, trip distance and EV use. No choice is made.
Step 2 (engine.c) repeats only the mode choice: random order of the household members, piecewise-linear
                  rule, cars used by one member per day. One run of the 21 730 agents x 7 days takes ms.
Step 3            de: differential evolution, 3 thresholds or all 14.
                  profile: error against each calibrated threshold.
                  compare: 300 independent replications of survey, previous and calibrated thresholds.
                  cv: calibration on five random population parts, evaluation on the other five.
Usage: python calibrate.py options --results 100 --work DIR ; python calibrate.py {de,profile,compare,cv} --work DIR
"""
import argparse, ctypes, json, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent.parent
CASES = ["Kanaleneiland", "Oog in Al"]; PARTS = [f"s0{i}" for i in range(1, 11)]
OBS = np.array([86.12, 87.84, 61.335, 66.54, 84.435])        # min/day: men, women, child, elderly, youth
CAR = np.array([.45, .35, 0, .32, .26])                      # car-driver share of trips (same survey averages)
SURVEY = np.array([[1.893, 8.697, 21.313], [1.75, 7.688, 13.938], [1.255, 8.725, 0], [1.965, 7.63, 15.48], [1.345, 8.41, 18.865]])
PREVIOUS = np.array([[1.893, 6.323, 21.313], [1.75, 4.688, 13.938], [1.255, 5.995, 0], [1.965, 2.73, 15.48], [1.345, 9.41, 18.865]])
FINAL = SURVEY.copy(); FINAL[2, 1] = 4.0; FINAL[3] = [1.965, 5.0, 7.7]


def options(job):
    case, part, results, work = job
    sys.path.insert(0, str(ROOT / "codes"))
    from subcodes import vehicle_choice_model as VC
    from run_paper import add_caches
    add_caches(VC)
    P = ROOT / "data" / part / case
    bl, ci, tr = (pd.read_parquet(P / f"population/pop_{k}.parquet") for k in ("building", "citizen", "transport"))
    ar = pd.read_excel(P / "archetypes/pop_archetypes_transport.xlsx")
    td = pd.read_excel(ROOT / "results" / results / part / f"{case}_todolist.xlsx")
    cd = {r["name"]: r for r in ci.to_dict("records")}; fv = {f: g.to_dict("records") for f, g in tr.groupby("family")}
    md, op, fi = [], [], -1
    for (day, f), g in td.groupby(["day", "family"], sort=False):
        by = {}
        for r in g.to_dict("records"): by.setdefault(r["agent"], []).append(r)
        by = {c: l for c, l in by.items() if len(l) > 1}
        if not by: continue
        fi += 1; vid = {}
        for c, l in by.items():
            m = VC.VSM_calculation(VC.route_creation(l), list(fv.get(f, [])), cd[c], ar, bl, None)
            v = {}
            for x in m: v.setdefault(x["vehicle"], []).append(x)
            r = cd[c]; k = len(md); md.append((fi, r["archetype"], r["WoS_subgroup"], r["WoS_time"]))
            for n in ["walk", "Public_transport"] + sorted(n for n in v if "priv" in n):
                if n not in v: continue
                s = sorted(VC.create_citizen_schedule(v[n], c, l), key=lambda q: q["trip"])
                tt = sum(max(0, b["in"] - a["out"]) for a, b in zip(s, s[1:]))
                t = 0 if n == "walk" else 1 if n == "Public_transport" else 2
                op.append((k, t, -1 if t < 2 else vid.setdefault(n, len(vid)), sum(x["distance"] for x in v[n]), len(v[n]), tt,
                           v[n][0]["archetype"] == "PC_electric"))
    D = pd.DataFrame(md, columns=["fam", "arch", "WoS_subgroup", "WoS_time"]); O = pd.DataFrame(op, columns=["k", "t", "vid", "sd", "nr", "tt", "ev"])
    D["case"], D["scenario"] = case, part
    D.to_parquet(f"{work}/D_{case[:3]}_{part}.parquet"); O.to_parquet(f"{work}/O_{case[:3]}_{part}.parquet")
    return case, part, len(D)


class Model:
    def __init__(self, work):
        so = Path(work) / "engine.so"
        subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-o", str(so), str(HERE / "engine.c")], check=True)
        self.f = ctypes.CDLL(str(so)).run; Ds, Os, off, foff = [], [], 0, 0
        for c in CASES:
            for p in PARTS:
                d = pd.read_parquet(f"{work}/D_{c[:3]}_{p}.parquet"); o = pd.read_parquet(f"{work}/O_{c[:3]}_{p}.parquet")
                o["k"] += off; d["fam"] += foff; off += len(d); foff = d.fam.max() + 1; Ds.append(d); Os.append(o)
        D, O = pd.concat(Ds, ignore_index=True), pd.concat(Os, ignore_index=True)
        a = D.arch.str[-1].astype(int).values
        self.ok = (a > 1) | ((D.WoS_subgroup != "Home") & (D.WoS_time * 5 > 1800)).values   # adults: >30 h/week, as in the survey
        self.g = (D.case == CASES[1]).values * 5 + a; self.part = D.scenario.str[2:].astype(int).values - 1
        cut = lambda x: np.r_[np.flatnonzero(np.r_[True, np.diff(x) != 0]), len(x)].astype(np.int32)
        self.a = [cut(D.fam.values), cut(O.k.values), a.astype(np.int32), O.t.values.astype(np.int8), O.vid.values.astype(np.int32),
                  O.sd.values.astype(float), O.nr.values.astype(np.int32)]
        self.tt, self.ty = O.tt.values.astype(float), O.t.values; self.long = ((self.ty == 0) & (self.tt > 180)).astype(float)

    def run(self, T, seed):
        T = np.ascontiguousarray(T, float); ch = np.empty(len(self.g), np.int32); q = lambda x: x.ctypes.data_as(ctypes.c_void_p)
        self.f(len(self.a[0]) - 1, *map(q, self.a), q(T), ctypes.c_uint64(seed * 7919 + 1), q(ch)); return ch

    def stats(self, T, seeds, mask=None):
        """mean time, car share, pooled car share, share of days with >3 h on foot, MAPE per replication"""
        al = np.ones(len(self.g), bool) if mask is None else mask; ok = self.ok & al; b = lambda i, w=None: np.bincount(self.g[i], w, 10).reshape(2, 5)
        n, N = b(ok), b(al); m = c = l = 0; E = []
        for s in seeds:
            ch = self.run(T, s); x = b(ok, self.tt[ch][ok]) / n; m = m + x; E.append(100 * abs(x / OBS - 1).mean(1))
            c = c + b(al, self.ty[ch][al] == 2); l = l + b(al, self.long[ch][al])
        k = len(seeds); return m / k, c / k / N, c.sum(0) / k / N.sum(0), l / k / N, np.array(E)


def T3(x): T = SURVEY.copy(); T[2, 1] = x[0]; T[3, 1:] = x[1], x[1] + x[2]; return T
def T14(x):
    T, i = np.zeros((5, 3)), 0
    for a in range(5):
        T[a, 0], T[a, 1] = x[i], x[i] + x[i + 1]; i += 2
        if a != 2: T[a, 2] = T[a, 1] + x[i]; i += 1
    return T


def objective(x, M, f, seeds):
    """MAPE of the ten means + penalties: car share above the survey, more than 0.05 % of days with >3 h on foot"""
    m, c, p, l, _ = M.stats(f(x), seeds)
    return 100 * abs(m / OBS - 1).mean() + 100 * np.clip(p - CAR, 0, None).sum() + 1000 * np.clip(l - .0005, 0, None).sum()


def select(M, seeds, mask=None):
    """Among the values within one point of the lowest error and without all-day walking, the closest to the survey."""
    from scipy.optimize import brentq
    r = np.array([(b, 100 * abs(m[:, 2] / OBS[2] - 1).mean(), 100 * l[:, 2].max()) for b in np.arange(1.5, 6.01, .25)
                  for m, _, _, l, _ in [M.stats(T3([b, 5, 2.7]), seeds, mask)]])
    child = r[(r[:, 1] < r[:, 1].min() + 1) & (r[:, 2] < .05), 0].max(); r = []
    for b in np.arange(2.5, 6.51, .5):
        try: G = brentq(lambda x: M.stats(T3([child, b, x - b]), seeds, mask)[2][3] - CAR[3], b + .02, 14, xtol=.03)
        except ValueError: continue
        m, _, _, l, _ = M.stats(T3([child, b, G - b]), seeds, mask); r.append((b, G, 100 * abs(m[:, 3] / OBS[3] - 1).mean(), 100 * l[:, 3].max()))
    r = np.array(r); q = r[(r[:, 2] < r[:, 2].min() + 1) & (r[:, 3] < .05)][-1]
    return child, q[0], round(q[1], 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["options", "de", "profile", "compare", "cv"])
    ap.add_argument("--results", default="100"); ap.add_argument("--work", required=True); ap.add_argument("--free", type=int, default=3, choices=[3, 14])
    ap.add_argument("--n", type=int, default=300); A = ap.parse_args(); os.makedirs(A.work, exist_ok=True)
    if A.step == "options":
        with ProcessPoolExecutor(2) as ex:
            for r in ex.map(options, [(c, p, A.results, A.work) for c in CASES for p in PARTS]): print(*r, flush=True)
        sys.exit()
    M = Model(A.work)
    if A.step == "de":
        from scipy.optimize import differential_evolution
        f, B, kw = (T3, [(1.3, 16), (2, 15), (.05, 15)], dict(popsize=12, maxiter=40)) if A.free == 3 else \
                   (T14, sum([[(.3, 4), (.05, 14)] + ([] if a == 2 else [(.05, 20)]) for a in range(5)], []), dict(popsize=7, maxiter=110))
        for s in range(1, 6 if A.free == 3 else 2):
            r = differential_evolution(objective, B, args=(M, f, range(70000 + 100 * s, 70000 + 100 * s + (8 if A.free == 3 else 4))), seed=s, polish=False, tol=1e-4, **kw)
            print(s, np.round(f(r.x), 2).tolist(), "MAPE", M.stats(f(r.x), range(50000, 50000 + A.n))[4].mean(0).round(2), flush=True)
    elif A.step == "profile": print("child beta, elderly beta, elderly gamma:", select(M, range(80000, 80040)))
    elif A.step == "compare":
        for k, T in dict(survey=SURVEY, previous=PREVIOUS, calibrated=FINAL).items():
            m, c, p, l, E = M.stats(T, range(200000, 200000 + A.n)); print(k, "MAPE", E.mean(0).round(2), "sd", E.std(0, ddof=1).round(2), "range", E.min(0).round(1), E.max(0).round(1)); print("  error %", (100 * (m / OBS - 1)).round(1).tolist())
    else:
        rng = np.random.default_rng(11)
        for k in range(10):
            mk = np.isin(M.part, rng.permutation(10)[:5]); x = select(M, range(300000, 300012), mk); T = T3([x[0], x[1], x[2] - x[1]])
            print(k, x, "fit", M.stats(T, range(310000, 310040), mk)[4].mean(0).round(1), "held out", M.stats(T, range(310000, 310040), ~mk)[4].mean(0).round(1), flush=True)
