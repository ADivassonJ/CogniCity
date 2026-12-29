"""Recompute the result tables of the paper from the files of this folder and compare them with the printed values.

    python check_tables.py            (Python 3 with numpy and pandas; about one minute)

It uses nothing outside this folder. The travel times (Tables 4 and 5) come from the daily record of each citizen, and the
charging results (Tables 7 and 8) from a charging simulation written out below. Tables 6, 9, G1, G2, H1, I1 and I2 are
summaries of repeated runs, whose individual results are in 'calibration' and 'sensitivity'.
"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
CASES = {"Kanaleneiland": "kanaleneiland", "Oog in Al": "oog_in_al"}
NAMES = ["adult_male", "adult_female", "child", "elderly", "youth"]; CODES = [f"c_arch_{i}" for i in range(5)]
S = pd.read_csv(HERE / "inputs/survey_travel_time.csv").set_index("archetype"); OBS = S.mean_travel_time_min[NAMES].to_numpy()
total = bad = 0


def compare(table, computed):
    """computed: one list per row; every printed number must equal the computed one at the printed number of decimals"""
    global total, bad
    printed = pd.read_csv(HERE / f"paper_tables/{table}.csv", dtype=str, keep_default_na=False); n0, b0 = total, bad
    assert len(printed) == len(computed), table
    for row, calc in zip(printed.itertuples(index=False), computed):
        cells = [c for c in list(row)[-len(calc):]]
        for col, cell, value in zip(printed.columns[-len(calc):], cells, calc):
            if value is None: continue
            total += 1
            if isinstance(value, str): ok = cell == value
            else:
                numbers = re.findall(r"[+-]?\d+(?:\.\d+)?", cell); values = np.atleast_1d(value).astype(float)
                ok = len(numbers) == len(values) and all(abs(float(p) - v) <= 0.5 * 10.0 ** -len(p.partition(".")[2]) + 1e-6 for p, v in zip(numbers, values))
            if not ok: bad += 1; print(f"  DIFFERENT  {table}  {row[0]} / {row[1]}  {col}: printed {cell}, computed {value}")
    print(f"{table}: {total - n0 - (bad - b0)} of {total - n0} values reproduced")


# ---------------------------------------------------------------- travel times
def travel_times():
    t4, t5 = [], []
    for name in CASES.values():
        d = pd.read_csv(HERE / f"microdata/{name}/citizen_days.csv"); rng = np.random.default_rng(42)
        works = pd.read_csv(HERE / f"microdata/{name}/citizens.csv")[["population_part", "citizen_id", "place_type"]]
        d = d.merge(works, on=["population_part", "citizen_id"])
        for i, code in enumerate(CODES):
            a = d[d.archetype_code == code]; q = a.travel_time_min.quantile([.1, .5, .9, .25, .75]).to_numpy()
            t5.append([q[0], q[1], q[2], a.travel_time_min.std(), q[4] - q[3], len(a) // 7, len(a)])
            groups = [a, a[a.place_type != "Home"], a[a.in_survey_comparison]] if i < 2 else [a]      # the last group is the one reported
            for g in groups:                                                                          # bootstrap by citizen, with all the days of each
                s = g.groupby(["population_part", "citizen_id"]).travel_time_min.agg(["sum", "count"]).to_numpy(float)
                k = rng.integers(0, len(s), (2000, len(s))); b = s[k, 0].sum(1) / s[k, 1].sum(1); mean = s[:, 0].sum() / s[:, 1].sum()
            o = S.iloc[i]
            t4.append([mean, *np.quantile(b, [.025, .975]), b.std(ddof=1), o.mean_travel_time_min, o.ci95_low, o.ci95_high,
                       (o.ci95_high - o.ci95_low) / 2 / 1.96, 100 * (mean / o.mean_travel_time_min - 1)])
    compare("table_4", t4); compare("table_5", t5)
    e = np.array([r[-1] for r in t4]).reshape(2, 5)
    print("  mean absolute relative error (%):", dict(zip(CASES, abs(e).mean(1).round(1).tolist())), "| without children:", dict(zip(CASES, abs(np.delete(e, 2, 1)).mean(1).round(1).tolist())))


# ---------------------------------------------------------------- charging
KW, WEEK = 3.7, 7 * 1440        # charging power (kW) and minutes of a week


def simulate(cars, mu, sigma, seed):
    """The same week twice, minute by minute; the second one is evaluated, so what is charged after Sunday falls on Monday.
    Cars charge at home up to 80 %. With a delay, sessions that arrive with 50 % or more start later."""
    rng = np.random.default_rng(seed); fleet = np.zeros(4 * WEEK); cells = {}; sessions = skipped = below80 = below50 = 0; stored = 0.0
    for battery, soc, arr, dep, used, cell in cars:
        leaving = [w * WEEK + d * 1440 + dep[d] for w in range(3) for d in range(7) if dep[d] >= 0]
        for w in (0, 1):
            for d in range(7):
                if arr[d] < 0: continue
                home = w * WEEK + d * 1440 + arr[d]; leave = next(x for x in leaving if x >= w * WEEK + (d + 1) * 1440); start = home
                soc = max(soc - used[d] / battery, 0.0); need = max(0.0, (0.8 - soc) * battery); sessions += w * (need > 0)
                if need > 0:
                    if (mu > 0 or sigma > 0) and soc >= 0.5: start += int(max(0, rng.normal(mu, sigma)))
                    end = min(start + int(np.ceil(need / (KW / 60))), leave)
                    if start >= leave: skipped += w
                    elif end > start:
                        got = min(need, (end - start) * KW / 60); p = np.full(end - start, KW); p[-1] = KW * (1 - ((end - start) * KW / 60 - got) / (KW / 60))
                        fleet[start:end] += p; cells.setdefault(cell[d], np.zeros(4 * WEEK))[start:end] += p; soc = min(soc + got / battery, 0.8)
                below80 += w * (soc < 0.8 - 1e-6); below50 += w * (soc < 0.5 - 1e-9)
        stored += soc * battery
    days = sum(a >= 0 for c in cars for a in c[2]); w = fleet[WEEK:2 * WEEK]; k = int(w.argmax())
    return dict(peak=w.max(), peak15=w.reshape(-1, 15).mean(1).max(), mean=w.mean(), lf=100 * w.mean() / w.max(), skipped=100 * skipped / sessions, below80=100 * below80 / days,
                below50=100 * below50 / days, kwh=w.sum() / 60, stored=stored / len(cars), cell=max(c[WEEK:2 * WEEK].max() for c in cells.values()), w=w,
                when=f"{['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'][k // 1440]} {k % 1440 // 60:02d}:{k % 60:02d}")


def charging():
    fleet, days = pd.read_csv(HERE / "charging/ev_fleet.csv"), pd.read_csv(HERE / "charging/ev_days.csv"); P = pd.read_csv(HERE / "charging/optimised_delays.csv").set_index(["district", "strategy"])
    L = pd.read_csv(HERE / "charging/load_profiles_15min.csv"); t7, t8 = [], []
    for case in CASES:
        by = {k: g for k, g in days[days.district == case].groupby(["population_part", "car_id"])}; cars = []
        for r in fleet[fleet.district == case].itertuples():
            arr, dep, used, cell = [-1] * 7, [-1] * 7, [0.0] * 7, [None] * 7
            for x in by[(r.population_part, r.car_id)].itertuples():
                if x.arrival_min == x.arrival_min: arr[x.day_index], used[x.day_index], cell[x.day_index] = int(x.arrival_min), x.energy_used_kwh, x.parking_cell
                if x.departure_min == x.departure_min: dep[x.day_index] = int(x.departure_min)
            cars.append((r.battery_kwh, r.initial_soc, arr, dep, used, cell))
        n = len(cars); u = simulate(cars, 0, 0, 1234); r8 = [[u["peak"], None, None]]
        for strategy in ("skipped_le_1pct", "skipped_le_3pct", "unconstrained"):
            mu, sg = P.loc[(case, strategy), ["mu_min", "sigma_min"]]; R = [simulate(cars, mu, sg, 2234 + k) for k in range(20)]; pk = np.array([x["peak"] for x in R]); lf = np.array([x["lf"] for x in R])
            r8.append([[pk.mean(), pk.std(ddof=1)], 100 * (1 - pk.mean() / u["peak"]), [mu / 60, sg / 60]])
        o = simulate(cars, mu, sg, 1234); t8.append(r8)
        f = lambda key, s=1: [u[key] * s, o[key] * s]
        t7.append([[n, None], f("peak"), f("peak15"), f("peak", 1 / n), f("peak", 1 / n / KW), f("mean"), f("lf"), f("when", 1), f("cell"), f("skipped"), f("below80"), f("below50"), f("kwh"),
                   [100 * (1 - np.mean([simulate(cars, mu, sg, 1234 + k)["peak"] for k in range(10)]) / u["peak"]), None], [[pk.mean(), pk.std(ddof=1)], None], [100 * (1 - pk.mean() / u["peak"]), None], [[lf.mean(), lf.std(ddof=1)], None], [[mu / 60, sg / 60], None]])
        g = L[L.district == case].uncontrolled_kw.to_numpy()
        week = u["w"].reshape(-1, 1440).max(1)[:5]
        assert abs(u["w"].reshape(-1, 15).mean(1) - g).max() < 0.01, "load profile"
        print(f"  {case}: uncontrolled peak {u['peak']:.0f} kW; highest weekday peak {max(week):.0f} kW; reduction against it {100 * (1 - r8[1][0][0] / max(week)):.0f} % (limit 1 %)")
    compare("table_7", [a + b for a, b in zip(*t7)]); compare("table_8", [a + b for a, b in zip(*t8)])


# ---------------------------------------------------------------- repeated runs
def repeated_runs():
    R = pd.read_csv(HERE / "calibration/repetitions_300.csv"); T = [f"time_{n}" for n in NAMES]; col = [(t, c) for c in CASES for t in ("survey", "calibrated")]
    g = {k: x for k, x in R.groupby(["thresholds", "district"])}; err = {k: 100 * (x[T].mean().to_numpy() / OBS - 1) for k, x in g.items()}
    compare("table_6", [[err[k][i] for k in col] for i in range(5)] + [[abs(err[k]).mean() for k in col], [abs(np.delete(err[k], 2)).mean() for k in col]])
    col = [(t, c) for t in ("survey", "calibrated") for c in CASES]; m = {k: 100 * abs(x[T].to_numpy() / OBS - 1).mean(1) for k, x in g.items()}
    compare("table_I1", [[err[k][i] for k in col] for i in range(5)] + [[[m[k].mean(), m[k].std(ddof=1)] for k in col], [[m[k].min(), m[k].max()] for k in col]]
            + [[g[k][f"pct_days_over_3h_walk_{n}"].mean() for k in col] for n in ("child", "elderly")])
    B = pd.read_csv(HERE / "calibration/beta_child_profile.csv").groupby(["beta_child_km", "district"]).mean(numeric_only=True); rows = []
    for b in B.index.levels[0]:
        e = [100 * (B.loc[(b, c), "time_child"] / OBS[2] - 1) for c in CASES]; rows.append([*e, np.mean(np.abs(e)), B.loc[b, "pct_days_over_3h_walk_child"].max()])
    compare("table_I2", rows)
    X = pd.read_csv(HERE / "sensitivity/thresholds_100_repetitions.csv"); E = 100 * abs(X[T].to_numpy() / OBS - 1)
    X["mae"], X["mare"], X["use"], X["mwh"], X["cf"] = abs(X[T].to_numpy() - OBS).mean(1), E.mean(1), X.car_days / X.electric_cars, X.energy_week_kwh / 1000, X.uncontrolled_peak_kw / X.electric_cars / KW
    m = X.groupby(["district", "thresholds_pct"]).mean(numeric_only=True); key = [(c, p) for c in CASES for p in (80, 100, 120)]
    cols = ["mae", "mare", "use", "electric_cars", "mwh", "uncontrolled_peak_kw", "cf"] + [f"{a}_{b}" for b in ("limit_1pct", "limit_3pct", "unconstrained") for a in ("peak_reduction_pct", "skipped_pct", "departures_below_80_pct")]
    compare("table_G1", [[m.loc[k, c] for k in key] for c in cols]); compare("table_G2", [[OBS[i]] + [m.loc[k, c] for k in key] for i, c in enumerate(T)])
    base = X[X.thresholds_pct == 100].groupby("district")
    compare("table_9", [[v for c in CASES for g9 in [base.get_group(c)] for v in ([g9[f"peak_reduction_pct_{k}"].mean(), g9[f"peak_reduction_pct_{k}"].std()],
            [g9[f"weekday_peak_reduction_pct_{k}"].mean(), g9[f"weekday_peak_reduction_pct_{k}"].std()], g9[f"skipped_pct_{k}"].mean(), g9[f"departures_below_80_pct_{k}"].mean())] for k in ("limit_1pct", "limit_3pct", "unconstrained")])
    H = pd.read_csv(HERE / "sensitivity/charging_access.csv"); rows = []
    for (c, s), x in H.groupby(["district", "scenario"], sort=False):
        a, b = x.set_index("strategy").loc["skipped_le_1pct"], x.set_index("strategy").loc["unconstrained"]; q = lambda r: [r.peak_reduction_pct, r.peak_reduction_sd] if s in ("Access 75%", "Access 50%", "Access 25%") else r.peak_reduction_pct
        rows.append([a.electric_cars, a.uncontrolled_peak_kw, a.delayed_peak_kw, q(a), a.skipped_pct, q(b), b.skipped_pct])
    compare("table_H1", rows)


travel_times(); charging(); repeated_runs()
print(f"\n{total - bad} of {total} printed values reproduced"); sys.exit(bad > 0)
