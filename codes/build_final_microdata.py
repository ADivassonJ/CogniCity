"""Collect the microdata behind the paper in final_microdata/, with clear names and one file per content.

    python codes/build_final_microdata.py --work WORK        (WORK: folder filled by 'calibrate.py options')
Nothing is simulated again except the 300 + 40 repetitions of the mode choice (calibration), which take seconds.
'final_microdata/check_tables.py' then recomputes the tables of the paper from these files alone.
"""
import argparse, json, shutil, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--results", default="paper_v3_survey"); A = ap.parse_args()
OUT = ROOT / "final_microdata"; RES = ROOT / "results"; PARTS = [f"s0{i}" for i in range(1, 11)]
CASES = {"Kanaleneiland": "kanaleneiland", "Oog in Al": "oog_in_al"}
ARCH = {"c_arch_0": "adult_male", "c_arch_1": "adult_female", "c_arch_2": "child", "c_arch_3": "elderly", "c_arch_4": "youth"}
FAM = {"f_arch_0": "single_person", "f_arch_1": "nuclear", "f_arch_2": "single_father", "f_arch_3": "single_mother",
       "f_arch_4": "shared_student", "f_arch_5": "elderly", "f_arch_6": "large_family", "f_arch_7": "dink"}
DAYS = ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"]
ACT = {"Home_out": "home_start", "Home_in": "home_end", "WoS": "work_or_study", "Dutties": "errand"}


def save(d, path, big=False):
    p = OUT / path; p.parent.mkdir(parents=True, exist_ok=True)
    kw = dict(compression=dict(method="zip", archive_name=p.name)) if big else {}
    d.to_csv(p.with_name(p.name + ".zip") if big else p, index=False, float_format="%.6f" if big else "%.8g", **kw)
    print(f"{path}: {len(d)} rows", flush=True)


def load(case, kind):
    r = []
    for p in PARTS:
        d = pd.read_excel(RES / A.results / p / f"{case}_schedule_{kind}.xlsx"); d.insert(0, "population_part", p); r.append(d)
    d = pd.concat(r, ignore_index=True); d["day"] = pd.Categorical(d["day"].replace({"To": "Tu"}), DAYS, ordered=True); return d


def pop(case, kind):
    return pd.concat([pd.read_parquet(ROOT / f"data/{p}/{case}/population/pop_{kind}.parquet").assign(population_part=p) for p in PARTS], ignore_index=True)


def district(case, name):
    c, v = load(case, "citizen"), load(case, "vehicle"); base = f"microdata/{name}/"
    # population
    z = pop(case, "citizen"); h = pop(case, "family"); t = pop(case, "transport")
    z["weekly_hours"] = np.where(z.WoS_subgroup == "Home", 0, z.WoS_time * 5 / 60)
    adult = z.archetype.isin(["c_arch_0", "c_arch_1"])
    z["in_survey_comparison"] = ~adult | ((z.WoS_subgroup != "Home") & (z.WoS_time * 5 > 1800))
    save(pd.DataFrame(dict(population_part=z.population_part, citizen_id=z.name, household_id=z.family, archetype_code=z.archetype, archetype=z.archetype.map(ARCH),
         household_type=z.family_archetype.map(FAM), social_class=z.s_class, home_building=z.Home, work_or_study_place=z.WoS, place_type=z.WoS_subgroup,
         is_student=z.WoS_fixed == 1, activity_min_per_day=z.WoS_time, activity_hours_per_week=z.weekly_hours, in_survey_comparison=z.in_survey_comparison, prob_staying_home=z.homestay,
         can_drive=z.independent_type == 1, walk_speed_km_min=z.walk_speed, dist_work_or_study_m=z.dist_wos, dist_errands_m=z.dist_poi)), base + "citizens.csv")
    save(pd.DataFrame(dict(population_part=h.population_part, household_id=h.name, household_type_code=h.archetype, household_type=h.archetype.map(FAM),
         n_members=h.members.map(len), social_class=h.s_class, home_building=h.Home, building_type=h.Home_type)), base + "households.csv")
    car = t[t.archetype.isin(["PC_petrol", "PC_electric"])]
    save(pd.DataFrame(dict(population_part=car.population_part, vehicle_id=car.name, household_id=car.family, type=car.archetype.map({"PC_petrol": "petrol", "PC_electric": "electric"}),
         home_building=car.ubication, speed_km_min=car.v, price_eur_mj=car.price, energy_mj_km=car.mjkm, co2_g_km=car.CO2km)), base + "cars.csv")
    # mode of each person-day: the vehicle schedule records the user
    m = v[v.user.notna()].drop_duplicates(["population_part", "user", "day"])[["population_part", "user", "day", "agent", "archetype"]]
    m.columns = ["population_part", "agent", "day", "vehicle_id", "va"]
    m["mode"] = np.select([m.va == "PC_petrol", m.va == "PC_electric", m.vehicle_id == "walk"], ["petrol_car", "electric_car", "walk"], "public_transport")
    c = c.merge(m.drop(columns="va"), on=["population_part", "agent", "day"], how="left"); c["mode"] = c["mode"].fillna("no_trips")
    c = c.sort_values(["population_part", "agent", "day", "in", "out"], kind="stable")
    K = ["population_part", "agent", "day"]
    c["gap"] = (c.groupby(K, observed=True)["in"].shift(-1) - c["out"]).clip(lower=0)
    c["leg"] = c.groupby(K, observed=True).cumcount()
    g = c.groupby(K, observed=True).agg(archetype=("archetype", "first"), household=("family", "first"), ha=("family_archetype", "first"), cls=("s_class", "first"), mode=("mode", "first"),
        vehicle=("vehicle_id", "first"), trips=("leg", "max"), dist=("dist_real", "sum"), tt=("gap", "sum"), walk=("walk_time", "sum"), veh=("travel_time", "sum"),
        cost=("cost", "sum"), co2=("emissions", "sum")).reset_index()
    g = g.merge(z[["population_part", "name", "in_survey_comparison"]].rename(columns={"name": "agent"}), on=["population_part", "agent"], how="left", validate="many_to_one")
    g = g.sort_values(["population_part", "agent", "day"], key=lambda q: q.map(PARTS.index) if q.name == "population_part" else q, kind="stable")
    assert g.in_survey_comparison.notna().all() and len(g) == 7 * len(z), (len(g), len(z))
    save(pd.DataFrame(dict(population_part=g.population_part, citizen_id=g.agent, day=g.day, archetype_code=g.archetype, archetype=g.archetype.map(ARCH), household_id=g.household,
         household_type=g.ha.map(FAM), social_class=g.cls, in_survey_comparison=g.in_survey_comparison, mode=g["mode"], car_id=g.vehicle.where(g["mode"].str.endswith("car")),
         trips=g.trips, distance_km=g.dist, travel_time_min=g.tt, walking_min=g.walk, in_vehicle_min=g.veh, cost_eur=g.cost, co2_g=g.co2)), base + "citizen_days.csv")
    save(pd.DataFrame(dict(population_part=c.population_part, citizen_id=c.agent, day=c.day, step=c.leg, activity=c.todo.replace(ACT), place=c.osm_id.astype(str).str.replace("Dutties", "Duties"), arrival_min=c["in"], departure_min=c["out"],
         mode=c["mode"], trip_distance_km=c.dist_real, trip_walking_min=c.walk_time, trip_in_vehicle_min=c.travel_time, trip_cost_eur=c.cost, trip_co2_g=c.emissions)), base + "citizen_schedule.csv", True)
    x = v[v.archetype.isin(["PC_petrol", "PC_electric"])].sort_values(["population_part", "agent", "day", "in", "out"], kind="stable")
    x["step"] = x.groupby(["population_part", "agent", "day"], observed=True).cumcount()
    x["TEA [kWh]"] = x.groupby(["population_part", "agent", "day"], observed=True)["TEA [kWh]"].transform(np.sort)      # it only accumulates
    save(pd.DataFrame(dict(population_part=x.population_part, car_id=x.agent, day=x.day, step=x.step, type=x.archetype.map({"PC_petrol": "petrol", "PC_electric": "electric"}), household_id=x.family,
         driver_id=x.user, activity=x.todo.replace(ACT), place=x.osm_id.astype(str).str.replace("Dutties", "Duties"), arrival_min=x["in"], departure_min=x["out"], trip_distance_km=x.dist_real, trip_in_vehicle_min=x.travel_time,
         cumulative_energy_kwh=x["TEA [kWh]"], trip_co2_g=x.emissions)), base + "car_schedule.csv", True)


def cell_of_homes(V, case):
    """100 m cell of the home of every household (one row per household)."""
    import geopandas as gpd
    b = pd.read_parquet(ROOT / f"data/s01/{case}/population/pop_building.parquet").dropna(subset=["lat", "lon"]).drop_duplicates("osm_id")
    grid, crs = V["extract_tif_grid_cells"](V["tif_path"], V["get_boundary"](case))
    p = gpd.GeoDataFrame(b[["osm_id"]], geometry=gpd.points_from_xy(b.lon, b.lat), crs=4326).to_crs(crs)
    cell = gpd.sjoin(p, grid, how="left").groupby("osm_id")["cell_id"].first()
    return pop(case, "family").Home.map(cell)


def charging():
    """Electric cars as the charging model reads them, optimised delays, profiles, grid of delays and cells."""
    argv, sys.argv = sys.argv, ["x", "--results", A.results, "--out", tempfile.mkdtemp(), "--only"]
    P = ROOT / "codes/paper_outputs.py"; exec(compile(P.read_text(encoding="utf-8"), str(P), "exec"), {"__name__": "x", "__file__": str(P)}); sys.argv = argv
    S = ROOT / "codes/subcodes/Tests/no rules charging optimization_v3.py"; V = {"__name__": "x", "__file__": str(S)}; exec(compile(S.read_text(encoding="utf-8"), str(S), "exec"), V)
    J = json.loads((RES / "paper_v3_outputs/grid_results_summary_min.json").read_text()); E, F, O, L, G = [], [], [], [], []
    for case, name in CASES.items():
        d, dep, _, _ = V["load_agents"](case); tb = V["prep_tables"](d, dep); M = J["districts"][case]["modes"]["corrected"]
        for t in tb:
            part, car = t["agent"].split("_", 1)
            F.append((case, part, car, t["batt"], t["soc0"]))
            E += [(case, part, car, k, DAYS[k], t["dep"][k] if t["dep"][k] >= 0 else None, t["arr"][k] if t["arr"][k] >= 0 else None, t["e"][k], t["cells"][k])
                  for k in range(7) if t["arr"][k] >= 0 or t["dep"][k] >= 0]
        O += [(case, k, o["limit"], o["mu_mins"], o["sigma_mins"]) for k, o in M["optima"].items()]
        for k, (b, o) in enumerate(zip(M["profiles"]["baseline_kw_15min"], M["profiles"]["optimized_kw_15min"])): L.append((case, DAYS[k // 96], k % 96 * 15, b, o))
        G += [(case, r["mu_mins"], r["sigma_mins"], r["peak_kw"], r["share_sessions_skipped"]) for r in M["sweep"]]
        x = pd.read_csv(RES / f"paper_v3_outputs/cells_charging_{case.replace(' ', '_')}.csv")
        x.insert(3, "households", x.cell_id.map(cell_of_homes(V, case).value_counts()).fillna(0).astype(int)); save(x, f"charging/cells_{name}.csv")
    save(pd.DataFrame(F, columns=["district", "population_part", "car_id", "battery_kwh", "initial_soc"]), "charging/ev_fleet.csv")
    e = pd.DataFrame(E, columns=["district", "population_part", "car_id", "day_index", "day", "departure_min", "arrival_min", "energy_used_kwh", "parking_cell"])
    e[["departure_min", "arrival_min"]] = e[["departure_min", "arrival_min"]].astype("Int64"); save(e, "charging/ev_days.csv")
    save(pd.DataFrame(O, columns=["district", "strategy", "max_share_skipped", "mu_min", "sigma_min"]), "charging/optimised_delays.csv")
    save(pd.DataFrame(L, columns=["district", "day", "minute", "uncontrolled_kw", "unconstrained_delay_kw"]), "charging/load_profiles_15min.csv")
    save(pd.DataFrame(G, columns=["district", "mu_min", "sigma_min", "peak_kw", "share_skipped"]), "charging/delay_grid.csv")


def calibration():
    sys.path.insert(0, str(ROOT / "codes/calibration")); import calibrate as C
    M = C.Model(tempfile.mkdtemp(), A.work); R = []; names = list(ARCH.values())
    def reps(T, seeds, **k):
        for s in seeds:
            m, _, _, l, _ = M.stats(T, [s])
            for i, case in enumerate(CASES): R.append(dict(k, repetition=s, district=case, **{f"time_{n}": m[i, a] for a, n in enumerate(names)}, **{f"pct_days_over_3h_walk_{n}": 100 * l[i, a] for a, n in enumerate(names)}))
    for k, T in dict(survey=C.SURVEY, calibrated=C.FINAL).items(): reps(T, range(200000, 200300), thresholds=k)
    save(pd.DataFrame(R), "calibration/repetitions_300.csv"); R.clear()
    for b in (2, 3, 3.5, 4, 4.5, 5, 6, C.SURVEY[2, 1]): reps(C.T1([b]), range(80000, 80040), beta_child_km=b)
    save(pd.DataFrame(R)[["beta_child_km", "repetition", "district", "time_child", "pct_days_over_3h_walk_child"]], "calibration/beta_child_profile.csv"); R.clear()
    rng = np.random.default_rng(11)
    for k in range(10):
        fit = np.sort(rng.permutation(10)[:5]); mk = np.isin(M.part, fit); x = C.select(M, range(300000, 300012), mk)
        f, h = (M.stats(C.T1([x]), range(310000, 310040), q)[4].mean(0) for q in (mk, ~mk))
        R.append(dict(partition=k + 1, parts_used=" ".join(PARTS[i] for i in fit), beta_child_km=x, error_used_kanaleneiland=f[0], error_used_oog_in_al=f[1], error_not_used_kanaleneiland=h[0], error_not_used_oog_in_al=h[1]))
    save(pd.DataFrame(R), "calibration/random_partitions.csv")


if __name__ == "__main__":
    for sub in ("microdata", "charging", "calibration", "sensitivity", "inputs"): shutil.rmtree(OUT / sub, ignore_errors=True)
    for case, name in CASES.items(): district(case, name)
    charging(); calibration()
    r = pd.read_csv(RES / "calibration/charging_replications.csv"); r["set"] = r["set"].astype(str).replace({"base": "100"})
    lab = {f"tt{i}": f"time_{n}" for i, n in enumerate(ARCH.values())}
    for a, b in (("1", "limit_1pct"), ("3", "limit_3pct"), ("U", "unconstrained")): lab |= {"red" + a: f"peak_reduction_pct_{b}", "wk" + a: f"weekday_peak_reduction_pct_{b}", "skip" + a: f"skipped_pct_{b}", "below" + a: f"departures_below_80_pct_{b}"}
    save(r.rename(columns=lab | {"set": "thresholds_pct", "run": "repetition", "case": "district", "n_ev": "electric_cars", "peak": "uncontrolled_peak_kw", "peak_weekday": "uncontrolled_weekday_peak_kw", "peak_saturday": "uncontrolled_saturday_peak_kw", "peak_sunday": "uncontrolled_sunday_peak_kw", "kwh": "energy_week_kwh"}), "sensitivity/thresholds_100_repetitions.csv")
    a = pd.read_csv(RES / "paper_v3_outputs/sensitivity/access.csv").rename(columns={"case": "district", "n_ev": "electric_cars", "peak": "uncontrolled_peak_kw", "energy": "energy_week_kwh",
        "skipped_unc": "skipped_pct_uncontrolled", "peak_delay": "delayed_peak_kw", "red": "peak_reduction_pct", "red_sd": "peak_reduction_sd", "skipped": "skipped_pct", "below80": "departures_below_80_pct"})
    save(a, "sensitivity/charging_access.csv")
    (OUT / "inputs").mkdir(exist_ok=True); shutil.copy(ROOT / "system/saturday_work.csv", OUT / "inputs/saturday_work.csv")
    T = pd.read_csv(ROOT / "system/mode_choice_thresholds.csv"); T["archetype"] = T.archetype.map(ARCH); save(T.rename(columns={"D1": "alpha_km", "D2": "beta_km", "D3": "gamma_km"}), "inputs/mode_choice_thresholds.csv")
    save(pd.DataFrame(dict(archetype_code=list(ARCH), archetype=list(ARCH.values()), mean_travel_time_min=[86.12, 87.84, 61.335, 66.54, 84.435], ci95_low=[82.49, 83.42, 56.924, 62.553, 80.747], ci95_high=[89.75, 92.26, 65.746, 70.527, 88.123])), "inputs/survey_travel_time.csv")
