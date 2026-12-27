import math
from pathlib import Path

import pandas as pd
import networkx as nx
import pandapower as pp


# =========================
# STUDY SETTINGS
# =========================
CASES = {
    "Annelinn": {"root": "Node_43"},
    "Aradas": {"root": "Node_20"},
    "Kanaleneiland": {"root": "Node_67"},
}

# Keywords to find the files on the Desktop
PATTERNS = {
    "nodes": ["node_data", "nodes", "bus", "buses", "node"],
    "lines": ["line_data", "lines", "branch", "edges", "line"],
    "excel": ["datos_extraidos", "extracted", "data", "inputs", "demand", "limits"],
}

# =========================
# ANOMALY THRESHOLDS
# =========================
VN_KV = 20.0
VM_PU_SET = 1.00
V_MIN_PU = 0.95
V_MAX_PU = 1.05
LINE_LOADING_MAX_PCT = 100.0

# Assumed electrical values per km (when the real impedances are not known)
R_OHM_PER_KM = 0.40
X_OHM_PER_KM = 0.10
C_NF_PER_KM = 10.0

USE_HAVERSINE_LENGTH = True
DEFAULT_LENGTH_KM = 0.3


# =========================
# UTILITIES: FIND THE DESKTOP
# =========================
def candidate_desktops():
    home = Path.home()
    cands = [
        home / "Desktop",
        home / "Escritorio",
        home / "OneDrive" / "Desktop",
        home / "OneDrive" / "Escritorio",
    ]
    return [p for p in cands if p.exists() and p.is_dir()]

def find_file_for_case(case_name: str, kind: str, exts: list[str]):
    case_low = case_name.lower()
    keywords = [k.lower() for k in PATTERNS[kind]]
    exts_low = [e.lower() for e in exts]

    hits = []
    for desk in candidate_desktops():
        for f in desk.iterdir():
            if not f.is_file():
                continue
            name = f.name.lower()
            if case_low not in name:
                continue
            if f.suffix.lower() not in exts_low:
                continue
            if not any(kw in name for kw in keywords):
                continue
            hits.append(f)

    pref = [".xlsx", ".xls", ".csv", ".txt"]
    hits.sort(key=lambda p: (pref.index(p.suffix.lower()) if p.suffix.lower() in pref else 99, len(p.name)))
    return hits[0] if hits else None


# =========================
# UTILITIES: GRID / COMPUTATIONS
# =========================
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))

def pmax_mw_to_max_i_ka(pmax_mw, vn_kv):
    # S = sqrt(3)*V*I ; assumes pf ~ 1 => S(MVA) ~ P(MW)
    return float(pmax_mw) / (math.sqrt(3) * float(vn_kv))

def build_graph(nodes_df, lines_df):
    G = nx.Graph()
    G.add_nodes_from(nodes_df["i"].astype(str).tolist())
    G.add_edges_from(list(zip(lines_df["i"].astype(str), lines_df["j"].astype(str))))
    return G


# =========================
# BUILD THE PANDAPOWER NETWORK (only once)
# =========================
def build_net_static(nodes_path: Path, lines_path: Path, excel_path: Path, root_bus: str):
    nodes = pd.read_csv(nodes_path)
    lines = pd.read_csv(lines_path)
    nodes["i"] = nodes["i"].astype(str)
    lines["i"] = lines["i"].astype(str)
    lines["j"] = lines["j"].astype(str)

    G = build_graph(nodes, lines)

    xls = pd.ExcelFile(excel_path)
    if "pDemand" not in xls.sheet_names or "pPmax_line" not in xls.sheet_names:
        raise ValueError(f"Excel file {excel_path.name} must have the sheets 'pDemand' and 'pPmax_line'.")

    pDemand = pd.read_excel(xls, "pDemand")
    pPmax_line = pd.read_excel(xls, "pPmax_line")

    # Coordinates
    coord = nodes.set_index("i")[["lat", "lon"]].to_dict("index")

    # Line limits (Pmax in MW)
    lim = {}
    for _, r in pPmax_line.iterrows():
        a = str(r["level_0"]); b = str(r["level_1"])
        lim[frozenset([a, b])] = float(r["values"])

    # Net
    net = pp.create_empty_network(sn_mva=10.0)
    bus_map = {bus: pp.create_bus(net, name=bus, vn_kv=VN_KV) for bus in nodes["i"]}

    if root_bus not in bus_map:
        raise ValueError(f"ROOT '{root_bus}' does not exist in the dataset (nodes).")

    pp.create_ext_grid(net, bus=bus_map[root_bus], vm_pu=VM_PU_SET, name=f"GRID_{root_bus}")

    # Lines
    for _, r in lines.iterrows():
        a, b = r["i"], r["j"]

        if USE_HAVERSINE_LENGTH:
            la1, lo1 = coord[a]["lat"], coord[a]["lon"]
            la2, lo2 = coord[b]["lat"], coord[b]["lon"]
            length_km = max(0.01, haversine_km(la1, lo1, la2, lo2))
        else:
            length_km = DEFAULT_LENGTH_KM

        pmax_mw = lim.get(frozenset([a, b]))
        max_i_ka = pmax_mw_to_max_i_ka(pmax_mw, VN_KV) if pmax_mw is not None else 0.3

        pp.create_line_from_parameters(
            net,
            from_bus=bus_map[a],
            to_bus=bus_map[b],
            length_km=length_km,
            r_ohm_per_km=R_OHM_PER_KM,
            x_ohm_per_km=X_OHM_PER_KM,
            c_nf_per_km=C_NF_PER_KM,
            max_i_ka=max_i_ka,
            name=f"{a}--{b}",
        )

    return net, G, bus_map, pDemand


def init_loads_once(net, bus_map, all_buses_in_demand):
    """
    Create one load per bus (if missing) so that p_mw can be updated every hour without rebuilding net.
    Returns:
      - load_idx_by_bus: dict bus_name -> load_index
    """
    load_idx_by_bus = {}
    for bus_name in all_buses_in_demand:
        if bus_name in bus_map:
            idx = pp.create_load(net, bus=bus_map[bus_name], p_mw=0.0, q_mvar=0.0, name=f"Load_{bus_name}")
            load_idx_by_bus[bus_name] = idx
    return load_idx_by_bus


# =========================
# HOURLY ANALYSIS + REPORT OF ANOMALIES ONLY
# =========================
def analyze_all_hours(net, pDemand, load_idx_by_bus):
    """
    Go through every hour in pDemand['Time'] and return the list of anomalies per hour.
    Format: [(time, [msgs...]), ...] only for hours with anomalies.
    """
    anomalies = []

    # Normalise the types
    pDemand = pDemand.copy()
    pDemand["Buses"] = pDemand["Buses"].astype(str)

    hours = sorted(pDemand["Time"].unique().tolist())

    # For speed: pivot by hour -> (bus -> p)
    # (buses repeated in the same hour are added up)
    grouped = pDemand.groupby(["Time", "Buses"])["values"].sum()

    for t in hours:
        # 1) set all the loads to 0
        if len(load_idx_by_bus) > 0:
            net.load.loc[:, "p_mw"] = 0.0

        # 2) assign the p_mw of this hour
        if t in grouped.index.get_level_values(0):
            slice_t = grouped.loc[t]  # Series index=Buses
            for bus_name, p_val in slice_t.items():
                if bus_name in load_idx_by_bus:
                    net.load.at[load_idx_by_bus[bus_name], "p_mw"] = float(p_val)

        # 3) runpp
        msgs = []
        try:
            pp.runpp(net, init="results", calculate_voltage_angles=False)
        except Exception as e:
            msgs.append(f"No converge (runpp): {repr(e)}")
            anomalies.append((t, msgs))
            continue

        # 4) checks
        vm = net.res_bus["vm_pu"]
        loading = net.res_line["loading_percent"]

        under = vm[vm < V_MIN_PU]
        over = vm[vm > V_MAX_PU]
        overline = loading[loading > LINE_LOADING_MAX_PCT]

        if len(under) > 0:
            worst = under.sort_values().head(3)
            msgs.append(
                f"Undervoltage (<{V_MIN_PU:.2f} pu) at {len(under)} buses. Worst: "
                + ", ".join([f"{net.bus.at[i,'name']}={worst.loc[i]:.4f}" for i in worst.index])
            )

        if len(over) > 0:
            worst = over.sort_values(ascending=False).head(3)
            msgs.append(
                f"Overvoltage (>{V_MAX_PU:.2f} pu) at {len(over)} buses. Worst: "
                + ", ".join([f"{net.bus.at[i,'name']}={worst.loc[i]:.4f}" for i in worst.index])
            )

        if len(overline) > 0:
            worst = overline.sort_values(ascending=False).head(3)
            msgs.append(
                f"Overload (>100%) in {len(overline)} lines. Worst: "
                + ", ".join([f"{net.line.at[i,'name']}={worst.loc[i]:.1f}%" for i in worst.index])
            )

        if msgs:
            anomalies.append((t, msgs))

    return anomalies


def run_case(case_name: str, root_bus: str):
    nodes_path = find_file_for_case(case_name, "nodes", exts=[".csv"])
    lines_path = find_file_for_case(case_name, "lines", exts=[".csv"])
    excel_path = find_file_for_case(case_name, "excel", exts=[".xlsx", ".xls"])

    print("\n" + "=" * 80)
    print(f"CASE: {case_name} | ROOT: {root_bus}")
    print("=" * 80)

    if not nodes_path or not lines_path or not excel_path:
        # Without the files there is nothing to analyse; report it (a setup problem, not an hourly anomaly)
        print("The 3 files could not be found automatically on your Desktop.")
        print(f"  nodes: {nodes_path}")
        print(f"  lines: {lines_path}")
        print(f"  excel: {excel_path}")
        return

    # Static construction
    try:
        net, G, bus_map, pDemand = build_net_static(nodes_path, lines_path, excel_path, root_bus)
    except Exception as e:
        print("ERROR building the grid:", repr(e))
        return

    connected = (nx.number_connected_components(G) == 1)
    radial = nx.is_tree(G)
    print(f"Topology: connected={connected} | radial(tree)={radial} | nodes={G.number_of_nodes()} | lines={G.number_of_edges()}")

    # Initialise the loads (one per bus that appears in pDemand)
    all_buses = sorted(pDemand["Buses"].astype(str).unique().tolist())
    load_idx_by_bus = init_loads_once(net, bus_map, all_buses)

    # Analyse every hour and report ONLY the anomalies
    anomalies = analyze_all_hours(net, pDemand, load_idx_by_bus)

    if not anomalies:
        # With no anomalies, print nothing
        return

    for t, msgs in anomalies:
        print(f"\nAnomaly detected at {int(t):02d}:00")
        for m in msgs:
            print(f"  - {m}")


def main():
    # Run the 3 cases
    for case_name, cfg in CASES.items():
        run_case(case_name, cfg["root"])


if __name__ == "__main__":
    main()
