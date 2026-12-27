import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from comun import DATA, RESULTS, first_trip

# -----------------------------
# PAPER SIZE (mm -> inches)
# -----------------------------
fig_width = 368 / 25.4
fig_height = 78 / 25.4

# -----------------------------
# PATHS
# -----------------------------
BASE_PATH = str(RESULTS)
DATA_PATH = str(DATA)

S_FOLDERS = [f"s{i}" for i in range(5)]
S_FOLDERS = [f"s{i}" for i in range(1)]

SCENARIOS = ["Annelinn", "Aradas", "Kanaleneiland"]
SCENARIOS = ["Annelinn"]

scenario_order = ["Annelinn", "Aradas", "Kanaleneiland"]

# -----------------------------
# RENAMING DICTIONARIES
# -----------------------------
rename_scenarios = {
    "s0": "Baseline Scenario",
    "s1": "EU Trinity",
    "s2": "NECP Essentials",
    "s3": "REPowerEU",
    "s4": "Go RES"
}

rename_archetypes = {
    "c_arch_0": "Adult male",
    "c_arch_1": "Adult female",
    "c_arch_2": "Children",
    "c_arch_3": "Elder",
    "c_arch_4": "Youth"
}

# -----------------------------
# GLOBAL CONTAINER
# -----------------------------
modal_clean = []
modal_total = []      # global distribution

# -----------------------------
# LOOP PRINCIPAL
# -----------------------------
for s in S_FOLDERS:
    for scen in SCENARIOS:
        excel_file = os.path.join(BASE_PATH, s, f"{scen}_schedule_vehicle.xlsx")
        parquet_file = os.path.join(DATA_PATH, s, scen, "population", "pop_citizen.parquet")

        if not os.path.exists(excel_file):
            print(f"[SKIP] Missing Excel -> {excel_file}")
            continue

        if not os.path.exists(parquet_file):
            print(f"[SKIP] Missing Parquet -> {parquet_file}")
            continue

        print(f"[OK] Processing -> {s} / {scen}")

        df = pd.read_excel(excel_file)
        pop = pd.read_parquet(parquet_file)

        required_cols = {"user", "archetype", "in"}
        if not required_cols.issubset(df.columns):
            continue

        # -----------------------------
        # SIMPLIFICATION PER USER
        # -----------------------------
        df_simplified = first_trip(df)

        # -----------------------------
        # MERGE citizen archetype
        # -----------------------------
        pop_subset = pop[["name", "archetype"]].rename(
            columns={"name": "user", "archetype": "citizen_archetype"}
        )

        df_simplified = df_simplified.merge(pop_subset, on="user", how="left")

        # -----------------------------
        # MODAL MATRIX
        # -----------------------------
        modal_matrix = pd.crosstab(
            df_simplified["citizen_archetype"],
            df_simplified["archetype"],
            normalize="index"
        ) * 100

        modal_matrix["Scenario"] = scen
        modal_matrix["S"] = s

        modal_clean.append(modal_matrix.reset_index())

        # =====================================================
        # 2) GLOBAL DISTRIBUTION
        # =====================================================
        modal_share = (
            df_simplified["archetype"]
            .value_counts(normalize=True) * 100
        )

        modal_share["Scenario"] = scen
        modal_share["S"] = s

        modal_total.append(modal_share)

# -----------------------------
# CONSOLIDATION
# -----------------------------
modal_df = pd.concat(modal_clean, ignore_index=True)
modal_total_df = pd.DataFrame(modal_total).fillna(0)

# -----------------------------
# FIXED PAPER-STYLE COLOURS
# -----------------------------
colors_aradas = {
    "walk": "#ffe599",
    "UB_diesel": "#f1c232",
    "PC_petrol": "#bf9000",
    "PC_electric": "#574100",
}

colors_annelinn = {
    "walk": "#d5a6bd",
    "UB_diesel": "#a64d79",
    "PC_petrol": "#741b47",
    "PC_electric": "#49102e",
}

colors_kanaleneiland = {
    "walk": "#a2c4c9",
    "UB_diesel": "#45818e",
    "PC_petrol": "#134f5c",
    "PC_electric": "#072329",
}

MOBILITY_LABELS = {
    "UB_diesel": "Public Transportation",
    "PC_petrol": "Combustion car",
    "PC_electric": "Electric car",
    "walk": "Walk"
}



# -----------------------------
# STYLE SETTINGS
# -----------------------------
# Adjust here to change the whole document at once
plt.rcParams.update({
    'axes.grid': True,
    'axes.axisbelow': True, # So that the grid is behind the bars
    'grid.linestyle': '--',
    'grid.alpha': 0.7,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# ============================================================
# FIGURE: GLOBAL SUMMARY
# ============================================================

modal_avg = (
    modal_df
    .groupby(["Scenario", "citizen_archetype"])
    .mean(numeric_only=True)
    .reset_index()
)

# 2. RENAME THE ARCHETYPES
modal_avg["citizen_archetype"] = modal_avg["citizen_archetype"].map(rename_archetypes).fillna(modal_avg["citizen_archetype"])


# 1. Map the names S0, S1... to the names used in the paper
modal_total_df["S"] = modal_total_df["S"].map(rename_scenarios).fillna(modal_total_df["S"])


for scen in SCENARIOS:
    colors = colors_annelinn if scen == "Annelinn" else colors_aradas if scen == "Aradas" else colors_kanaleneiland

    scen_df = modal_avg[modal_avg["Scenario"] == scen].copy()

    # =====================================================
    # CREATE GLOBAL FOR THIS SCENARIO
    # =====================================================
    scen_global = (
        modal_df[modal_df["Scenario"] == scen]
        .groupby("Scenario")
        .mean(numeric_only=True)
        .reset_index()
    )

    scen_global["citizen_archetype"] = "GLOBAL"

    # =====================================================
    # JOIN ARCHETYPES + GLOBAL
    # =====================================================
    scen_df = pd.concat([scen_df, scen_global], ignore_index=True)

    # rename ONLY after adding GLOBAL
    scen_df["citizen_archetype"] = scen_df["citizen_archetype"].map(rename_archetypes).fillna(scen_df["citizen_archetype"])

    # =====================================================
    # PIVOT FINAL
    # =====================================================
    pivot = (
        scen_df
        .set_index("citizen_archetype")
        .drop(columns=["Scenario"])
        .sort_index(axis=1)
    )

    # build the order from the actual index of the pivot
    order = [x for x in pivot.index if x != "GLOBAL"] + (["GLOBAL"] if "GLOBAL" in pivot.index else [])
    pivot = pivot.loc[order]

    # =====================================================
    # PLOT
    # =====================================================
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    bottom = np.zeros(len(pivot))

    for mode in pivot.columns:
        ax.bar(
            pivot.index,
            pivot[mode],
            bottom=bottom,
            label=MOBILITY_LABELS.get(mode, mode),
            color=colors.get(mode),
            zorder=3
        )
        bottom += pivot[mode].values

    ax.set_ylabel("Modal share [%]")
    ax.set_xlabel("Archetypes + Global")
    ax.set_ylim(0, 100)
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    ax.legend(title="Mode", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)

    plt.tight_layout()
    plt.show()