import os
import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from comun import DATA, PARTS, RESULTS, SIM_RESULTS, first_trip

# -----------------------------
# PAPER SIZE (mm -> inches)
# -----------------------------
fig_width = 368 / 25.4
fig_height = 78 / 25.4

# -----------------------------
# PATHS
# -----------------------------
BASE_PATH = str(SIM_RESULTS)
DATA_PATH = str(DATA)

# Goes from s01 to s010 (10 population parts) and adds them up
S_FOLDERS = PARTS
SCENARIOS = ["Oog in Al", "Kanaleneiland"]

# -----------------------------
# RENAMING DICTIONARIES
# -----------------------------
rename_archetypes = {
    "c_arch_0": "Adult male",
    "c_arch_1": "Adult female",
    "c_arch_2": "Children",
    "c_arch_3": "Elder",
    "c_arch_4": "Youth"
}

# -----------------------------
# CONTAINER: every df_simplified, by district
# -----------------------------
raw_by_scenario = {scen: [] for scen in SCENARIOS}

# -----------------------------
# MAIN LOOP: only collects raw data, no percentages yet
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

        # Keep the raw data of this part to add them up later
        raw_by_scenario[scen].append(df_simplified)

# -----------------------------
# CONSOLIDATION: concatenate the 10 parts of each district and compute the
# crosstab ONCE over the accumulated total
# (a true sum of counts, not an average of percentages)
# -----------------------------
if not any(raw_by_scenario.values()):
    raise SystemExit(f"No results to plot in {BASE_PATH}")

modal_combined = {}

for scen in SCENARIOS:
    if not raw_by_scenario[scen]:
        print(f"[WARN] No data found for scenario {scen}")
        continue

    df_all = pd.concat(raw_by_scenario[scen], ignore_index=True)

    modal_matrix = pd.crosstab(
        df_all["citizen_archetype"],
        df_all["archetype"],
        normalize="index"
    ) * 100

    modal_matrix.index = [
        rename_archetypes.get(x, x) for x in modal_matrix.index
    ]

    modal_combined[scen] = modal_matrix

# -----------------------------
# FIXED PAPER-STYLE COLOURS
# -----------------------------
colors_annelinn = {
    "walk": "#d5a6bd",
    "UB_diesel": "#a64d79",
    "PC_petrol": "#741b47",
    "PC_electric": "#49102e",
    "CS_electric": "#000000"
}

colors_kanaleneiland = {
    "walk": "#a2c4c9",
    "UB_diesel": "#45818e",
    "PC_petrol": "#134f5c",
    "PC_electric": "#072329",
    "CS_electric": "#000000"
}

MOBILITY_LABELS = {
    "UB_diesel": "Public Transportation",
    "PC_petrol": "Combustion car",
    "PC_electric": "Electric car",
    "walk": "Walk",
    "CS_electric": "Carsharing"
}

scenario_order = ["Oog in Al", "Kanaleneiland"]
scenario_colors = {
    "Oog in Al": colors_annelinn,
    "Kanaleneiland": colors_kanaleneiland,
}

# -----------------------------
# STYLE SETTINGS
# -----------------------------
plt.rcParams.update({
    'axes.grid': True,
    'axes.axisbelow': True,
    'grid.linestyle': '--',
    'grid.alpha': 0.7,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": [
            "Times New Roman",
            "Nimbus Roman",
            "STIXGeneral",
            "DejaVu Serif",
        ],
        "mathtext.fontset": "stix",
        "font.size": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "legend.title_fontsize": 12,
    }
)

# ============================================================
# SINGLE FIGURE: both districts side by side
# (sum of the 10 population parts)
# ============================================================
fig, axes = plt.subplots(
    1, len(scenario_order),
    figsize=(fig_width, fig_height),
    sharey=True,
)

for ax, scen in zip(axes, scenario_order):
    if scen not in modal_combined:
        ax.set_visible(False)
        continue

    colors = scenario_colors[scen]
    pivot = modal_combined[scen].sort_index(axis=1)

    bottom = np.zeros(len(pivot))
    for mode in pivot.columns:
        ax.bar(
            pivot.index,
            pivot[mode],
            bottom=bottom,
            label=MOBILITY_LABELS.get(mode, mode),
            color=colors.get(mode),
            zorder=3,
        )
        bottom += pivot[mode].values

    ax.set_title(scen)
    ax.set_xlabel("Archetypes")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.7, zorder=0)
    ax.tick_params(axis="x", rotation=0)

axes[0].set_ylabel("Modal share [%]")

# Combined legend (uses the handles of the last axis drawn)
handles, labels = axes[-1].get_legend_handles_labels()
fig.legend(
    handles, labels, title="Mode",
    bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True
)

plt.tight_layout()
# fig.savefig("modal_share_combined.pdf", format='pdf', bbox_inches='tight')
plt.show()