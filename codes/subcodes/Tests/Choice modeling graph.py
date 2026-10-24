import os
import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

# -----------------------------
# TAMAÑO PAPER (mm → pulgadas)
# -----------------------------
fig_width = 368 / 25.4
fig_height = 78 / 25.4

# -----------------------------
# RUTAS
# -----------------------------
BASE_PATH = r"C:\Users\asier.divasson\Documents\GitHub\CogniCity\results"
DATA_PATH = r"C:\Users\asier.divasson\Documents\GitHub\CogniCity\data"

# ✅ Ahora recorre de s01 a s010 (10 simulaciones) para sumarlas todas
S_FOLDERS = [f"s0{i}" for i in range(1, 11)]  # s01, s02, ..., s010
SCENARIOS = ["Oog in Al", "Kanaleneiland"]

# -----------------------------
# DICCIONARIOS DE RENOMBRADO
# -----------------------------
rename_archetypes = {
    "c_arch_0": "Adult male",
    "c_arch_1": "Adult female",
    "c_arch_2": "Children",
    "c_arch_3": "Elder",
    "c_arch_4": "Youth"
}

# -----------------------------
# CONTENEDOR: acumulamos todos los df_simplified por distrito
# -----------------------------
raw_by_scenario = {scen: [] for scen in SCENARIOS}

# -----------------------------
# LOOP PRINCIPAL — solo acumula datos crudos, sin calcular % todavía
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
        # SIMPLIFICACIÓN POR USUARIO
        # -----------------------------
        df_simplified = (
            df.loc[df.groupby("user")["in"].idxmin()]
            .reset_index(drop=True)
        )

        # -----------------------------
        # MERGE citizen archetype
        # -----------------------------
        pop_subset = pop[["name", "archetype"]].rename(
            columns={"name": "user", "archetype": "citizen_archetype"}
        )

        df_simplified = df_simplified.merge(pop_subset, on="user", how="left")

        # ✅ Guardamos los datos crudos de esta simulación para sumarlos luego
        raw_by_scenario[scen].append(df_simplified)

# -----------------------------
# CONSOLIDACIÓN: concatenamos las 10 simulaciones por distrito
# y calculamos el crosstab UNA SOLA VEZ sobre el total acumulado
# (esto es una suma real de conteos, no un promedio de porcentajes)
# -----------------------------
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
# COLORES FIJOS PAPER-STYLE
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
# CONFIGURACIÓN DE ESTÉTICA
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
# ✅ FIGURA ÚNICA → ambos distritos, uno junto al otro
# (suma de las 10 simulaciones, sin comparación entre "s")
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

# Leyenda combinada (usa los handles del último eje dibujado)
handles, labels = axes[-1].get_legend_handles_labels()
fig.legend(
    handles, labels, title="Mode",
    bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True
)

plt.tight_layout()
# fig.savefig("modal_share_combined.pdf", format='pdf', bbox_inches='tight')
plt.show()