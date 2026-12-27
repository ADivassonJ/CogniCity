import pandas as pd
from comun import PARTS, find_result, first_trip, population_dir

# -----------------------------
# PATHS
# -----------------------------
study_case = "Kanaleneiland"

excel_file = find_result(f"{study_case}_schedule_vehicle.xlsx")
parquet_file = population_dir(study_case, PARTS[0]) / "pop_citizen.parquet"

# -----------------------------
# 1. LOAD THE DATA
# -----------------------------
df = pd.read_excel(excel_file)
pop = pd.read_parquet(parquet_file)

# -----------------------------
# 2. SIMPLIFY:
#    for each user, keep the row
#    with the lowest value of "in"
# -----------------------------
df_simplified = first_trip(df)

# -----------------------------
# 3. ADD THE ARCHETYPE FROM pop_citizen
#    user (df) <-> name (parquet)
# -----------------------------
pop_subset = pop[["name", "archetype"]].rename(
    columns={"name": "user", "archetype": "user_archetype"}
)

df_simplified = df_simplified.merge(
    pop_subset,
    on="user",
    how="left"
)

# -----------------------------
# 4. MODAL USE MATRIX
#    Rows: user_archetype
#    Columns: archetype (vehicle)
#    Values: % per row
# -----------------------------
modal_matrix = pd.crosstab(
    df_simplified["user_archetype"],
    df_simplified["archetype"],
    normalize="index"   # normalise by rows
) * 100

# Optional order (for visual consistency)
modal_matrix = modal_matrix.sort_index()

print("\n=== % of modal use per citizen archetype ===")
print(modal_matrix.round(2))

