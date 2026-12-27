import os
import glob
import sys
import pandas as pd
from pathlib import Path

study_areas = ["Annelinn", "Aradas", "Kanaleneiland"]

for study_area in study_areas:
    # -----------------------------
    # 0. Delete the pop_* files (except pop_building)
    paths = {}
        
    paths['main'] = Path(__file__).resolve().parent.parent.parent.parent
    paths['system'] = paths['main'] / 'system'
        
    system_management = pd.read_excel(paths['system'] / 'system_management.xlsx')
    file_management = system_management[['file_1', 'file_2', 'pre']]

    # Step 2: loop over the rows of the small DataFrame
    for index, row in file_management.iterrows():
        
        file_1 = paths[study_area] if row['file_1'] == 'study_area' else paths[row['file_1']]
        file_2 = study_area if row['file_2'] == 'study_area' else row['file_2']
        
        paths[file_2] = file_1 / file_2
        
        if not paths[file_2].exists():
            if row['pre'] == 'y':
                print(f"[Error] Critical file not detected:")
                print(f"{paths[file_2]}")
                print(f"Please solve the mentioned issue and reestart the model.")
                sys.exit()
            else:
                os.makedirs(paths[file_2], exist_ok=True)
    

# -----------------------------
data_dir = paths['data']
# If base_dir already points to a specific scenario, set data_dir to the folder that contains s0..s4

print(f"The populations (pop_*, except pop_building) of s0 to s4 will be DELETED from:\n  {data_dir}")
if input("Type DELETE to continue: ").strip() != "DELETE":
    sys.exit("Cancelled: nothing was deleted.")

deleted_files = []

for s in range(5):  # s0 a s4
    s_folder = os.path.join(data_dir, f"s{s}")
    if not os.path.isdir(s_folder):
        continue

    # Go through each scenario folder inside sN (Annelinn, Aradas, Kanaleneiland, etc.)
    for scenario_name in os.listdir(s_folder):
        scenario_path = os.path.join(s_folder, scenario_name)
        if not os.path.isdir(scenario_path):
            continue

        population_path = os.path.join(scenario_path, "population")
        if not os.path.isdir(population_path):
            continue

        # Find all the files that start with "pop_"
        for f in glob.glob(os.path.join(population_path, "pop_*")):
            filename = os.path.basename(f)

            # Exception: do not delete pop_building (with any extension)
            if filename.startswith("pop_building"):
                continue

            if os.path.isfile(f):
                try:
                    os.remove(f)
                    deleted_files.append(f)
                except OSError as e:
                    print(f"Could not delete {f}: {e}")

print(f"Cleaning finished: {len(deleted_files)} file(s) deleted")
for f in deleted_files:
    print(f"  - {f}")