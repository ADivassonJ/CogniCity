import sqlite3
import os
from comun import DESKTOP

ruta_archivo = str(DESKTOP / "result_Annelinn_SOCP_rMIP_t1000.sqlite")

if not os.path.exists(ruta_archivo):
    print(f"Error: The file does not exist: {ruta_archivo}")
else:
    try:
        conn = sqlite3.connect(ruta_archivo)
        cursor = conn.cursor()

        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tablas = cursor.fetchall()

        if tablas:
            print("Tables found:")
            for tabla in tablas:
                print(f"- {tabla[0]}")

            for tabla in tablas:
                print(f"\nData of table {tabla[0]}:")
                cursor.execute(f"SELECT * FROM {tabla[0]} LIMIT 5;")
                filas = cursor.fetchall()
                for fila in filas:
                    print(fila)
        else:
            print("No tables were found in the database.")

        conn.close()
    except sqlite3.Error as e:
        print(f"Error opening the database: {e}")

import sqlite3
import pandas as pd

# Path of the SQLite file (adjust to your path)
ruta_archivo = str(DESKTOP / "result_Kanaleneiland_SOCP_rMIP_t1000.sqlite")

# Connect to the database
conn = sqlite3.connect(ruta_archivo)

# Read the tables pDemand and pPmax_line into DataFrames
try:
    df_pDemand = pd.read_sql_query("SELECT * FROM pDemand;", conn)
    df_pPmax_line = pd.read_sql_query("SELECT * FROM pPmax_line;", conn)
except Exception as e:
    print(f"Error reading the tables: {e}")
    conn.close()
    exit()

conn.close()

# Save an Excel file with two sheets
ruta_excel = str(DESKTOP / "datos_extraidos.xlsx")
with pd.ExcelWriter(ruta_excel, engine='openpyxl') as writer:
    df_pDemand.to_excel(writer, sheet_name='pDemand', index=False)
    df_pPmax_line.to_excel(writer, sheet_name='pPmax_line', index=False)

print(f"Data saved to {ruta_excel}")
