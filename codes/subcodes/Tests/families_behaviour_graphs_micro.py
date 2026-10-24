import os
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# ============================================================
# CONFIGURACIÓN
# ============================================================

BASE_PATH = r"C:\Users\asier.divasson\Documents\GitHub\CogniCity\results"

S_FOLDERS = ["s01", "s02", "s03", "s04", "s05", "s06", "s07", "s08", "s09", "s010"]

DISTRICTS = ["Kanaleneiland", "Oog in Al"]

ARQUETIPOS = [
    "Unipersonal",
    "Egemonic",
    "Single pather",
    "Single mother",
    "Polinuclear",
    "Ageing family",
    "Large family",
    "DINK"
]

# Hoja de microdatos (1 fila por agente y día) y columna de agrupación
SHEET_MICRO = "citizen_daily_last"
GROUP_COL = "family_archetype"
GROUP_PREFIX = "f_arch"

# Prefijo de los PDF de salida (evita pisar los de otros scripts)
OUT_PREFIX = "families"

path = "C:/Users/asier.divasson/Downloads/responses/"

# Tamaño de figura en pulgadas
fig_width = 368 / 25.4
fig_height = 120 / 25.4

# Geometría horizontal de los violines (también se usa en el informe)
VIOLIN_WIDTH = 0.55        # ancho máximo de cada violín
VIOLIN_SEPARATION = 0.35   # desplazamiento de cada distrito respecto al centro del arquetipo
KDE_POINTS = 100           # puntos de la densidad (igual que matplotlib.violinplot)

# Columnas del Excel que alimentan cada métrica
METRIC_COLS = {
    "walk": "walk_time",
    "travel": "travel_time",
    "cost": "cost",
    "co2": "emissions",
}


# ============================================================
# COLORES
# ============================================================

colores_distritos = {
    "Kanaleneiland": "#134f5c",
    "Oog in Al": "#741b47"
}


# ============================================================
# HELPERS
# ============================================================

def to_num(series):
    """Convierte a float manejando coma decimal."""
    if series.dtype == object:
        series = series.astype(str).str.replace(",", ".", regex=False)
    return pd.to_numeric(series, errors="coerce")


def natural_key(text):
    """Orden natural: f_arch_2 antes que f_arch_10."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(text))]


# ============================================================
# CARGA DE MICRODATOS
# ============================================================

frames = []

cols_to_read = [GROUP_COL, "agent", "day"] + list(METRIC_COLS.values())

for s in S_FOLDERS:

    for district in DISTRICTS:

        excel_file = os.path.join(
            BASE_PATH,
            s,
            f"{district}_daily_total_stats_inferred_24.xlsx"
        )

        if not os.path.exists(excel_file):
            print(f"⚠ No encontrado: {excel_file}")
            continue

        df = pd.read_excel(
            excel_file,
            sheet_name=SHEET_MICRO,
            usecols=cols_to_read
        )

        df = df[df[GROUP_COL].astype(str).str.startswith(GROUP_PREFIX)].copy()

        for col in METRIC_COLS.values():
            df[col] = to_num(df[col])

        df["s"] = s
        df["district"] = district

        frames.append(df)

if not frames:
    raise SystemExit("No se ha cargado ningún Excel. Revisa BASE_PATH.")

micro = pd.concat(frames, ignore_index=True)

# Tiempo total por agente y día (walk + travel), a nivel de microdato
micro["total_time"] = micro["walk_time"] + micro["travel_time"]

# Códigos de arquetipo en orden natural -> se emparejan con ARQUETIPOS por posición
GROUP_CODES = sorted(micro[GROUP_COL].unique(), key=natural_key)

if len(GROUP_CODES) != len(ARQUETIPOS):
    raise ValueError(
        f"Se han encontrado {len(GROUP_CODES)} arquetipos en el Excel "
        f"({GROUP_CODES}) pero ARQUETIPOS tiene {len(ARQUETIPOS)} etiquetas."
    )

print("✔ Microdata loaded:")
print(f"   {len(micro)} filas agente-día en total")
print("   Correspondencia código -> etiqueta:")
for code, label in zip(GROUP_CODES, ARQUETIPOS):
    print(f"   {code} -> {label}")
print(micro.groupby(["district", GROUP_COL]).size().unstack(fill_value=0))


# ============================================================
# DISTRIBUCIONES DESDE MICRODATOS
# ============================================================

def build_distributions(value_col):
    """
    Devuelve {distrito: [array de valores por arquetipo]}.
    Cada array contiene TODAS las filas agente-día (s01..s10 juntas).
    """
    out = {}
    for district in DISTRICTS:
        sub = micro[micro["district"] == district]
        out[district] = [
            sub.loc[sub[GROUP_COL] == code, value_col].dropna().to_numpy()
            for code in GROUP_CODES
        ]
    return out


# ============================================================
# FUNCIÓN PARA CREAR VIOLIN PLOTS
# ============================================================

def crear_violin_arquetipos(
    valores_distritos,
    nombre_pdf,
    ylabel,
    logaritmic=False
):
    """
    valores_distritos:
        {
            "Kanaleneiland": [
                array de microdatos del arquetipo 1,
                array de microdatos del arquetipo 2,
                ...
            ],
            "Oog in Al": [...]
        }
    """

    fig, ax = plt.subplots(
        figsize=(fig_width, fig_height)
    )

    n_arquetipos = len(ARQUETIPOS)
    n_distritos = len(DISTRICTS)

    # Separación entre los distritos dentro de cada arquetipo
    separation = VIOLIN_SEPARATION

    for district_index, district in enumerate(DISTRICTS):

        color = colores_distritos[district]
        offset = (district_index - (n_distritos - 1) / 2) * 2 * separation

        valid_data = []
        valid_pos = []

        for i in range(n_arquetipos):

            d = np.asarray(valores_distritos[district][i], dtype=float)

            if logaritmic:
                d = d[d > 0]

            pos = i + 1 + offset

            if len(d) >= 2 and np.ptp(d) > 0:
                valid_data.append(d)
                valid_pos.append(pos)
            elif len(d) >= 1:
                # Distribución degenerada (todos los valores iguales): no hay KDE
                ax.hlines(
                    np.median(d), pos - 0.2, pos + 0.2,
                    color=color, linewidth=1.5
                )

        if not valid_data:
            continue

        violin = ax.violinplot(
            valid_data,
            positions=valid_pos,
            widths=VIOLIN_WIDTH,
            showmeans=False,
            showmedians=True,
            showextrema=True
        )

        for body in violin["bodies"]:
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(0.65)

        for key in ["cmeans", "cmedians", "cbars", "cmins", "cmaxes"]:
            if key in violin:
                violin[key].set_color(color)
                violin[key].set_linewidth(1)

    # --------------------------------------------------------
    # Ejes
    # --------------------------------------------------------

    ax.set_xlabel("Archetypes")
    ax.set_ylabel(ylabel)

    ax.set_xticks(np.arange(1, n_arquetipos + 1))
    ax.set_xticklabels(ARQUETIPOS)

    if logaritmic:
        ax.set_yscale("log")

    # --------------------------------------------------------
    # Leyenda
    # --------------------------------------------------------

    legend_elements = [
        Patch(
            facecolor=colores_distritos[district],
            edgecolor=colores_distritos[district],
            alpha=0.65,
            label=district
        )
        for district in DISTRICTS
    ]

    ax.legend(handles=legend_elements, loc="best")

    ax.grid(axis="y", linestyle="--", alpha=0.7)

    plt.tight_layout()

    fig.savefig(
        os.path.join(path, nombre_pdf),
        format="pdf",
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)


# ============================================================
# MAPA DE MÉTRICAS
# ============================================================

metric_map = {
    "walk": ("walk_time", "Walk time [min]"),
    "travel": ("travel_time", "Travel time [min]"),
    "cost": ("cost", "Cost [€]"),
    "co2": ("emissions", "CO2 emission [g/day]"),
    "total_time": ("total_time", "Total travel time [min]"),
}


# ============================================================
# INFORME DE DATOS (Markdown, pensado para pegarlo en el chat)
# ============================================================

REPORT_FILE = f"{OUT_PREFIX}_report_micro.txt"


def fmt(x):
    if pd.isna(x):
        return "nan"
    if x != 0 and (abs(x) >= 1e5 or abs(x) < 1e-2):
        return f"{x:.3g}"
    return f"{x:.2f}"


def md_table(rows, columns):
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(r[c]) for c in columns) + " |")
    return "\n".join(lines)


def describe(v):
    """Estadísticos de una serie de microdatos."""
    if len(v) == 0:
        return {"n": 0, "mean": np.nan, "std": np.nan, "min": np.nan,
                "p25": np.nan, "median": np.nan, "p75": np.nan,
                "p95": np.nan, "max": np.nan, "%zero": np.nan}
    q = v.quantile([0.25, 0.5, 0.75, 0.95])
    return {
        "n": len(v),
        "mean": v.mean(),
        "std": v.std(),
        "min": v.min(),
        "p25": q[0.25],
        "median": q[0.5],
        "p75": q[0.75],
        "p95": q[0.95],
        "max": v.max(),
        "%zero": 100 * (v == 0).mean(),
    }


def cohens_d(a, b):
    if len(a) < 2 or len(b) < 2:
        return np.nan
    pooled = np.sqrt((a.var() + b.var()) / 2)
    return (b.mean() - a.mean()) / pooled if pooled > 0 else np.nan


def _trapz(y, x):
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))


def kde_eval(v, xs):
    """KDE gaussiano equivalente al de matplotlib (ancho de banda de Scott)."""
    v = np.asarray(v, dtype=float)
    n = len(v)
    bw = v.std(ddof=1) * n ** (-1 / 5)
    dens = np.empty(len(xs))
    for start in range(0, len(xs), 10):
        chunk = xs[start:start + 10]
        z = (chunk[:, None] - v[None, :]) / bw
        dens[start:start + 10] = np.exp(-0.5 * z * z).sum(axis=1)
    return dens / (n * bw * np.sqrt(2 * np.pi))


def kde_modes(dens, min_height=0.10, min_prom=0.05):
    """Índices de los picos relevantes de la densidad (altura y prominencia relativas al máximo)."""
    mx = dens.max()
    k = len(dens)
    peaks = []
    for p in range(k):
        left_ok = p == 0 or dens[p] > dens[p - 1]
        right_ok = p == k - 1 or dens[p] >= dens[p + 1]
        if not (left_ok and right_ok):
            continue
        bases = []
        j = p - 1
        while j >= 0 and dens[j] <= dens[p]:
            j -= 1
        if j >= 0:
            bases.append(dens[j:p + 1].min())
        j = p + 1
        while j < k and dens[j] <= dens[p]:
            j += 1
        if j < k:
            bases.append(dens[p:j + 1].min())
        prom = dens[p] - (max(bases) if bases else 0.0)
        if dens[p] >= min_height * mx and prom >= min_prom * mx:
            peaks.append(p)
    return peaks


def shape_label(g):
    """Frase que resume la forma del violín."""
    parts = []
    nm = g["n_modes"]
    parts.append("unimodal" if nm == 1 else "bimodal" if nm == 2 else f"multimodal ({nm} picos)")
    s = g["skew"]
    if abs(s) < 0.3:
        parts.append("aprox. simétrica")
    else:
        mag = "fuertemente" if abs(s) >= 1 else "moderadamente"
        side = ("a la derecha (cola larga hacia valores altos)" if s > 0
                else "a la izquierda (cola larga hacia valores bajos)")
        parts.append(f"{mag} sesgada {side}")
    if g["core90"] < 0.25:
        parts.append(f"muy comprimida por extremos (el 90% central ocupa solo el {100 * g['core90']:.0f}% de la altura)")
    elif g["core90"] < 0.5:
        parts.append(f"colas estiradas (el 90% central ocupa el {100 * g['core90']:.0f}% de la altura)")
    if g["main_mode_pos"] < 0.05:
        parts.append("pico principal pegado a la base")
    elif g["main_mode_pos"] > 0.95:
        parts.append("pico principal pegado a la punta")
    if g["pct_zero"] >= 5:
        parts.append(f"{g['pct_zero']:.0f}% de los valores son 0")
    return "; ".join(parts)


def violin_geometry(values):
    """Descripción numérica de cómo se dibuja un violín."""
    v = pd.Series(np.asarray(values, dtype=float)).dropna()
    g = {"n": len(v)}
    if len(v) == 0:
        g["degenerate"] = True
        g["shape"] = "sin datos (no se dibuja)"
        return g
    if len(v) < 2 or v.max() == v.min():
        g["degenerate"] = True
        g["shape"] = (f"degenerado: todos los valores = {fmt(v.iloc[0])} "
                      "(se dibuja como línea horizontal, sin violín)")
        g["median"] = float(v.median())
        g["lo"] = g["hi"] = float(v.iloc[0])
        return g

    lo, hi = float(v.min()), float(v.max())
    extent = hi - lo
    q = v.quantile([0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    xs = np.linspace(lo, hi, KDE_POINTS)
    dens = kde_eval(v.to_numpy(), xs)
    mx = dens.max()
    peaks = kde_modes(dens)
    iqr = q[0.75] - q[0.25]

    g.update({
        "degenerate": False,
        "lo": lo, "hi": hi,
        "median": float(q[0.5]),
        "p05": float(q[0.05]), "p95": float(q[0.95]),
        "med_pos": (q[0.5] - lo) / extent,
        "core90": (q[0.95] - q[0.05]) / extent,
        "top1": (hi - q[0.99]) / extent,
        "skew": float(v.skew()),
        "kurt": float(v.kurt()),
        "tukey": 100 * float(((v < q[0.25] - 1.5 * iqr) | (v > q[0.75] + 1.5 * iqr)).mean()),
        "tail_ratio": (q[0.95] - q[0.5]) / (q[0.5] - q[0.05]) if q[0.5] > q[0.05] else np.nan,
        "n_modes": len(peaks),
        "modes": "; ".join(f"{fmt(xs[p])}({dens[p] / mx:.2f})" for p in peaks),
        "main_mode_pos": (xs[int(np.argmax(dens))] - lo) / extent,
        "pct_zero": 100 * float((v == 0).mean()),
        "w": {k: float(np.interp(q[k], xs, dens) / mx) for k in (0.05, 0.25, 0.5, 0.75, 0.95)},
    })
    g["shape"] = shape_label(g)
    return g


def overlap_coefficient(a, b):
    """Solape de las densidades (1 = idénticas, 0 = disjuntas)."""
    if len(a) < 2 or len(b) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    xs = np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), 200)
    pa, pb = kde_eval(a, xs), kde_eval(b, xs)
    pa, pb = pa / _trapz(pa, xs), pb / _trapz(pb, xs)
    return _trapz(np.minimum(pa, pb), xs)


def ks_stat(a, b):
    """Distancia máxima entre las dos funciones de distribución acumuladas."""
    if len(a) == 0 or len(b) == 0:
        return np.nan
    a, b = np.sort(a), np.sort(b)
    allv = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, allv, side="right") / len(a)
                               - np.searchsorted(b, allv, side="right") / len(b))))


def prob_superiority(a, b):
    """P(B > A) (los empates cuentan la mitad). 0.5 = sin diferencia."""
    if len(a) == 0 or len(b) == 0:
        return np.nan
    ranks = pd.Series(np.concatenate([a, b])).rank().to_numpy()
    u = ranks[len(a):].sum() - len(b) * (len(b) + 1) / 2
    return float(u / (len(a) * len(b)))


def build_report():
    out = []
    out.append(f"# Informe de microdatos - {OUT_PREFIX}")
    out.append(
        "Unidad de observación: fila agente-día (último slot del día), "
        f"escenarios {S_FOLDERS[0]}..{S_FOLDERS[-1]} juntos."
    )
    out.append(f"Escenarios cargados: {sorted(micro['s'].unique())}")
    out.append(f"Filas totales: {len(micro)}")
    nan_counts = {c: int(micro[c].isna().sum()) for c in list(METRIC_COLS.values()) + ["total_time"]}
    out.append(f"NaN por métrica: {nan_counts}")
    out.append("Correspondencia código -> etiqueta: " + ", ".join(
        f"{c} -> {l}" for c, l in zip(GROUP_CODES, ARQUETIPOS)))

    # --- Cómo está dibujado el gráfico ---
    n_d = len(DISTRICTS)
    offsets = [(k - (n_d - 1) / 2) * 2 * VIOLIN_SEPARATION for k in range(n_d)]
    gap_same = 2 * VIOLIN_SEPARATION
    gap_next = 1 - (n_d - 1) * 2 * VIOLIN_SEPARATION
    out.append("\n## Cómo está dibujado el gráfico")
    out.append("- Eje X: un grupo por arquetipo, en este orden: "
               + ", ".join(f"x={i + 1} {l}" for i, l in enumerate(ARQUETIPOS)) + ".")
    out.append("- Dentro de cada grupo hay un violín por distrito, desplazado del centro: "
               + ", ".join(f"{d} {o:+.2f} (color {colores_distritos[d]})" for d, o in zip(DISTRICTS, offsets))
               + f". Ancho máximo de cada violín = {VIOLIN_WIDTH} (semiancho {VIOLIN_WIDTH / 2:.3f}).")
    layout = (f"- Distancia entre centros: {gap_same:.2f} entre distritos del mismo arquetipo; "
              f"{gap_next:.2f} entre el último distrito de un arquetipo y el primero del siguiente.")
    if min(gap_same, gap_next) < VIOLIN_WIDTH:
        layout += (" Cuando esa distancia es menor que el ancho del violín, los violines vecinos "
                   "pueden solaparse horizontalmente en su zona más ancha.")
    out.append(layout)
    out.append("- Cada violín se normaliza a su propio pico de densidad: todos tienen el mismo ancho máximo, "
               "así que la anchura absoluta NO compara cantidad de datos ni valores entre violines, solo la forma. "
               "Las columnas w@pXX dan la anchura relativa (1.00 = punto más ancho) a la altura de cada percentil.")
    out.append("- Cada violín se dibuja de min a max de los datos (sin recorte), con relleno semitransparente "
               "(alpha 0.65), una línea horizontal en la mediana y una barra vertical min-max con tapas en los extremos "
               "(mismo color). No hay boxplot ni puntos. Eje Y lineal, rejilla horizontal discontinua.")
    out.append(f"- La densidad es un KDE gaussiano (ancho de banda de Scott) evaluado en {KDE_POINTS} puntos entre min y max, "
               "igual que matplotlib.violinplot.")
    out.append("- Columnas de geometría: ext_min/ext_max = extremos del violín; med_pos% = posición de la mediana "
               "dentro del violín (0% = base, 100% = punta); core90%axis = fracción de la altura del violín que "
               "ocupa el 90% central de los datos (p5-p95; valores bajos = violín en forma de aguja por extremos); "
               "top1%axis = fracción de la altura ocupada por el 1% superior (p99-max); skew/ex_kurt = asimetría "
               "y curtosis en exceso; tukey_out% = % de datos fuera de 1.5*IQR; tail_ratio = (p95-mediana)/(mediana-p5), "
               ">1 = cola superior más larga; n_modes y modes = picos de la densidad como x(altura relativa).")

    geom_cols = ["district", "archetype", "ext_min", "ext_max", "med_pos%", "core90%axis",
                 "top1%axis", "skew", "ex_kurt", "tukey_out%", "tail_ratio", "n_modes",
                 "modes", "w@p5", "w@p25", "w@p50", "w@p75", "w@p95"]
    ovl_cols = ["archetype", "kde_overlap", "KS", f"P({DISTRICTS[-1]}>{DISTRICTS[0]})",
                f"median_{DISTRICTS[-1]}_in_IQR_{DISTRICTS[0]}",
                f"median_{DISTRICTS[0]}_in_IQR_{DISTRICTS[-1]}"]

    stat_cols = ["district", "archetype", "n", "mean", "std", "min", "p25",
                 "median", "p75", "p95", "max", "%zero", "std_between_s"]
    cmp_cols = ["archetype"] + [f"median_{d}" for d in DISTRICTS[:2]] + \
               ["median_diff_%", "mean_diff_%", "cohens_d"]

    for metric_key, (value_col, ylabel) in metric_map.items():

        out.append(f"\n## {ylabel} [{value_col}]")

        # --- Estadísticos por distrito y arquetipo ---
        rows = []
        for district in DISTRICTS:
            for code, label in zip(GROUP_CODES, ARQUETIPOS):
                sub = micro[(micro["district"] == district) & (micro[GROUP_COL] == code)]
                v = sub[value_col].dropna()
                d = describe(v)
                # variabilidad entre escenarios: desviación de las medias por s
                d["std_between_s"] = sub.groupby("s")[value_col].mean().std()
                row = {"district": district, "archetype": label}
                row.update({k: (int(x) if k == "n" else fmt(x)) for k, x in d.items()})
                rows.append(row)
        out.append("\n### Por distrito y arquetipo")
        out.append(md_table(rows, stat_cols))

        # --- Total por distrito (todos los arquetipos juntos) ---
        rows = []
        for district in DISTRICTS:
            v = micro.loc[micro["district"] == district, value_col].dropna()
            d = describe(v)
            row = {"district": district}
            row.update({k: (int(x) if k == "n" else fmt(x)) for k, x in d.items()})
            rows.append(row)
        out.append("\n### Total por distrito (todos los arquetipos)")
        out.append(md_table(rows, ["district", "n", "mean", "std", "min", "p25",
                                   "median", "p75", "p95", "max", "%zero"]))

        # --- Comparación entre distritos (2º frente al 1º) ---
        if len(DISTRICTS) >= 2:
            dA, dB = DISTRICTS[0], DISTRICTS[1]
            rows = []
            for code, label in zip(GROUP_CODES, ARQUETIPOS):
                a = micro.loc[(micro["district"] == dA) & (micro[GROUP_COL] == code), value_col].dropna()
                b = micro.loc[(micro["district"] == dB) & (micro[GROUP_COL] == code), value_col].dropna()
                med_a = a.median() if len(a) else np.nan
                med_b = b.median() if len(b) else np.nan
                mean_a = a.mean() if len(a) else np.nan
                mean_b = b.mean() if len(b) else np.nan
                rows.append({
                    "archetype": label,
                    f"median_{dA}": fmt(med_a),
                    f"median_{dB}": fmt(med_b),
                    "median_diff_%": fmt(100 * (med_b - med_a) / med_a) if med_a else "nan",
                    "mean_diff_%": fmt(100 * (mean_b - mean_a) / mean_a) if mean_a else "nan",
                    "cohens_d": fmt(cohens_d(a, b)),
                })
            out.append(f"\n### Comparación {dB} frente a {dA}")
            out.append(md_table(rows, cmp_cols))

        # --- Geometría de los violines (descripción textual del gráfico) ---
        dist = build_distributions(value_col)
        geo = {(d, i): violin_geometry(dist[d][i]) for d in DISTRICTS for i in range(len(ARQUETIPOS))}

        rows = []
        for d in DISTRICTS:
            for i, label in enumerate(ARQUETIPOS):
                g = geo[(d, i)]
                row = {c: "-" for c in geom_cols}
                row["district"], row["archetype"] = d, label
                if not g.get("degenerate", True):
                    row.update({
                        "ext_min": fmt(g["lo"]), "ext_max": fmt(g["hi"]),
                        "med_pos%": f"{100 * g['med_pos']:.0f}",
                        "core90%axis": f"{100 * g['core90']:.0f}",
                        "top1%axis": f"{100 * g['top1']:.0f}",
                        "skew": fmt(g["skew"]), "ex_kurt": fmt(g["kurt"]),
                        "tukey_out%": f"{g['tukey']:.1f}",
                        "tail_ratio": fmt(g["tail_ratio"]),
                        "n_modes": g["n_modes"], "modes": g["modes"],
                        "w@p5": f"{g['w'][0.05]:.2f}", "w@p25": f"{g['w'][0.25]:.2f}",
                        "w@p50": f"{g['w'][0.5]:.2f}", "w@p75": f"{g['w'][0.75]:.2f}",
                        "w@p95": f"{g['w'][0.95]:.2f}",
                    })
                rows.append(row)
        out.append("\n### Geometría de los violines (descripción textual del gráfico)")
        out.append(md_table(rows, geom_cols))

        out.append("\n#### Lectura verbal de cada violín")
        for d in DISTRICTS:
            for i, label in enumerate(ARQUETIPOS):
                g = geo[(d, i)]
                if g["n"] == 0:
                    out.append(f"- {d} / {label}: {g['shape']}.")
                elif g.get("degenerate"):
                    out.append(f"- {d} / {label}: n={g['n']}; {g['shape']}.")
                else:
                    out.append(f"- {d} / {label}: n={g['n']}; {g['shape']}; mediana={fmt(g['median'])}, "
                               f"rango dibujado [{fmt(g['lo'])}, {fmt(g['hi'])}].")

        out.append("\n#### Orden de las medianas entre arquetipos (de menor a mayor)")
        for d in DISTRICTS:
            meds = [(ARQUETIPOS[i], geo[(d, i)]["median"]) for i in range(len(ARQUETIPOS))
                    if "median" in geo[(d, i)]]
            meds.sort(key=lambda t: t[1])
            out.append(f"- {d}: " + " < ".join(f"{l} ({fmt(m)})" for l, m in meds))

        # --- Eje Y resultante ---
        real = [(k, g) for k, g in geo.items() if "lo" in g]
        if real:
            (kmin, gmin) = min(real, key=lambda t: t[1]["lo"])
            (kmax, gmax) = max(real, key=lambda t: t[1]["hi"])
            ymin, ymax = gmin["lo"], gmax["hi"]
            out.append("\n#### Eje Y resultante")
            out.append(f"- Datos dibujados de {fmt(ymin)} a {fmt(ymax)}. El mínimo lo marca "
                       f"{kmin[0]} / {ARQUETIPOS[kmin[1]]}; el máximo lo marca {kmax[0]} / {ARQUETIPOS[kmax[1]]}.")
            core = [g for _, g in real if not g.get("degenerate", True)]
            if core and ymax > ymin:
                p5m = min(g["p05"] for g in core)
                p95m = max(g["p95"] for g in core)
                out.append(f"- El 90% central de todos los violines cabe entre {fmt(p5m)} y {fmt(p95m)}, "
                           f"es decir, ocupa el {100 * (p95m - p5m) / (ymax - ymin):.0f}% de la altura del eje; "
                           "el resto del eje lo consumen las colas extremas.")

        # --- Solape entre distritos ---
        if len(DISTRICTS) >= 2:
            dA, dB = DISTRICTS[0], DISTRICTS[-1]
            rows = []
            for i, label in enumerate(ARQUETIPOS):
                a = np.asarray(dist[dA][i], dtype=float)
                b = np.asarray(dist[dB][i], dtype=float)
                row = {c: "-" for c in ovl_cols}
                row["archetype"] = label
                if len(a) and len(b):
                    qa = np.percentile(a, [25, 75])
                    qb = np.percentile(b, [25, 75])
                    med_a, med_b = np.median(a), np.median(b)
                    row["kde_overlap"] = fmt(overlap_coefficient(a, b))
                    row["KS"] = fmt(ks_stat(a, b))
                    row[f"P({dB}>{dA})"] = fmt(prob_superiority(a, b))
                    row[f"median_{dB}_in_IQR_{dA}"] = "yes" if qa[0] <= med_b <= qa[1] else "no"
                    row[f"median_{dA}_in_IQR_{dB}"] = "yes" if qb[0] <= med_a <= qb[1] else "no"
                rows.append(row)
            out.append(f"\n#### Solape entre distritos ({dA} vs {dB}), por arquetipo")
            out.append("kde_overlap: 1 = violines idénticos, 0 = disjuntos. KS: distancia máxima entre "
                       "distribuciones acumuladas (0 = iguales, 1 = separadas del todo). "
                       f"P({dB}>{dA}): probabilidad de que un agente-día de {dB} tenga un valor mayor que uno de {dA} "
                       "(0.50 = sin diferencia).")
            out.append(md_table(rows, ovl_cols))

    return "\n".join(out)


report_text = build_report()

with open(os.path.join(path, REPORT_FILE), "w", encoding="utf-8") as fh:
    fh.write(report_text)

print(report_text)
print(f"✔ Report saved: {os.path.join(path, REPORT_FILE)}")


# ============================================================
# GENERAR LOS GRÁFICOS
# ============================================================

for metric_key, (value_col, ylabel) in metric_map.items():

    valores_distritos = build_distributions(value_col)

    nombre_pdf = f"{OUT_PREFIX}_comparison_{metric_key}_violin_micro.pdf"

    crear_violin_arquetipos(
        valores_distritos,
        nombre_pdf,
        ylabel
    )

    print(f"✔ Generated {nombre_pdf}")